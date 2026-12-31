"""
Maximum-likelihood fitting for multiband continuous-time ARMA models.

The penalty terms are scientifically motivated regularizers on a
penalized maximum-likelihood objective. They are not a Bayesian prior and
nothing here reports a posterior.

The objective (`neg_loglik`, penalties, preconditioner) is in
`mcarma.objective` and the starting values in `mcarma.initial`; this module
re-exports their old names, so code written for 0.3.0 still imports them from here.

Optimisation
------------
Likelihood maximization is performed with repeated local BFGS restarts, with
an optional dual-annealing global search (`use_dual_annealing`) and an optional
bounded particle-swarm polish seeded at the best local optimum (`pso_polish`).
Invalid state-space realizations or unstable drift matrices are penalized
during optimisation.

Gradients are finite-difference by default. With `use_jax_grad=True` the
objective and its gradient come from `jax_loglik.py`, which is the path
production fits use; the drivers record which one actually ran in a
`grad_backend` field, and that field, not this docstring, is the record.
"""

import logging

import numpy as np
from scipy.optimize import minimize, dual_annealing
from .parametrization import (pack_params_jones, build_state_space,  # noqa: F401 (re-exported)
                              unpack_params_jones)
from .kalman import loglik  # noqa: F401 (re-exported)
from .observation import ObservationData
from .initial import (prepare_initial_params, prepare_initial_params_safe,  # noqa: F401
                      _underdamped_ar_reset, _overdamped_ar_reset)
from .objective import (neg_loglik, curvature_scales, curvature_scales_at,  # noqa: F401
                        is_failure_value, NUMERICAL_ERRORS,
                        precondition_objective, unscale_result, PRECOND_CLAMP,
                        _ar_root_magnitudes, _ma_root_magnitudes,
                        _observational_identifiability, _observational_identifiability_penalty,
                        _band_prior_neglogp, _damping_anticancel_neglogp, _band_pooling_neglogp)

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["fit"]

_log = logging.getLogger(__name__)


def _pso_search(obj, x0, delta, n_particles=40, iters=200, seed=0,
                w=0.72, c1=1.49, c2=1.49, topology="global"):
    """Derivative-free particle-swarm minimiser of ``obj`` inside the box
    ``x0 +/- delta`` (per-coordinate half-width), with particle 0 seeded at the
    incumbent ``x0`` so the swarm's best is guaranteed no worse than ``x0``.

    Used by ``fit(pso_polish=True)`` to globally refine the local optimum. This
    is the honest version of the deprecated overdamped-init arm (meeting 7/17
    #7): it explores basin structure with no gradients, and -- unlike that arm
    -- does NOT drive Sigma->0 (the standalone 7/17 diagnostic confirmed PSO
    closes the real (2,1) loglik gap without a Sigma collapse). Pure numpy.

    Swarm hyper-parameters (meeting 7/23 #3, tuning toward EXPLORATION):
      w   -- inertia weight (higher = more exploration / momentum).
      c1  -- cognitive pull to each particle's own best (higher = more
             independent exploration).
      c2  -- social pull to the neighbourhood best (lower = slower collapse
             onto the incumbent basin, less premature convergence).
      topology -- neighbourhood the social term follows:
        "global" : fully-connected star (gbest); fastest, most exploitative.
        "ring"   : each particle sees only neighbours i-1,i,i+1 (lbest); slows
                   information flow so the swarm can hold several basins at once
                   and is more likely to migrate a local optimum to the global.

    Returns ``(best_x, best_obj)``.
    """
    rng = np.random.default_rng(seed)
    x0 = np.asarray(x0, float)
    dim = len(x0)
    lb, ub = x0 - delta, x0 + delta
    X = rng.uniform(lb, ub, (n_particles, dim))
    X[0] = x0                                     # seed incumbent (PSO >= x0)
    V = rng.uniform(-1.0, 1.0, (n_particles, dim)) * delta * 0.1
    pbest = X.copy()
    pbest_f = np.array([obj(x) for x in X])
    g = int(np.argmin(pbest_f))
    gbest, gbest_f = pbest[g].copy(), float(pbest_f[g])

    if topology == "ring":
        # neighbour index sets {i-1, i, i+1} (mod n) for the lbest social term
        nb = [((i - 1) % n_particles, i, (i + 1) % n_particles)
              for i in range(n_particles)]

    def _social_targets():
        if topology == "ring":
            tgt = np.empty_like(X)
            for i in range(n_particles):
                j = min(nb[i], key=lambda k: pbest_f[k])   # best neighbour
                tgt[i] = pbest[j]
            return tgt
        return gbest                                        # broadcast (global)

    for _ in range(int(iters)):
        r1 = rng.random((n_particles, dim)); r2 = rng.random((n_particles, dim))
        social = _social_targets()
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (social - X)
        X = np.clip(X + V, lb, ub)
        f = np.array([obj(x) for x in X])
        imp = f < pbest_f
        pbest[imp], pbest_f[imp] = X[imp], f[imp]
        g = int(np.argmin(pbest_f))
        if pbest_f[g] < gbest_f:
            gbest, gbest_f = pbest[g].copy(), float(pbest_f[g])
    return gbest, gbest_f


SIGMA_COND_MAX = 1e12
"""Condition number of Sigma above which a fit is on the Sigma->0 boundary.

Measured, not chosen. The degeneracy census over the LSST bright arm (712
records, 2136 mv fits) splits cleanly at this value: of the 818 fits with an
interior Sigma only 8 exceed it, while of the 613 collapsed fits 611 do. The
two populations barely overlap, and the separation survives the change of
parameterization that a threshold on the Cholesky log-diagonal does not.
"""


def sigma_condition(theta, d, p, q):
    """Condition number of the driving covariance encoded in a full theta.

    ``theta`` is the packed vector fit() optimizes, mu included; the trailing d
    mean components are dropped before unpacking. Returns inf when Sigma is
    singular or theta cannot be unpacked, so callers can treat "unusable" and
    "maximally ill conditioned" the same way.

    Parameters
    ----------
    theta : ndarray of shape (n_theta,)
        Packed parameter vector, the d band means last.
    d, p, q : int
        Number of bands, AR order and MA order.
    """
    try:
        _, _, Sig = unpack_params_jones(np.asarray(theta, float)[:-d], d, p, q)
        ev = np.linalg.eigvalsh(np.asarray(Sig, float))
        emin, emax = float(ev.min()), float(ev.max())
        return emax / emin if emin > 0.0 else np.inf
    except Exception:
        return np.inf


def restart_quality_tier(theta, score, d, p, q, cond_max=None, grad=None,
                         gtol_rel=1e-4):
    """Rank band for a scorable restart. Higher is better.

    3  stationary and well conditioned -- an interior maximum
    2  well conditioned, not stationary -- interior but unfinished
    1  ill conditioned -- on the Sigma->0 boundary, whatever its gradient
    0  unscorable (set by fit(), never returned here)

    The ORDER matters and is not the obvious one. Stationarity on its own is
    worse than useless as a rank key: the likelihood asymptotes as Sigma_bb->0,
    so boundary points have a vanishing gradient and pass the stationarity test
    MORE often than interior ones (75.3% vs 72.8% in the census). Tiering on it
    alone would promote the degenerate fits over the salvageable ones, which is
    the opposite of the intent. Conditioning has to gate it, and an unfinished
    interior search outranks a boundary point because it is the one that more
    polishing can still rescue.

    Both gates are opt-in. With cond_max and grad left at None every restart is
    tier 1, which is the historical ranking exactly, so the arms fitted to date
    are unaffected and remain reproducible.

    Parameters
    ----------
    theta : ndarray of shape (n_theta,)
        Packed parameter vector of the restart's end point.
    score : float
        The restart's objective value at ``theta``; it sets the scale of the
        stationarity test.
    d, p, q : int
        Number of bands, AR order and MA order.
    cond_max : float or None
        Largest condition number of Sigma that counts as well conditioned
        (`sigma_condition`). None turns the conditioning gate off.
    grad : callable or None
        ``grad(theta)`` returns the gradient norm of the objective at ``theta``.
        None turns the stationarity gate off.
    gtol_rel : float
        Stationary means ``grad(theta) <= gtol_rel * max(1, |score|)``.
    """
    tier = 1
    if cond_max is not None:
        if sigma_condition(theta, d, p, q) > float(cond_max):
            return 1
        tier = 2
    if grad is not None and tier == 2:
        try:
            gn = float(grad(np.asarray(theta, float)))
        except Exception:
            return tier
        if np.isfinite(gn) and gn <= gtol_rel * max(1.0, abs(score)):
            tier = 3
    return tier


def fit(data, p, q=0, n_restarts=20, method="BFGS",
        warm_theta=None, seed=None, use_dual_annealing=False,
        no_local_search=False, final_polish=False, slopes=None,
        chol_ridge_lambda=0.0, chol_ridge_center=0.0,
        ar_band_lambda=None, ma_band_lambda=None,
        chol_ridge_onesided=False, chol_ridge_center_hi=None,
        ar_damping_lambda=None, pole_zero_lambda=None,
        ar_pool_lambda=None, ma_pool_lambda=None,
        corr_ridge_lambda=0.0, diag_load_lambda=0.0,
        ma_above_ar=False, maxiter=1000,
        use_jax_grad=False, jax_gtol=1e-5, overdamped_reset=False,
        pso_polish=False, pso_particles=40, pso_iters=200,
        random_start_damping="under", local_only=False,
        pso_w=0.72, pso_c1=1.49, pso_c2=1.49, pso_topology="global",
        restart_score=None, restart_cond_max=None, restart_grad=None,
        restart_gtol_rel=1e-4, precondition=None, fd_value="numpy",
        priors=None, options=None):
    """
    Fit MCARMA(p, q) by penalized maximum likelihood with random restarts.

    This is the single-stage fitter. ``mcarma.fit`` (the two-stage estimator the
    papers use) calls it for both stages. Each restart runs a local optimizer in
    the unconstrained log parameterization; the best restart wins.

    Restarts from a warm start:

    - restart 1 starts at ``warm_theta`` exactly;
    - restarts 2 to ``n_restarts // 2`` add Gaussian jitter (sd 1e-3);
    - the rest start from random draws;
    - for p >= 2, damping-reset seeds (underdamped, and overdamped when asked)
      are added.

    Parameters
    ----------
    data : ObservationData
        The light curve.
    p : int
        AR order.
    q : int, default 0
        MA order.
    n_restarts : int, default 20
        Number of restarts.
    method : str, default "BFGS"
        scipy local optimizer. ``"L-BFGS-B"`` adds box bounds.
    warm_theta : ndarray, optional
        Starting theta for the first restarts.
    seed : int, optional
        Seed for the random starts.
    use_dual_annealing : bool, default False
        Use scipy's ``dual_annealing`` over a box (+/-20 for the AR, MA and
        Cholesky diagonal entries, +/-50 for the off-diagonal and mean entries)
        with ``maxiter = 100 n_restarts``, instead of restarts.
    no_local_search : bool, default False
        Passed to ``dual_annealing``.
    final_polish : bool, default False
        Run one BFGS polish after ``dual_annealing``.
    slopes : ndarray of shape (d,), optional
        Per-band slopes of a known linear trend, modeled inside the likelihood
        and returned in the result. None means no trend.
    chol_ridge_lambda : float, default 0.0
        Strength of the prior on the Cholesky log-variances ``log Sigma_bb``.
        0 turns it off.
    chol_ridge_center : float or array_like of shape (d,), default 0.0
        Center of that prior (the floor of the soft box), in ``log Sigma_bb``.
    ar_band_lambda : float, optional
        Strength of the soft prior that keeps the AR root frequencies inside
        the band the cadence can observe. If both band lambdas are None, a
        near-hard hinge (scale 1e8) is used instead.
    ma_band_lambda : float, optional
        The same for the MA root frequencies.
    chol_ridge_onesided : bool, default False
        Penalize only ``log Sigma_bb`` below the center (a soft floor) instead
        of a symmetric Gaussian.
    chol_ridge_center_hi : array_like of shape (d,), optional
        Upper center that turns the one-sided floor into a two-sided soft box.
    ar_damping_lambda : float, optional
        Strength of a one-sided floor on the damping ``|Re lambda_k|`` of the
        AR poles. None or 0 turns it off.
    pole_zero_lambda : float, optional
        Penalizes an MA zero approaching an AR pole (the (2,1) to (1,0)
        redundancy). None or 0 turns it off.
    ar_pool_lambda : float, optional
        Partial pooling: shrinks each band's log AR root frequencies (and the
        damping ratios of quadratic factors) toward their mean across bands.
    ma_pool_lambda : float, optional
        The same for the MA root frequencies.
    corr_ridge_lambda : float, default 0.0
        Ridge that shrinks the off-diagonal correlations of Sigma toward 0.
    diag_load_lambda : float, default 0.0
        Inside the likelihood, Sigma is replaced by
        ``Sigma + diag_load_lambda * mean(diag Sigma) * I``.
    ma_above_ar : bool, default False
        Start the MA zero above the AR pole frequency in random starts.
    maxiter : int, default 1000
        Iteration limit of each local optimization.
    use_jax_grad : bool, default False
        Use the JAX analytic gradient where the order and penalties allow it;
        otherwise scipy uses finite differences.
    jax_gtol : float, default 1e-5
        Gradient tolerance of the optimizer when ``use_jax_grad`` is on.
    fd_value : {"numpy", "jax"}, default "numpy"
        How the objective is evaluated in the local restarts that use
        finite-difference gradients. "numpy" calls ``neg_loglik``. "jax" calls
        ``jax_loglik.make_scipy_value``, a compiled copy of the same function
        (same priors, including the legacy hinge, and the same 1e10 rejections)
        that agrees with it to rounding; scipy still differences it, so the
        search is the same up to rounding. Used only where
        ``jax_loglik.supports`` holds and the JAX gradient is not in use; the
        global-search and PSO paths keep ``neg_loglik``. Experimental.
    priors : mcarma.Priors, optional
        The penalty keywords above as one object (added in 0.4.0). Its fields
        fill in the keywords left at their defaults; a keyword set both ways
        to different values raises TypeError.
    options : mcarma.OptimizerOptions, optional
        The same for the search keywords (restarts, optimizer, swarm).
    overdamped_reset : bool, default False
        For p >= 2 with a warm start, add a seed in the overdamped basin.
    pso_polish : bool, default False
        After the restarts, run a bounded particle swarm seeded at the best
        point. It can only improve on that point.
    pso_particles : int, default 40
        Swarm size.
    pso_iters : int, default 200
        Swarm iterations.
    random_start_damping : Literal["under", "over", "both"], default "under"
        Damping of random starts for quadratic AR factors: underdamped,
        overdamped, or a coin flip per factor. "over" and "both" also turn on
        ``overdamped_reset``.
    local_only : bool, default False
        With a valid ``warm_theta``, search from it alone: no jitter, random or
        reset seeds. The result is then a pure local descent and its objective
        cannot exceed the objective at ``warm_theta``. Stage 2 uses this.
    pso_w : float, default 0.72
        Swarm inertia weight.
    pso_c1 : float, default 1.49
        Pull toward each particle's own best.
    pso_c2 : float, default 1.49
        Pull toward the neighborhood best.
    pso_topology : Literal["global", "ring"], default "global"
        Neighborhood of the social term.
    restart_score : callable, optional
        ``theta -> score`` (higher is better) used to rank restarts. None ranks
        on the objective each restart minimized. Pass it when the result is
        reported on a different function than the one minimized (stage 2).
    restart_cond_max : float, optional
        Condition number of Sigma above which a restart counts as on the
        ``Sigma -> 0`` boundary and ranks below every well-conditioned restart.
        1e12 separates the two in our fits. None turns the gate off.
    restart_grad : callable, optional
        ``theta -> max |gradient|`` of the reported likelihood. Ranks a
        converged well-conditioned restart above one that has not converged.
        Used only together with ``restart_cond_max``.
    restart_gtol_rel : float, default 1e-4
        A restart counts as converged when
        ``max |gradient| <= restart_gtol_rel * max(1, |score|)``.
    precondition : Literal["curvature"] or None, optional
        Search in ``z = theta / scales``, with ``scales`` from the Hessian
        diagonal at the warm start (``curvature_scales``). Needs
        ``use_jax_grad``; falls back to the raw search if the Hessian fails. The
        returned theta and SEs are in theta coordinates.

    Returns
    -------
    dict
        ``theta``; the state space ``F``, ``G``, ``H``, ``Sigma``; ``mu``;
        ``ar_factors`` and ``ma_factors``; ``loglik`` (the penalized objective
        at the optimum, sign flipped); ``loglik_pure`` (the log-likelihood
        without penalty, for AICc); ``success``; ``R``; ``hess_inv``;
        ``slopes``; ``diag_load_lambda``; and ``restarts``, which records the
        number attempted and finite, the winning restart, how they were ranked
        (``ranked_by``), how many could not be scored, and whether the search
        was preconditioned.

    Notes
    -----
    With both band lambdas None the band prior is a near-hard hinge with scale
    1e8. The two-stage estimator passes 0 in stage 2 to turn it off.

    A restart whose score is not finite ranks below every scorable restart and
    is returned only when no restart could be scored
    (``restarts["ranked_by"] == "objective_fallback"``).
    """
    if priors is not None or options is not None:
        from dataclasses import fields as _fields
        from .options import Priors, OptimizerOptions, merge_into_kwargs
        _given = locals()
        _grouped = [f.name for f in _fields(Priors) + _fields(OptimizerOptions)]
        merged = merge_into_kwargs({n: _given[n] for n in _grouped}, priors, options)
        return fit(data, p, q, warm_theta=warm_theta, seed=seed, slopes=slopes, **merged)

    d       = data.d
    n_ar    = d * p
    n_ma    = d * q
    n_chol  = d * (d + 1) // 2
    n_theta = n_ar + n_ma + n_chol + d

    bounds = ([(None, None)] * n_ar
            + [(None, None)] * n_ma
            + [(None, None)] * n_chol
            + [(None, None)] * d)

    best_ll     = -np.inf
    # The value restarts are ranked against. It IS best_ll unless restart_score
    # is given, in which case the two come apart and best_ll stays the objective
    # value purely for the log line and the provenance block.
    best_score  = -np.inf
    # Ranking tier, so a restart that restart_score cannot score can still be
    # returned as a last resort without ever outranking one it can. Tier 1 is
    # scored on restart_score (on the objective when no restart_score is given);
    # tier 0 is a restart whose reported likelihood is undefined, ranked among
    # its own kind on the objective. Dropping tier-0 restarts outright instead
    # makes fit() raise "All optimisation restarts failed" whenever EVERY
    # restart lands where the reported likelihood is undefined, which is a real
    # case and not a pathological one: an optimum of the LOADED model can sit at
    # a Sigma that is singular unloaded, so the plain likelihood is nan there.
    # Raising loses the point entirely, and a caller that runs its stage-2
    # attempt inline rather than through finish_mle (fit_lsst_downsample.fit_one)
    # skips its whole escalation-and-fallback path on the exception and reports
    # the loaded stage-1 fit as if it were unloaded. Returning the point lets the
    # caller's own acceptance test reject it on the merits, which is what the
    # escalation ladder is for.
    best_tier    = -1
    n_unscorable = 0
    best_result = None
    rng         = np.random.default_rng(seed)

    # Restart accounting (meeting item 11, 2026-08-19). Under the two-stage
    # estimator the penalized search and the plain-likelihood finish are two
    # separate calls into fit(), and a pooled restart count cannot say whether a
    # stage-2 success=False is a stage-2 failure or a stage-1 handoff that was
    # never good enough. Each call therefore reports its own budget, how many
    # restarts produced a finite objective, and which one won.
    n_attempted = 0
    n_finite    = 0
    best_label  = None
    best_nit    = -1
    best_nfev   = -1

    # Extra args appended to every neg_loglik call so the optional priors
    # (Gaussian Sigma-prior + soft AR/MA band prior) are applied consistently
    # across all optimiser paths. Order matches neg_loglik's positional tail:
    # (chol_ridge_lambda, chol_ridge_center, ar_band_lambda, ma_band_lambda,
    # chol_ridge_onesided, chol_ridge_center_hi, ar_damping_lambda,
    # pole_zero_lambda, ar_pool_lambda, ma_pool_lambda, corr_ridge_lambda,
    # diag_load_lambda).
    ridge_args = (chol_ridge_lambda, chol_ridge_center,
                  ar_band_lambda, ma_band_lambda, chol_ridge_onesided,
                  chol_ridge_center_hi, ar_damping_lambda, pole_zero_lambda,
                  ar_pool_lambda, ma_pool_lambda, corr_ridge_lambda,
                  diag_load_lambda)

    def _quality_tier(x, score):
        return restart_quality_tier(
            x, score, d, p, q,
            cond_max=restart_cond_max, grad=restart_grad,
            gtol_rel=restart_gtol_rel,
        )

    def _record(res, label):
        nonlocal best_ll, best_score, best_result, best_tier, n_unscorable
        nonlocal n_attempted, n_finite, best_label, best_nit, best_nfev

        n_attempted += 1
        # The failure value is finite, so np.isfinite alone lets it through. A
        # BFGS run started where the JAX objective fails gets (1e10, zeros) at
        # x0, stops there and reports success; without this test that x0 came
        # back as the fit whenever every restart failed.
        if is_failure_value(res.fun):
            _log.info(f"[fit] {label}: objective failed (value {res.fun:.3g}), "
                      f"skipping")
            return
        n_finite += 1

        ll = -res.fun
        nit = getattr(res, "nit", -1)
        nfev = getattr(res, "nfev", -1)

        # Rank on the reported function when the caller supplies one, on the
        # minimized objective otherwise. See the restart_score docstring: these
        # are not the same ordering whenever the search and the report disagree,
        # and only the winner ever gets scored on the reported function, so a
        # better point found in a losing restart is lost unless it is ranked
        # here.
        score = ll
        tier  = 1
        if restart_score is not None:
            try:
                score = float(restart_score(np.asarray(res.x, float)))
            except Exception:
                score = float("nan")
            if not np.isfinite(score):
                # Demoted, not dropped: it can only be returned if NO restart
                # was scorable, and the caller's acceptance test still has to
                # pass on it before anything is reported.
                n_unscorable += 1
                tier, score = 0, ll
                _log.info(f"[fit] {label}: obj={ll:.4f} but unscorable on the "
                      f"reported likelihood, demoted")
            else:
                tier = _quality_tier(res.x, score)
                _log.info(f"[fit] {label}: obj={ll:.4f} score={score:.4f} "
                      f"tier={tier}, best={max(score, best_score):.4f} "
                      f"(nit={nit} nfev={nfev} "
                      f"success={getattr(res, 'success', '?')})")
        else:
            _log.info(f"[fit] {label}: ll={ll:.4f}, best={max(ll, best_ll):.4f} "
                  f"(nit={nit} nfev={nfev} success={getattr(res, 'success', '?')})")

        if (tier, score) > (best_tier, best_score):
            best_label, best_nit, best_nfev = label, int(nit), int(nfev)
            try:
                mu_fitted   = res.x[-d:].reshape(d, 1)
                theta_carma = res.x[:-d]

                ar_f, ma_f, Sig = unpack_params_jones(
                    theta_carma, d, p, q
                )

                F_, G_, H_, Sig = build_state_space(
                    ar_f, ma_f, Sig, d, p, q
                )

                # Carry the diagonal loading into the REPORTED state space,
                # mirroring neg_loglik (which loads after build_state_space).
                # Without this the objective maximizes the loaded model while
                # `Sigma`, `loglik_pure` and every downstream consumer (AICc,
                # RTS smoother, PSD, GOF) describe the UNLOADED one, so the
                # reported likelihood is neither model's maximum -- an
                # order-dependent shortfall of exactly the kind two-stage
                # estimation exists to remove. This keeps a single fit() call
                # self-consistent; it is NOT a claim about what AICc should
                # score. Under the two-stage estimator loading is applied in
                # the penalized stage only and dropped for the plain-MLE finish,
                # so the scored optimum is the unloaded one (mcarma.stage2).
                if diag_load_lambda and diag_load_lambda > 0.0:
                    Sig = Sig + diag_load_lambda * (np.trace(Sig) / d) * np.eye(d)

            except Exception:
                return

            # ----------------------------------------------------------
            # Extract optimizer inverse Hessian approximation
            #
            # BFGS:
            #   ndarray
            #
            # L-BFGS-B:
            #   LbfgsInvHessProduct -> convert via todense()
            # ----------------------------------------------------------
            hess_inv = getattr(res, "hess_inv", None)

            try:
                if hess_inv is not None and not isinstance(hess_inv, np.ndarray):
                    if hasattr(hess_inv, "todense"):
                        hess_inv = np.asarray(hess_inv.todense())
                    else:
                        hess_inv = None
            except Exception:
                hess_inv = None

            best_ll = ll
            best_score = score
            best_tier = tier

            # PURE (unpenalized) Kalman log-likelihood at the fitted theta.
            # `ll = -res.fun` above is the *penalized* objective value
            # (pure_ll - penalty - ridge); AIC/AICc must be scored on the pure
            # maximized log-likelihood, not the penalized objective, so we
            # recompute the likelihood term here without any penalty. The fit
            # itself (and the SE Hessian, which is the penalized Hessian) uses the
            # penalized objective. Callers should feed `loglik_pure` to
            # compute_aicc; `loglik` is retained for provenance/back-compat.
            try:
                _lmax = float(np.max(np.real(np.linalg.eigvals(F_))))
                loglik_pure = float(loglik(
                    data.t_obs, data.y_obs, F_, G_, H_, Sig,
                    data.C_list, data.R_list, mu_fitted,
                    slopes=slopes, lambda_max_real=_lmax,
                ))
            except NUMERICAL_ERRORS:
                # NaN, not the penalized ll: AICc on a penalized value would
                # be a different criterion, reported under the same name.
                loglik_pure = float("nan")

            best_result = {
                "F": F_,
                "G": G_,
                "H": H_,
                "Sigma": Sig,
                "mu": mu_fitted,
                "theta": res.x,
                "ar_factors": ar_f,
                "ma_factors": ma_f,
                "loglik": ll,
                "loglik_pure": loglik_pure,
                "success": res.success,
                "R": data.R_list,
                "hess_inv": hess_inv,
                "slopes": slopes,
                # Provenance: which model the returned Sigma/loglik describe.
                "diag_load_lambda": float(diag_load_lambda or 0.0),
            }

    # Declared here (built lazily in the local branch below) so the optional
    # PSO-polish step after either branch can reuse the jax analytic objective.
    jax_fun = None
    # Same reason, plus the provenance block below reads it on every path.
    precond_scales = None

    if use_dual_annealing:
        n_ar   = d * p
        n_ma   = d * q
        n_chol = d * (d + 1) // 2

        da_bounds = []
        da_bounds.extend([(-20.0, 20.0)] * n_ar)
        da_bounds.extend([(-20.0, 20.0)] * n_ma)

        rows, cols = np.tril_indices(d)
        for i, j in zip(rows, cols):
            if i == j:
                da_bounds.append((-20.0, 20.0))
            else:
                da_bounds.append((-50.0, 50.0))

        da_bounds.extend([(-50.0, 50.0)] * d)

        x0 = (
            warm_theta
            if warm_theta is not None
            else prepare_initial_params_safe(data, p, q, rng=rng,
                                             ma_above_ar=ma_above_ar,
                                             zeta_mode=random_start_damping)
        )

        res = dual_annealing(
            neg_loglik,
            bounds=da_bounds,
            args=(data, p, q, slopes) + ridge_args,
            x0=x0,
            seed=int(rng.integers(1 << 31)),
            maxiter=n_restarts * 100,
            no_local_search=no_local_search,
            minimizer_kwargs={
                "method": method,
                "bounds": bounds,
                "options": {
                    "maxiter": 200,
                    "ftol": 1e-7,
                },
            },
        )

        _record(res, "dual_annealing")

        # Hybrid: pure SA explores cheaply (no_local_search), then a SINGLE
        # local BFGS polish refines the annealer's best point — instead of
        # dual_annealing's default per-iteration polish on every accepted step.
        if final_polish:
            polish_kwargs = {
                "method": method,
                "args": (data, p, q, slopes) + ridge_args,
            }
            if method == "L-BFGS-B":
                polish_kwargs["bounds"] = bounds
                polish_kwargs["options"] = {
                    "maxiter": 1000, "ftol": 1e-9, "maxfun": 5000,
                }
            else:  # BFGS
                polish_kwargs["options"] = {"maxiter": 1000, "gtol": 1e-9}

            res_polish = minimize(neg_loglik, res.x, **polish_kwargs)
            _record(res_polish, "final_polish")

    else:
        # Build restart seeds. Standard scheme (unchanged): seed 0 = warm exactly,
        # a few jittered-warm, the rest random. PLUS, whenever a valid warm start is
        # given for p>=2, ALWAYS append one underdamped low-frequency AR reset of it
        # (keeping the warm MA/cov/mu). A (2,0)-inherited warm sits near the zeta~1
        # critical-damping fold; without this extra seed the (2,1) fit cannot reach
        # the underdamped truth basin and collapses below (2,0). Appending (rather
        # than replacing) keeps it even at n_restarts=1 (the bootstrap path).
        seeds = []
        warm_ok = warm_theta is not None and len(warm_theta) == n_theta
        if local_only and warm_ok:
            # Pure local descent from the warm point. Every appended seed below
            # is a jump to another basin, and the winner across seeds is picked
            # on the MINIMIZED objective, so with the extra seeds in play a
            # "better" restart can score worse on the objective the caller
            # reports. Dropping them is what makes the finish monotone.
            n_restarts = 1
        for i in range(n_restarts):
            use_warm = (
                i == 0
                and warm_theta is not None
                and len(warm_theta) == n_theta
            )
            if use_warm:
                seeds.append(warm_theta.copy())
            elif warm_theta is not None and i < n_restarts // 2:
                seeds.append(warm_theta.copy()
                             + rng.normal(scale=1e-3, size=n_theta))
            else:
                seeds.append(prepare_initial_params_safe(
                    data, p, q, rng=rng, ma_above_ar=ma_above_ar,
                    zeta_mode=random_start_damping))
        if warm_ok and p >= 2 and not local_only:
            try:
                seeds.append(_underdamped_ar_reset(warm_theta, data, p, q, rng))
            except Exception:
                pass
            # meeting 7/17 #9 + 7/23 #2: also seed the OVERDAMPED basin (real
            # quasars are overdamped). Auto-on when the random start is asked to
            # span overdamped, so both the pure-random restarts AND the warm
            # reset seed cover the overdamped corner.
            if overdamped_reset or random_start_damping in ("over", "both"):
                try:
                    seeds.append(_overdamped_ar_reset(warm_theta, data, p, q, rng))
                except Exception:
                    pass

        # Optional JAX analytic gradient. scipy BFGS otherwise finite-differences
        # the gradient (~n_theta+1 Kalman passes per line-search step) and, with
        # gtol=1e-9, never converges so every fit burns maxiter. The JAX path
        # returns value+grad in one reverse-mode pass and runs with a looser
        # gtol. Only engaged when (p,q) and the prior config are representable
        # (jax_loglik.supports) AND a soft band prior is active (the legacy hard
        # hinge used when both band lambdas are None is not mirrored in JAX).
        jax_fun = None
        jax_prior = {}
        if use_jax_grad:
            from .jax_loglik import supports as _jax_supports, make_scipy_objective
            band_active = (ar_band_lambda is not None) or (ma_band_lambda is not None)
            if (_jax_supports(p, q, ar_pool_lambda, ma_pool_lambda, pole_zero_lambda)
                    and band_active):
                jax_prior = dict(
                    chol_ridge_lambda=chol_ridge_lambda,
                    chol_ridge_center=chol_ridge_center,
                    ar_band_lambda=ar_band_lambda, ma_band_lambda=ma_band_lambda,
                    chol_ridge_onesided=chol_ridge_onesided,
                    chol_ridge_center_hi=chol_ridge_center_hi,
                    ar_damping_lambda=ar_damping_lambda,
                    corr_ridge_lambda=corr_ridge_lambda,
                    diag_load_lambda=diag_load_lambda)
                try:
                    jax_fun = make_scipy_objective(
                        data, p, q, slopes=slopes, **jax_prior)
                except Exception as exc:
                    _log.warning(f"[fit] JAX grad unavailable ({exc}); using FD gradient")
                    jax_fun = None
            else:
                _log.warning("[fit] use_jax_grad requested but config unsupported "
                      "(need q < p, a soft band prior, no pooling); "
                      "using FD gradient")

        # Curvature preconditioning (opt-in via precondition="curvature").
        # See curvature_scales for why: the surface is stretched by about twelve
        # decades of curvature and BFGS starts from an identity inverse Hessian,
        # so without this most of the iteration budget is spent learning the
        # scaling instead of descending. Built ONCE, at the warm start when
        # there is one, and shared by every seed so the restarts stay comparable
        # to one another and to a run with the option off. Requires the JAX
        # objective, since the scales come from the exact Hessian diagonal of
        # the same penalized function the search minimizes.
        precond_scales = None
        if jax_fun is not None and precondition is not None:
            if isinstance(precondition, str):
                if precondition != "curvature":
                    raise ValueError(
                        f"precondition must be 'curvature', a scales array or "
                        f"None; got {precondition!r}")
                ref = np.asarray(warm_theta if warm_ok else seeds[0], float)
                try:
                    precond_scales = curvature_scales_at(
                        data, p, q, ref, slopes=slopes, **jax_prior)
                    _log.info(f"[fit] preconditioner: scales "
                          f"{precond_scales.min():.3e}.."
                          f"{precond_scales.max():.3e} "
                          f"(ref={'warm' if warm_ok else 'seed0'})")
                except Exception as exc:
                    # Never fatal: an unavailable preconditioner just means the
                    # old search, which is what every fit to date already ran.
                    _log.warning(f"[fit] preconditioner unavailable ({exc}); "
                          f"searching in raw coordinates")
                    precond_scales = None
            else:
                # Precomputed scales from curvature_scales_at. Length is checked
                # because a silently mismatched vector would broadcast into a
                # wrong-but-finite search rather than failing.
                cand = np.asarray(precondition, float)
                if cand.shape != (n_theta,):
                    raise ValueError(
                        f"precondition scales have shape {cand.shape}, "
                        f"expected ({n_theta},)")
                precond_scales = cand

        # Optional compiled value for the finite-difference restarts.
        fd_fun = None
        if fd_value not in ("numpy", "jax"):
            raise ValueError(f"fd_value must be 'numpy' or 'jax', got {fd_value!r}")
        if fd_value == "jax" and jax_fun is None:
            from .jax_loglik import supports as _jax_supports, make_scipy_value
            # The compiled copy of neg_loglik (numpy_mirror) covers p <= 2, q <= 1.
            if (p <= 2 and q <= 1
                    and _jax_supports(p, q, ar_pool_lambda, ma_pool_lambda, pole_zero_lambda)):
                try:
                    fd_fun = make_scipy_value(
                        data, p, q, slopes=slopes,
                        chol_ridge_lambda=chol_ridge_lambda,
                        chol_ridge_center=chol_ridge_center,
                        ar_band_lambda=ar_band_lambda, ma_band_lambda=ma_band_lambda,
                        chol_ridge_onesided=chol_ridge_onesided,
                        chol_ridge_center_hi=chol_ridge_center_hi,
                        ar_damping_lambda=ar_damping_lambda,
                        corr_ridge_lambda=corr_ridge_lambda,
                        diag_load_lambda=diag_load_lambda)
                except Exception as exc:
                    _log.warning(f"[fit] compiled value unavailable ({exc}); "
                                 f"using neg_loglik")
                    fd_fun = None

        n_seeds = len(seeds)
        for i, theta0 in enumerate(seeds):

            if jax_fun is not None:
                # value+grad in one pass; looser gtol since the analytic grad is
                # exact (no FD noise to chase down to 1e-9).
                fun_i, x0_i, bounds_i = jax_fun, theta0, bounds
                if precond_scales is not None:
                    fun_i = precondition_objective(jax_fun, precond_scales)
                    x0_i = np.asarray(theta0, float) / precond_scales
                    if method == "L-BFGS-B" and bounds is not None:
                        bounds_i = [
                            (None if lo is None else lo / sc,
                             None if hi is None else hi / sc)
                            for (lo, hi), sc in zip(bounds, precond_scales)
                        ]
                res = minimize(
                    fun_i, x0_i, jac=True, method=method,
                    options=({"maxiter": maxiter, "ftol": 1e-9,
                              "maxfun": maxiter * 5, "gtol": jax_gtol}
                             if method == "L-BFGS-B"
                             else {"maxiter": maxiter, "gtol": jax_gtol}),
                    **({"bounds": bounds_i} if method == "L-BFGS-B" else {}),
                )
                if precond_scales is not None:
                    # Back to theta BEFORE _record: everything downstream of
                    # here (the tier gates, the reported theta, the hess_inv the
                    # SEs are read off) lives in theta space and must not know
                    # the search was reparameterized.
                    res = unscale_result(res, precond_scales)
                _record(res, f"Restart {i+1}/{n_seeds} [jax]")
                continue

            minimize_kwargs = {
                "method": method,
                "args": (data, p, q, slopes) + ridge_args,
            }

            if method == "L-BFGS-B":
                minimize_kwargs["bounds"] = bounds
                minimize_kwargs["options"] = {
                    "maxiter": maxiter,
                    "ftol": 1e-9,
                    "maxfun": maxiter * 5,
                }

            else:  # BFGS
                minimize_kwargs["options"] = {
                    "maxiter": maxiter,
                    "gtol": 1e-9,
                }

            if fd_fun is not None:
                minimize_kwargs["args"] = ()
            res = minimize(
                neg_loglik if fd_fun is None else fd_fun,
                theta0,
                **minimize_kwargs,
            )

            _record(res, f"Restart {i+1}/{n_seeds}")

    # ------------------------------------------------------------------
    # PSO polish (meeting 7/17 #7). Optional honest global refinement: run a
    # bounded numpy particle swarm SEEDED at the best local optimum, then
    # sharpen the swarm's best with one local minimize. _record keeps it only
    # if it beats the incumbent, so this never lowers the fit. This is the
    # legitimate version of the deprecated overdamped-init arm -- it explores
    # basin structure derivative-free but, unlike that arm, does NOT drive
    # Sigma->0 (the 7/17 pso_diagnostic confirmed a real (2,1) loglik gap with
    # no Sigma collapse). Runs after the local restarts OR dual annealing.
    if pso_polish and best_result is not None:
        x_inc = np.asarray(best_result["theta"], float)

        def _pso_pen(x):
            try:
                v = neg_loglik(x, data, p, q, slopes, *ridge_args)
                return float(v) if np.isfinite(v) else 1e18
            except Exception:
                return 1e18

        # Per-block search half-width (log-param space): AR/MA wide, Cholesky
        # moderate, mu tight -- matches the standalone pso_diagnostic box.
        delta = np.concatenate([
            np.full(n_ar + n_ma, 5.0),
            np.full(n_chol, 2.0),
            np.full(d, 0.5),
        ])
        x_pso = None
        try:
            x_pso, _ = _pso_search(
                _pso_pen, x_inc, delta,
                n_particles=pso_particles, iters=pso_iters,
                seed=int(rng.integers(1 << 31)),
                w=pso_w, c1=pso_c1, c2=pso_c2, topology=pso_topology)
        except Exception as exc:
            _log.warning(f"[fit] PSO polish failed ({exc}); keeping incumbent")

        if x_pso is not None:
            # Sharpen the swarm best with one local minimize (jax grad when the
            # config supports it, FD otherwise). Same optimiser/objective as the
            # production restarts, so this opens no Sigma-collapse basin the
            # warm-start path would not already have reached.
            if jax_fun is not None:
                res_pso = minimize(
                    jax_fun, x_pso, jac=True, method=method,
                    options=({"maxiter": maxiter, "ftol": 1e-9,
                              "maxfun": maxiter * 5, "gtol": jax_gtol}
                             if method == "L-BFGS-B"
                             else {"maxiter": maxiter, "gtol": jax_gtol}),
                    **({"bounds": bounds} if method == "L-BFGS-B" else {}))
            else:
                res_pso = minimize(
                    neg_loglik, x_pso,
                    args=(data, p, q, slopes) + ridge_args, method=method,
                    options=({"maxiter": maxiter, "ftol": 1e-9,
                              "maxfun": maxiter * 5}
                             if method == "L-BFGS-B"
                             else {"maxiter": maxiter, "gtol": 1e-9}),
                    **({"bounds": bounds} if method == "L-BFGS-B" else {}))
            _record(res_pso, "pso_polish")

    if best_result is None:
        raise RuntimeError("All optimisation restarts failed.")

    # Per-call restart provenance. `winning_restart` is the label of the restart
    # whose optimum is being returned, so a fit that won on its first try and
    # one that needed the last of four are distinguishable after the fact.
    best_result["restarts"] = {
        "budget": int(n_restarts),
        "attempted": int(n_attempted),
        "finite": int(n_finite),
        "winning_restart": best_label,
        "winning_nit": int(best_nit),
        "winning_nfev": int(best_nfev),
        "success": bool(best_result.get("success", False)),
        # Which function decided the winner, so a fit ranked on the reported
        # likelihood is distinguishable after the fact from one ranked on the
        # objective it happened to minimize.
        # "objective_fallback" means restart_score could not score a single
        # restart and the objective-ranked point is coming back as a last
        # resort, so the ranking fix did not apply to this fit at all.
        "ranked_by": ("objective" if restart_score is None else
                      ("restart_score" if best_tier >= 1
                       else "objective_fallback")),
        "unscorable": int(n_unscorable),
        # Rank band of the winner (see _quality_tier): 3 interior+stationary,
        # 2 interior+unfinished, 1 ill conditioned or gates off, 0 unscorable.
        # A reported fit at tier 1 with the gates ON is on the Sigma->0
        # boundary and every restart was, which is the case where the MLE does
        # not exist rather than the case where the search failed.
        "winning_tier": int(best_tier),
        "tier_gated": bool(restart_cond_max is not None or restart_grad is not None),
        # Whether the search ran in curvature-scaled coordinates. A fit with
        # this False ran the historical un-preconditioned search, so the two
        # populations stay separable in any later comparison of the arms.
        "preconditioned": bool(precond_scales is not None),
    }

    return best_result
