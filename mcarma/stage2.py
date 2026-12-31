# -*- coding: utf-8 -*-
"""Stage-2 MLE finish: an ordinary-likelihood optimization, started from the
stage-1 penalized point, that is not allowed to end below where it started.

Why this module exists
----------------------
Stage 1 optimizes a penalized likelihood of the *loaded* model (the driving
covariance enters the state space as Sigma + lam * mean(diag Sigma) * I).
Stage 2 optimizes the ordinary likelihood of the *unloaded* model. Keeping
whichever of the two points scores higher on the ordinary likelihood makes the
reported number monotone, but it does not make the reported point an MLE: the
stage-1 point was never optimized against the ordinary likelihood and need not
be stationary for it.

So retry stage 2 instead of falling back to stage 1. Two things let the old
single attempt finish below its own starting value, and both are settings
rather than facts about the likelihood surface:

1. The search minimized the JAX objective while the result was scored with the
   Kalman ``neg_loglik``. The two agree to six decimals at a sane theta and not
   at all in the extremes, so descent in one is not descent in the other.
2. ``fit`` appends damping-reset seeds for p >= 2 and returned the best seed by
   the minimized objective, so the returned point could be another basin's
   optimum that scores worse than the start on the reported likelihood. The
   multi-seed rung now passes ``restart_score=plain_ll``, so the seeds are
   ranked on the same function the acceptance test uses and a better seed is no
   longer discarded unscored. The escalation below still covers what ranking
   cannot: a rung whose every seed lands badly.

The ladder below removes them one at a time and ends with a search that
minimizes exactly the function the result is scored on, from exactly the
starting point, with nothing else in play.

The caller gets ``converged`` and ``attempt`` so a residual failure stays
visible: when no attempt passes both checks, the point with the highest
log-likelihood among the start and the attempts' end points is returned with
``converged=False``.
"""
import logging

import numpy as np
from scipy.optimize import minimize

from .penalized import fit, neg_loglik, curvature_scales_at
from .objective import is_failure_value

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["finish_mle", "plain_grad_norm", "plain_ll"]

_log = logging.getLogger(__name__)

# Explicit zeros, not omitted: with both band lambdas None, neg_loglik takes the
# legacy near-hard hinge instead of the soft band prior, so dropping the kwargs
# swaps one penalty for another rather than removing it.
PLAIN_PK = {"ar_band_lambda": 0.0, "ma_band_lambda": 0.0}

# The ordered attempt names. Least restrictive first, so an arm that never had
# a problem reproduces what production already ran and stays comparable.
LADDER = ("jax_multi", "jax_local", "kalman_local", "nelder_mead")


def plain_ll(theta, data, p, q, slopes=None):
    """
    The ordinary log-likelihood: no penalty, no hinge, no diagonal loading.

    Every number the stage-2 ladder compares comes from this function.

    Parameters
    ----------
    theta : ndarray
        Parameter vector ``[AR | MA | Cholesky | mu]``.
    data : ObservationData
        The light curve.
    p : int
        AR order.
    q : int
        MA order.
    slopes : ndarray of shape (d,), optional
        Per-band slopes of a known linear trend. These are part of the
        likelihood, so pass the same slopes as the fit (None means no trend).

    Returns
    -------
    float
        The log-likelihood.
    """
    return _objective_ll(theta, data, p, q, slopes, PLAIN_PK)


def plain_score(theta, data, p, q, slopes=None):
    """
    The reported ``ll`` and ``aicc`` of a fit at ``theta``.

    Any code that sets or changes a fit's theta takes its ll and AICc from
    here, so the three numbers always belong to one point (REVISION-FLUX.md
    item E: the SE pass once moved theta and kept the old ll).

    Parameters
    ----------
    theta : ndarray
        Parameter vector ``[AR | MA | Cholesky | mu]``; its length is k.
    data : ObservationData
        The light curve; ``data.n`` is the number of observations.
    p : int
        AR order.
    q : int
        MA order.
    slopes : ndarray of shape (d,), optional
        Per-band trend slopes, as in :func:`plain_ll`.

    Returns
    -------
    ll : float
        :func:`plain_ll` at ``theta``; NaN where the likelihood has no value.
    aicc : float
        ``-2 ll + 2 k + 2 k (k + 1) / (n - k - 1)``; NaN when ``ll`` is.
    """
    from .selection import compute_aicc
    ll = plain_ll(theta, data, p, q, slopes=slopes)
    if not np.isfinite(ll):
        return float("nan"), float("nan")
    return ll, float(compute_aicc(ll, len(theta), data.n))


def _objective_ll(theta, data, p, q, slopes, pk):
    """Minus neg_loglik under the objective settings ``pk``: the ordinary
    log-likelihood for PLAIN_PK, the penalized one when ``pk`` keeps priors."""
    try:
        v = float(-neg_loglik(np.asarray(theta, float), data, p, q,
                              slopes=slopes, **pk))
    except Exception:
        return float("nan")
    return float("nan") if is_failure_value(-v) else v


def plain_grad_norm(theta, data, p, q, use_jax=True, slopes=None):
    """
    Sup-norm of the gradient of the ordinary log-likelihood at ``theta``.

    Reported as evidence of stationarity, not enforced, so it returns NaN
    instead of raising when no gradient can be computed.

    Parameters
    ----------
    theta : ndarray
        Parameter vector ``[AR | MA | Cholesky | mu]``.
    data : ObservationData
        The light curve.
    p : int
        AR order.
    q : int
        MA order.
    use_jax : bool, default True
        Use the JAX gradient where the order supports it, else finite
        differences.
    slopes : ndarray of shape (d,), optional
        Per-band slopes of a known linear trend. None means no trend.

    Returns
    -------
    float
        ``max |gradient|``, or NaN.
    """
    return _objective_grad_norm(theta, data, p, q, use_jax, slopes, PLAIN_PK)


def _objective_grad_norm(theta, data, p, q, use_jax, slopes, pk):
    """Gradient sup-norm of the objective ``pk`` names (see _objective_ll)."""
    theta = np.asarray(theta, float)
    if use_jax:
        try:
            from .jax_loglik import supports, make_scipy_objective
            if supports(p, q):
                fun = make_scipy_objective(data, p, q, slopes=slopes, **pk)
                v, g = fun(theta)
                g = np.asarray(g, float)
                # make_scipy_objective returns (1e10, zeros) where JAX is not
                # finite. Those zeros are not a gradient: a zero there once
                # certified boundary points as stationary. Fall through to
                # finite differences on the numpy objective instead.
                if not is_failure_value(v) and np.isfinite(g).all():
                    return float(np.max(np.abs(g)))
        except Exception:
            pass
    try:
        f0 = float(neg_loglik(theta, data, p, q, slopes=slopes, **pk))
        if is_failure_value(f0):
            return float("nan")
        step = 1e-5 * np.maximum(1.0, np.abs(theta))
        g = np.empty_like(theta)
        for i in range(theta.size):
            tp = theta.copy()
            tp[i] += step[i]
            fi = float(neg_loglik(tp, data, p, q, slopes=slopes, **pk))
            # A failed neighbour has no likelihood, so no difference can be
            # formed. Where every neighbour failed the old code divided
            # (1e10 - 1e10) and reported a zero gradient.
            if is_failure_value(fi):
                return float("nan")
            g[i] = (fi - f0) / step[i]
        return float(np.max(np.abs(g)))
    except Exception:
        return float("nan")


def _nelder_mead(theta0, data, p, q, maxiter, slopes=None, pk=PLAIN_PK):
    """Derivative-free descent on the scoring function itself.

    Last resort, and the only attempt that cannot be defeated by a line search
    on a different objective: the simplex keeps its best vertex, so the point it
    returns is never worse than ``theta0``. It is weak in this many dimensions,
    which is why it is last rather than first.
    """
    def obj(th):
        try:
            v = float(neg_loglik(np.asarray(th, float), data, p, q,
                                 slopes=slopes, **pk))
        except Exception:
            return 1e10
        return v if np.isfinite(v) else 1e10

    res = minimize(obj, np.asarray(theta0, float), method="Nelder-Mead",
                   options={"maxiter": maxiter, "fatol": 1e-6, "xatol": 1e-6,
                            "adaptive": True})
    return np.asarray(res.x, float), bool(res.success)


def _run_rung(name, data, p, q, theta_start, seed, maxiter, use_jax_grad,
              ma_above_ar, nm_maxiter, slopes, base, precondition,
              n_restarts_multi, tol, pk=PLAIN_PK):
    """Run one ladder rung from ``theta_start``; return (theta, ok, res, error).

    Every rung starts from the same point with the same seed and reads nothing
    another rung produced, which is what lets finish_mle(parallel=True) run the
    rungs side by side and still return what the serial ladder returns.
    """
    res = None
    if name == "nelder_mead":
        try:
            th, ok = _nelder_mead(theta_start, data, p, q, nm_maxiter,
                                  slopes=slopes, pk=pk)
            # The simplex escapes, then a local BFGS from where it landed
            # certifies the point. Two reasons the rung does not stop at the
            # simplex: Nelder-Mead terminates on a small SIMPLEX, which says
            # nothing about the gradient, so its point often fails the
            # stationarity test that decides acceptance; and it returns no
            # curvature, while the SE dispatcher reads hess_inv off the
            # fit() result. Keeping the BFGS point only when it does not
            # fall back means the rung is still monotone.
            pol = fit(data, p, q, n_restarts=1, warm_theta=th,
                      maxiter=maxiter, seed=seed, ma_above_ar=ma_above_ar,
                      use_jax_grad=False, local_only=True,
                      **dict(base, **pk))
            th_pol = None if pol is None else pol.get("theta")
            keep = (th_pol is not None and
                    _objective_ll(th_pol, data, p, q, slopes, pk)
                    >= _objective_ll(th, data, p, q, slopes, pk) - tol)
            if keep:
                th, ok, res = th_pol, bool(pol.get("success", ok)), pol
        except Exception as exc:
            return None, False, None, str(exc)
    else:
        local = name.endswith("_local")
        kw = dict(base)
        kw["use_jax_grad"] = bool(use_jax_grad) and name.startswith("jax")
        kw["local_only"] = local
        kw.update(pk)
        if not local:
            # The multi-seed rung is the one that can hand back another
            # basin's optimum. With local_only=False, fit() appends the
            # damping-reset seeds for p >= 2, and under JAX it ranks those
            # seeds on the objective it minimized rather than on the
            # likelihood this ladder scores them with, so the seed it
            # returns need not be the best one it found and the losers are
            # discarded unscored. Ranking on plain_ll removes that: the same
            # function decides the winner inside fit() and the acceptance
            # test outside it. The local rungs run a single seed, so ranking
            # cannot change their outcome and they are left exactly as
            # production ran them.
            kw["restart_score"] = \
                lambda th: _objective_ll(th, data, p, q, slopes, pk)
        try:
            res = fit(data, p, q,
                      n_restarts=(1 if local else n_restarts_multi),
                      warm_theta=theta_start, maxiter=maxiter, seed=seed,
                      ma_above_ar=ma_above_ar,
                      precondition=precondition, **kw)
        except Exception as exc:
            return None, False, None, str(exc)
        th = None if res is None else res.get("theta")
        ok = bool(res.get("success", False)) if res else False
        if th is None:
            return None, False, None, "no theta"
    return th, ok, res, None


def _rung_worker(name, obs, p, q, rest):
    """Process-pool entry point. The observations travel as plain arrays and
    the ObservationData is rebuilt here, so nothing a parent process cached on
    the object (compiled JAX closures, for one) has to survive pickling."""
    from .observation import ObservationData
    import pickle
    t, y, band, R, d = obs
    data = ObservationData(t, y, band, R, d=d)
    th, ok, res, err = _run_rung(name, data, p, q, *rest)
    if res is not None:
        keep = {}
        for k, v in res.items():
            try:
                pickle.dumps(v)
            except Exception:
                continue
            keep[k] = v
        res = keep
    return th, ok, res, err


class _ParallelRungs:
    """Every rung started at once, one spawned process each, read back in
    ladder order. Spawn rather than fork: the parent has usually initialized
    JAX, and forking a process with live XLA threads can hang. ``close`` kills
    whatever is still running, so once the ladder accepts a rung the slower
    ones behind it stop costing anything, as they would serially."""

    def __init__(self, names, data, rung_args):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        obs = (np.asarray(data.t_obs, float), np.asarray(data.y_obs, float),
               np.asarray(data.band, int),
               np.array([float(r[0, 0]) for r in data.R_list]), int(data.d))
        p, q, rest = rung_args[0], rung_args[1], rung_args[2:]
        self.ex = ProcessPoolExecutor(max_workers=len(names),
                                      mp_context=mp.get_context("spawn"))
        self.futs = [self.ex.submit(_rung_worker, n, obs, p, q, rest)
                     for n in names]

    def __getitem__(self, i):
        try:
            return self.futs[i].result()
        except Exception as exc:
            return None, False, None, f"worker: {exc}"

    def close(self):
        for proc in list(getattr(self.ex, "_processes", {}).values()):
            if proc.is_alive():
                proc.terminate()
        self.ex.shutdown(wait=False, cancel_futures=True)


def _ladder(names, outcomes, data, p, q, rung_args, ll0, tol, gtol_rel,
            use_jax_grad, slopes, best, trail, pk=PLAIN_PK):
    """The rung loop of finish_mle: run (or, in parallel mode, collect) each
    rung in ladder order, score it, and stop at the first accepted one."""
    for i, name in enumerate(names):
        # Serially, a rung runs only if every earlier one failed. In parallel
        # every rung is already running, and this reads them back in ladder
        # order with the same break, so the winner and the trail are the ones
        # the serial ladder would have produced.
        th, ok, res, err = (outcomes[i] if outcomes is not None
                            else _run_rung(name, data, *rung_args))
        if outcomes is not None and err is not None \
                and err.startswith("worker: "):
            # The worker process died (a broken pool fails every future after
            # it), which says nothing about the rung. Run it here instead.
            th, ok, res, err = _run_rung(name, data, *rung_args)
        if err is not None:
            trail.append({"attempt": name, "ll": float("nan"), "error": err})
            continue

        # Scored by the same call every time; the optimizer's own number never
        # enters the comparison. `ll` here is the objective the ladder
        # maximizes: the ordinary likelihood unless keep_prior was given, and
        # then the penalized one (finish_mle reports the ordinary likelihood
        # beside it).
        ll = _objective_ll(th, data, p, q, slopes, pk)
        gnorm = (_objective_grad_norm(th, data, p, q, use_jax_grad, slopes, pk)
                 if np.isfinite(ll) else float("nan"))
        rose = np.isfinite(ll) and (not np.isfinite(ll0) or ll >= ll0 - tol)
        stationary = np.isfinite(gnorm) and \
            gnorm <= gtol_rel * max(1.0, abs(ll))
        trail.append({"attempt": name, "ll": ll, "grad_norm": gnorm,
                      "scipy_success": bool(ok), "rose": bool(rose),
                      "stationary": bool(stationary)})

        cand = {"theta": np.asarray(th, float), "ll": ll, "attempt": name,
                "grad_norm": gnorm, "ok": bool(rose and stationary),
                "res": res}
        # Prefer a point that qualifies as an MLE over one that merely scores
        # higher, so a non-stationary excursion cannot displace a converged
        # optimum. Among equals, the higher likelihood wins.
        if np.isfinite(ll) and (
                (cand["ok"] and not best["ok"])
                or (cand["ok"] == best["ok"] and ll > best["ll"] + tol)):
            best = cand
        if cand["ok"]:
            # Rose above its start and is stationary for the ordinary
            # likelihood: an MLE reached from the regularized initialization.
            break

    return best, trail


def finish_mle(data, p, q, theta_start, ll_start=None, seed=0, maxiter=1000,
               use_jax_grad=True, ma_above_ar=False, fit_kwargs=None,
               tol=1e-8, gtol_rel=1e-4, nm_maxiter=4000, attempts=None,
               precondition=None, slopes=None, parallel=False,
               keep_prior=None):
    """
    Maximize the ordinary likelihood from ``theta_start`` (stage 2).

    Runs a ladder of optimizers in order and stops at the first accepted one.
    An attempt is accepted when it is

    * not worse than the start: ``ll >= ll_start - tol``; and
    * stationary: ``grad_norm <= gtol_rel * max(1, |ll|)``, on the ordinary
      likelihood's own gradient.

    Stationarity is tested directly, not read off scipy's ``success`` flag:
    BFGS reports failure whenever its line search ends on precision loss, which
    happens here at points whose gradient sup-norm is about 1e-4. The flag is
    recorded in the trail but decides nothing.

    Parameters
    ----------
    data : ObservationData
        The light curve.
    p : int
        AR order.
    q : int
        MA order.
    theta_start : ndarray
        Starting point, normally the stage-1 estimate.
    ll_start : float, optional
        Ordinary log-likelihood at ``theta_start``; computed if None.
    seed : int, default 0
        Seed for the restarts inside the rungs.
    maxiter : int, default 1000
        Iteration limit of each gradient-based rung.
    use_jax_grad : bool, default True
        Use the JAX gradient where the order supports it.
    ma_above_ar : bool, default False
        Start new MA zeros above the AR pole frequency.
    fit_kwargs : dict, optional
        Extra keyword arguments for ``mcarma.penalized.fit`` in the first rung; later
        rungs override only what they must.
    tol : float, default 1e-8
        Allowed drop below ``ll_start`` for an accepted attempt.
    gtol_rel : float, default 1e-4
        Relative gradient tolerance of the stationarity test.
    nm_maxiter : int, default 4000
        Iteration limit of the Nelder-Mead rung.
    attempts : sequence of str, optional
        Rungs to run, from ``("jax_multi", "jax_local", "kalman_local",
        "nelder_mead")``. None runs all four in that order; an empty tuple runs
        none and reports the start.
    precondition : Literal["curvature"] or None, optional
        Rescale the search by the diagonal of the Hessian (see
        ``fit.curvature_scales``). Only the JAX rungs use it; the acceptance
        test is still on the ordinary likelihood in theta coordinates.
    slopes : ndarray of shape (d,), optional
        Per-band slopes of a known linear trend. May also be given as a
        ``slopes`` key in ``fit_kwargs``; this argument wins. Every rung and
        every score uses the same value.
    parallel : bool, default False
        Start every rung at once in its own process and read them back in
        ladder order. Rungs still running when one is accepted are stopped.
    keep_prior : dict, optional
        Penalty keyword arguments of ``neg_loglik`` (for example the AR/MA band
        prior and the Sigma soft box) that stage 2 keeps. None, the default,
        maximizes the ordinary likelihood. Given, the ladder maximizes and
        certifies the penalized likelihood instead, while ``ll`` and
        ``ll_start`` are still the ordinary likelihood at those points; the
        penalized values are returned as ``obj`` and ``obj_start``. Diagnostic
        option, not the paper's estimator (DECISIONS.md).

    Returns
    -------
    dict
        ``theta`` and ``ll`` of the winner; ``attempt``, the rung that produced
        it; ``converged``; ``ll_start``; ``grad_norm`` and ``grad_norm_start``
        (gradient sup-norm at the finish and at the start); ``trail``, every
        attempt with its log-likelihood, gradient norm and scipy flag; and
        ``fit_result``, the winning rung's ``fit`` result (None for Nelder-Mead).

    Notes
    -----
    ``ll`` is never below the likelihood at ``theta_start``, because the start
    stays in as the last candidate. The start is returned only when every
    attempt failed, and then ``converged`` is False.
    """
    theta_start = np.asarray(theta_start, float)

    # Resolve slopes before anything scores: the two spellings must collapse to
    # one value here, or a rung could be fit with trends and scored without.
    fit_kwargs = dict(fit_kwargs or {})
    _fk_slopes = fit_kwargs.pop("slopes", None)
    if slopes is None:
        slopes = _fk_slopes

    pk = dict(PLAIN_PK, **keep_prior) if keep_prior else PLAIN_PK
    ll0_plain = plain_ll(theta_start, data, p, q, slopes=slopes) \
        if ll_start is None else float(ll_start)
    # The ladder's baseline is on the objective it maximizes. ll_start is the
    # ordinary likelihood, so with priors kept the start is rescored.
    ll0 = ll0_plain if pk is PLAIN_PK else \
        _objective_ll(theta_start, data, p, q, slopes, pk)

    # The ordinary likelihood's gradient at the PMLE, recorded next to the one
    # at the finish. This is the direct measurement behind retrying rather than
    # falling back: the stage-1 point was optimized against a different
    # function, so there is no reason for this number to be small, and where it
    # is large the PMLE is demonstrably not a stationary point of the likelihood
    # the estimate would be reported on.
    gnorm0 = _objective_grad_norm(theta_start, data, p, q, use_jax_grad,
                                  slopes, pk)

    # Build the curvature scales ONCE, here, rather than letting each rung
    # rebuild them. Every rung starts from theta_start and every rung runs the
    # same plain objective (PLAIN_PK), so the scales are identical across the
    # ladder and the Hessian is the expensive part. Failure is not fatal: it
    # just leaves the rungs in raw coordinates, which is the historical search.
    if isinstance(precondition, str) and precondition == "curvature":
        try:
            precondition = curvature_scales_at(data, p, q, theta_start,
                                               slopes=slopes, **pk)
        except Exception as exc:
            _log.warning(f"[stage2] preconditioner unavailable ({exc}); "
                  f"rungs run in raw coordinates")
            precondition = None

    base = dict(fit_kwargs)
    for k in ("warm_theta", "local_only", "use_jax_grad", "seed", "maxiter",
              "ma_above_ar", "diag_load_lambda", "restart_score",
              "precondition"):
        base.pop(k, None)
    n_restarts_multi = int(base.pop("n_restarts", 1) or 1)
    if slopes is not None:
        # Forwarded to every fit() rung from the one resolved value, so the
        # rungs optimize the same function the scoring calls evaluate.
        base["slopes"] = slopes

    trail = []
    best = {"theta": theta_start, "ll": ll0, "attempt": "start",
            "grad_norm": float("nan"), "ok": False, "res": None}

    # `attempts=()` means run no rungs and report the start, which is the
    # fallback outcome without an optimizer in the way. It is how the
    # fallback contract is tested; `attempts=None` still means the full
    # ladder, so production is unaffected.
    names = tuple(LADDER if attempts is None else attempts)
    rung_args = (p, q, theta_start, seed, maxiter, use_jax_grad, ma_above_ar,
                 nm_maxiter, slopes, base, precondition, n_restarts_multi, tol,
                 pk)
    outcomes = (_ParallelRungs(names, data, rung_args)
                if parallel and len(names) > 1 else None)
    try:
        best, trail = _ladder(names, outcomes, data, p, q, rung_args, ll0,
                              tol, gtol_rel, use_jax_grad, slopes, best, trail,
                              pk=pk)
    finally:
        if outcomes is not None:
            outcomes.close()

    ll_out = best["ll"] if pk is PLAIN_PK else \
        plain_ll(best["theta"], data, p, q, slopes=slopes)
    return {"theta": best["theta"], "ll": ll_out,
            "attempt": best["attempt"], "converged": bool(best["ok"]),
            "ll_start": ll0_plain, "grad_norm": best["grad_norm"],
            "obj": best["ll"], "obj_start": ll0,
            "objective": "plain" if pk is PLAIN_PK else dict(pk),
            "grad_norm_start": gnorm0, "trail": trail,
            # The winning fit()'s own result dict, when a fit() rung won, so a
            # caller can read mu and the state-space matrices off the SAME run
            # that produced theta. None for the Nelder-Mead rung and for a
            # ladder that produced nothing.
            "fit_result": best["res"]}
