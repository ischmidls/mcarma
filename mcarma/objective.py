"""The penalized negative log-likelihood and the curvature preconditioner.

`neg_loglik` is the stage-1 objective: the Kalman log-likelihood plus the
penalties (band priors, damping, pooling, the Sigma soft box, the correlation
ridge and diagonal loading). The preconditioner functions rescale theta by the
curvature at the start so BFGS steps are comparable across coordinates. They
moved here from penalized.py in 0.4.0, which still re-exports them.

Parameterization
----------------
AR and MA polynomial factors are represented in unconstrained log-space using
the Jones-style transform implemented in `parametrization.py`. Positive
coefficients are exponentiated during unpacking, allowing optimisation over
R^n while preserving admissible polynomial structure.

For each band:

- linear factors are parameterized by log(r),
- quadratic factors are parameterized by
      log(2 r), log(r^2 + omega^2),

where r > 0 is the root real part and omega is the oscillation frequency.

Process covariance matrices are parameterized through the Cholesky factor
Sigma = L L^T with log-variance contributions on the diagonal entries.

The resulting parameter vector is

    theta = [theta_AR,
             theta_MA,
             theta_cholesky,
             mu]

where mu contains per-band mean levels.

Cholesky parameterization strategy
-----------------------------------
Following R's cts package and YUIMA, the diagonal of the Cholesky factor L
is parameterized in log-variance space (log(L_ii^2)), while off-diagonal
entries remain unconstrained. This separation provides:

1. Identifiability for the innovation scale: the likelihood is invariant
   under L_ii -> lambda L_ii when sigma_jl scales by lambda^2 (scale-free
   for MA/AR).

2. The log-Cholesky parameterization guarantees positive-definite innovation
   covariance matrices while allowing unconstrained optimization in R^n, so
   positivity needs no hard bound. It does not stop log Sigma_bb from running
   to -inf near a likelihood degeneracy (pole-zero near-cancellation), and
   production fits therefore also carry a SOFT box on the log-variance
   diagonal: `chol_ridge_lambda` / `chol_ridge_center` /
   `chol_ridge_center_hi` in `neg_loglik`, constructed by
   `priors.sigma_softbox`. The box is a penalty rather than a constraint and
   is flat between its floor and its ceiling, so variances the data pin down
   are left unbiased and only unidentified directions are lifted.

3. Boundary compliance: log(L_ii^2) in R and exp(0.5 * .) -> L_ii > 0 without
   ad-hoc constraints or barriers.

Reference implementations:
  - R cts::mle() uses `log_sigma2` for the variance of the driving noise.
  - YUIMA::setYuima() constrains only the diagonal of the diffusion matrix.

Identifiability issues
----------------------
Degeneracy in the fitted covariance (e.g. near-zero innovation variance) is a
likelihood-geometry issue, not a parameterization issue. It arises from
instability, NaN Kalman likelihoods, or convergence into a covariance-degenerate
basin (typically driven by pole-zero near-cancellation). Positivity is
guaranteed by the log-Cholesky parameterization, so no hard variance floor is
imposed; the soft box described above is what keeps log Sigma_bb finite, and
degeneracy is diagnosed by likelihood evaluation and profile scans rather than
by clamping. A fit whose log-variance settles on the floor is at a constrained
optimum, which matters when reading its curvature: see
`inference.polished_cov`.
"""

import numpy as np

from .parametrization import (build_state_space, unpack_params_jones,
                              _ar_roots_from_factor, _ma_roots_from_factor)
from .kalman import loglik

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["neg_loglik"]

FAILURE_VALUE = 1e10
"""What ``neg_loglik`` and the JAX objectives return where the likelihood
cannot be evaluated (a non-stationary F, a non-finite filter). It is finite on
purpose, so a line search can back away from it, which also means it looks
like an ordinary number to anything that does not check for it."""

FAILURE_THRESHOLD = 1e9
"""Any objective value at or above this is read as the failure value."""

# Errors that mean "this theta has no likelihood" rather than "the code is
# wrong". Only these become the failure value; anything else (a TypeError from
# a bad argument, say) propagates, so a programming error cannot pass for a
# region of parameter space where the likelihood fails.
NUMERICAL_ERRORS = (np.linalg.LinAlgError, FloatingPointError, ValueError,
                    ZeroDivisionError, OverflowError)


def is_failure_value(v):
    """True if ``v`` is not finite or is the objective's failure value.

    Every consumer of an objective value (optimizer results, gradient
    certificates, Hessians, AICc) should test with this rather than with
    ``np.isfinite`` alone: the failure value is finite.
    """
    try:
        v = float(v)
    except (TypeError, ValueError):
        return True
    return (not np.isfinite(v)) or v >= FAILURE_THRESHOLD


def _ar_root_magnitudes(ar_factors):
    """Return the moduli ``|root|`` of all AR roots for one band.

    Uses the true (possibly complex) roots, so an under-damped quadratic factor
    contributes its natural frequency ``omega_n = |root| = sqrt(a2)`` rather than
    only the real part ``a1/2 = zeta*omega_n``.  This is what lets the
    observable-band / Nyquist check actually see the oscillation frequency and
    therefore catch aliasing of weakly-damped modes (small zeta, large omega_n),
    which the previous real-part-only magnitude could not.
    """
    mags = []
    for f in ar_factors:
        for r in _ar_roots_from_factor(f):
            mags.append(abs(r))
    return np.array(mags, dtype=float)


def _ma_root_magnitudes(ma_factors):
    """Return the moduli ``|root|`` of all MA roots for one band (true roots)."""
    mags = []
    for f in ma_factors:
        for r in _ma_roots_from_factor(f):
            mags.append(abs(r))
    return np.array(mags, dtype=float)


def _observational_identifiability(theta_carma, data, p, q,
                                   c_cadence=0.3, c_span=0.2):
    """Require observationally resolvable AR/MA time scales."""
    d = data.d
    ar_factors, ma_factors, _ = unpack_params_jones(theta_carma, d, p, q)

    if data.n <= 1:
        return True
    dt = np.diff(data.t_obs)
    dt_med = float(np.median(dt))
    T_span = float(data.t_obs.max() - data.t_obs.min())
    if dt_med <= 0.0 or T_span <= 0.0:
        return True

    # Observable-band walls (unchanged convention).  No Nyquist cap here:
    # capping omega_n at the Nyquist limit inside penalized.py is the regression that
    # previously broke recovery of legitimately fast true modes.
    # The aliasing fix is instead in _ar_root_magnitudes, which now measures the
    # root *modulus* |root| (= omega_n for an under-damped factor) rather than the
    # real part a1/2, so a weakly-damped aliased mode (|root| >> omega_max) is
    # caught by this existing wall.
    min_root_ma = 1.0 / (c_span * T_span)
    max_root_ma = 1.0 / (c_cadence * dt_med)
    min_root_ar = 1.0 / (c_span * T_span)
    max_root_ar = 1.0 / (c_cadence * dt_med)

    for band in range(d):
        for mag in _ar_root_magnitudes(ar_factors[band]):
            if mag < min_root_ar or mag > max_root_ar:
                return False
        for mag in _ma_root_magnitudes(ma_factors[band]):
            if mag < min_root_ma or mag > max_root_ma:
                return False

    return True


def _observational_identifiability_penalty(theta_carma, data, p, q,
                                            c_cadence=0.3, c_span=0.2,
                                            scale=1e8):
    """Compute a soft penalty for AR/MA time scales outside observable range."""
    d = data.d
    ar_factors, ma_factors, _ = unpack_params_jones(theta_carma, d, p, q)

    if data.n <= 1:
        return 0.0
    dt = np.diff(data.t_obs)
    dt_med = float(np.median(dt))
    T_span = float(data.t_obs.max() - data.t_obs.min())
    if dt_med <= 0.0 or T_span <= 0.0:
        return 0.0

    min_root_ma = 1.0 / (c_span * T_span)
    max_root_ma = 1.0 / (c_cadence * dt_med)
    min_root_ar = 1.0 / (c_span * T_span)
    max_root_ar = 1.0 / (c_cadence * dt_med)

    violation = 0.0
    for band in range(d):
        for mag in _ar_root_magnitudes(ar_factors[band]):
            if mag < min_root_ar:
                violation += (min_root_ar - mag) ** 2
            elif mag > max_root_ar:
                violation += (mag - max_root_ar) ** 2
        for mag in _ma_root_magnitudes(ma_factors[band]):
            if mag < min_root_ma:
                violation += (min_root_ma - mag) ** 2
            elif mag > max_root_ma:
                violation += (mag - max_root_ma) ** 2

    return scale * violation


def _band_prior_neglogp(theta_carma, data, p, q,
                        ar_lambda=0.0, ma_lambda=0.0,
                        c_cadence=0.3, c_span=0.2):
    """Soft, proper log-prior on AR/MA timescales (observable-band prior).

    This is the Bayesian replacement for the hard hinge in
    ``_observational_identifiability_penalty``. Instead of a near-hard wall
    (scale=1e8) in linear root-modulus space, it places a prior that is FLAT
    (zero ``-log p``) for every root modulus inside the observable frequency
    band ``[m_min, m_max]`` and rises as a quadratic in ``log`` frequency
    outside it:

        -log p = 0.5 * lambda * sum_roots [ h(log m_min - log m)^2
                                          + h(log m   - log m_max)^2 ],

    with ``h(x) = max(x, 0)``. Working in log-frequency makes the two walls
    symmetric and scale-free (a factor-of-10 excursion costs the same above
    and below the band). Because the prior is exactly zero in-band, it does
    not bias a resolvable timescale -- it only regularizes poles/zeros that
    try to leave the observable window. ``ar_lambda``/``ma_lambda`` are the
    per-family wall strengths (prior precisions); set to 0 to disable that
    family. The band edges ``m_min = 1/(c_span*T)``, ``m_max = 1/(c_cad*dt)``
    match the legacy hinge convention.
    """
    d = data.d
    ar_factors, ma_factors, _ = unpack_params_jones(theta_carma, d, p, q)

    if data.n <= 1:
        return 0.0
    # Resolvability is a PER-BAND property: each band sees ~1/d of the epochs, so
    # the GLOBAL interleaved median dt is ~d x finer and sets the observable
    # ceiling m_max = 1/(c_cadence*dt) ~d x too high. With the global dt the wall
    # only bites around z~5, leaving the whole per-band-UNobservable band (z in
    # (omega_max, ~5)) unpenalized -- exactly where the (2,1) fit parks the MA zero
    # (inactive + free), collapsing it below (2,0). Use the COARSEST per-band
    # cadence, matching the truth design (carma21_resolvability / run_task
    # dt_perband), so the wall sits at the true observable edge.
    band = np.asarray(data.band)
    t_obs = np.asarray(data.t_obs)
    perband_dt = [np.median(np.diff(np.sort(t_obs[band == b])))
                  for b in np.unique(band) if int(np.sum(band == b)) > 1]
    dt_med = float(max(perband_dt)) if perband_dt else float(np.median(np.diff(t_obs)))
    T_span = float(t_obs.max() - t_obs.min())
    if dt_med <= 0.0 or T_span <= 0.0:
        return 0.0

    log_min = np.log(1.0 / (c_span * T_span))
    log_max = np.log(1.0 / (c_cadence * dt_med))

    def _wall(mags):
        viol = 0.0
        for m in mags:
            if m <= 0.0:
                continue
            lm = np.log(m)
            if lm < log_min:
                viol += (log_min - lm) ** 2
            elif lm > log_max:
                viol += (lm - log_max) ** 2
        return viol

    neglogp = 0.0
    for band in range(d):
        if ar_lambda > 0.0:
            neglogp += 0.5 * ar_lambda * _wall(_ar_root_magnitudes(ar_factors[band]))
        if ma_lambda > 0.0:
            neglogp += 0.5 * ma_lambda * _wall(_ma_root_magnitudes(ma_factors[band]))
    return neglogp


def _damping_anticancel_neglogp(theta_carma, data, p, q,
                                damp_lambda=0.0, cancel_lambda=0.0,
                                c_cadence=0.3, c_span=0.2):
    """Soft log-priors closing two gaps of the observable-band prior:
    a damping / marginal-stability FLOOR on AR poles, and a
    pole-zero ANTI-CANCELLATION separation prior.

    The band prior keys on |root| = omega_n, so it cannot see a pole driven
    toward the imaginary axis (zeta -> 0, Re lambda -> 0) whose omega_n is still
    in-band: a marginally-stable mode whose penalised likelihood has no interior
    optimum (it slides down a ridge toward the stability boundary -- the scipy
    Lyapunov "pole-pair-sum ~ 0" pathology, and exactly the failure seen on real
    object 2073759's (2,1) fit). For every AR pole lambda_k:

        -log p += 0.5 * damp_lambda * h(log delta_min - log|Re lambda_k|)^2,

    penalising damping |Re lambda_k| below ``delta_min`` -- the slowest decay
    rate resolvable in the window, 1/(c_span*T). h(x)=max(x,0), quadratic in log
    so it is scale-free and exactly zero for well-damped poles (no bias).

    Separately, nothing in the band prior stops an MA zero z_j from approaching
    an AR pole lambda_k (the (2,1)->(1,0) redundancy). For every (zero, pole)
    pair:

        -log p += 0.5 * cancel_lambda * h(log d_min - log|z_j - lambda_k|)^2,

    penalising complex-plane separations below ``d_min`` = 1/(c_span*T). Both
    families default to 0.0 (off), so existing callers are unchanged.
    """
    if damp_lambda <= 0.0 and cancel_lambda <= 0.0:
        return 0.0
    d = data.d
    ar_factors, ma_factors, _ = unpack_params_jones(theta_carma, d, p, q)
    if data.n <= 1:
        return 0.0
    dt = np.diff(data.t_obs)
    dt_med = float(np.median(dt))
    T_span = float(data.t_obs.max() - data.t_obs.min())
    if dt_med <= 0.0 or T_span <= 0.0:
        return 0.0

    # Slowest resolvable rate: poles that decay slower than this, or zero-pole
    # pairs closer than this, are observationally indistinguishable.
    log_floor = np.log(1.0 / (c_span * T_span))
    _TINY = 1e-12

    neglogp = 0.0
    for band in range(d):
        ar_roots = []
        for f in ar_factors[band]:
            ar_roots.extend(_ar_roots_from_factor(f))
        if damp_lambda > 0.0:
            for r in ar_roots:
                re = abs(r.real)
                lr = np.log(re if re > _TINY else _TINY)
                if lr < log_floor:
                    neglogp += 0.5 * damp_lambda * (log_floor - lr) ** 2
        if cancel_lambda > 0.0:
            ma_roots = []
            for f in ma_factors[band]:
                ma_roots.extend(_ma_roots_from_factor(f))
            for z in ma_roots:
                for lam in ar_roots:
                    sep = abs(z - lam)
                    ls = np.log(sep if sep > _TINY else _TINY)
                    if ls < log_floor:
                        neglogp += 0.5 * cancel_lambda * (log_floor - ls) ** 2
    return neglogp


def _band_pooling_neglogp(theta_carma, data, p, q,
                          ar_pool_lambda=0.0, ma_pool_lambda=0.0):
    """Partial-pooling (hierarchical) prior tying per-band AR/MA frequencies.

    The bands of one quasar share the same physical variability, so their
    characteristic frequencies should be similar. This prior shrinks each
    band's root frequencies toward a SHARED common value that is itself
    ESTIMATED from the data -- the hierarchical mean is profiled analytically:
    the per-family shared center is the cross-band mean of the current
    log-root-frequencies, and each band pays a quadratic cost for deviating
    from it,

        -log p = 0.5 * lambda * sum_k sum_b ( log m_{b,k} - mubar_k )^2,
        mubar_k = (1/d) sum_b log m_{b,k},

    where ``m_{b,k}`` is the k-th smallest AR (or MA) root modulus (= natural
    frequency ``omega_n``) of band ``b`` and ``d`` the band count. Working in
    log-frequency makes the shrinkage scale-free and couples the bands without
    pinning them to any fixed value -- partial, not complete, pooling, with
    ``lambda`` the pooling strength (prior precision). Profiling out ``mubar``
    adds no optimization parameters. With one band, ``lambda = 0``, or a
    ragged root count the term vanishes, so existing callers are unchanged.

    For AR the prior pools BOTH the natural frequency ``omega_n`` and the
    damping ratio ``zeta = a1/(2 sqrt(a0))`` of each quadratic factor (so bands
    are tied in both oscillation rate and decay), each under ``ar_pool_lambda``
    in log space; linear AR factors have no ``zeta`` and contribute frequency
    only. MA pools the zero frequencies under ``ma_pool_lambda``.
    """
    if ar_pool_lambda <= 0.0 and ma_pool_lambda <= 0.0:
        return 0.0
    d = data.d
    if d < 2:
        return 0.0
    ar_factors, ma_factors, _ = unpack_params_jones(theta_carma, d, p, q)
    _TINY = 1e-12

    def _pool(per_band_vals, lam, do_sort=True):
        logs = []
        for vals in per_band_vals:
            v = np.asarray(vals, dtype=float)
            if do_sort:
                v = np.sort(v)
            v = np.where(v > _TINY, v, _TINY)
            logs.append(np.log(v))
        L = np.vstack(logs)                       # (d, n_terms)
        center = L.mean(axis=0, keepdims=True)    # estimated shared mean per term
        return 0.5 * lam * float(np.sum((L - center) ** 2))

    def _ar_damping_ratios(factors):
        """zeta = a1/(2 sqrt(a0)) for each quadratic AR factor (s^2+a1 s+a0),
        ordered by natural frequency omega_n = sqrt(a0). Linear factors (no
        damping ratio) are skipped. Defined for over- and under-damped alike."""
        zw = []
        for f in factors:
            if len(f) == 2:
                a1, a0 = float(f[0]), float(f[1])
                wn = np.sqrt(a0) if a0 > 0.0 else _TINY
                zw.append((wn, a1 / (2.0 * wn)))
        zw.sort(key=lambda t: t[0])
        return np.array([z for _, z in zw], dtype=float)

    neglogp = 0.0
    if ar_pool_lambda > 0.0:
        ar_mags = [_ar_root_magnitudes(ar_factors[b]) for b in range(d)]
        n0 = len(ar_mags[0])
        if n0 > 0 and all(len(m) == n0 for m in ar_mags):
            neglogp += _pool(ar_mags, ar_pool_lambda)
        # Damping-ratio pooling (omega_n + zeta). zeta vectors are pre-ordered
        # by omega_n, so do NOT re-sort by value here.
        ar_zetas = [_ar_damping_ratios(ar_factors[b]) for b in range(d)]
        nz = len(ar_zetas[0])
        if nz > 0 and all(len(z) == nz for z in ar_zetas):
            neglogp += _pool(ar_zetas, ar_pool_lambda, do_sort=False)
    if ma_pool_lambda > 0.0 and q > 0:
        ma_mags = [_ma_root_magnitudes(ma_factors[b]) for b in range(d)]
        n0 = len(ma_mags[0])
        if n0 > 0 and all(len(m) == n0 for m in ma_mags):
            neglogp += _pool(ma_mags, ma_pool_lambda)
    return neglogp


def neg_loglik(theta, data, p, q, slopes=None,
               chol_ridge_lambda=0.0, chol_ridge_center=0.0,
               ar_band_lambda=None, ma_band_lambda=None,
               chol_ridge_onesided=False, chol_ridge_center_hi=None,
               ar_damping_lambda=None, pole_zero_lambda=None,
               ar_pool_lambda=None, ma_pool_lambda=None,
               corr_ridge_lambda=0.0, diag_load_lambda=0.0):
    """
    Evaluate the negative Gaussian innovations log-likelihood for an
    MCARMA(p, q) model.

    Parameters
    ----------
    theta : ndarray
        Unconstrained optimisation vector containing

            [AR parameters,
             MA parameters,
             vech(log-Cholesky process covariance),
             band means]

        under the Jones-style log parameterization implemented in
        `unpack_params_jones()`.

        Positive polynomial coefficients and Cholesky diagonal entries are
        represented in log-space so that optimisation is unconstrained in
        R^n while preserving stability-compatible coefficient signs after
        exponentiation.

    data : ObservationData
        Irregularly sampled multiband observations.

    p, q : int
        AR and MA orders of the MCARMA model.

    slopes : ndarray (d,) or None, default None
        Per-band slopes of a known/fixed deterministic linear trend in
        observation time, passed through to `kalman.loglik`. When None,
        no trend is modelled (default, unchanged behaviour).

    chol_ridge_lambda : float, default 0.0
        Strength of an optional Gaussian ridge / prior on the Cholesky
        log-variances (the diagonal entries of the vech block, which equal
        ``log Sigma_bb``). When > 0 a term

            ``0.5 * chol_ridge_lambda * sum_b (theta_chol_bb - center)**2``

        is ADDED to the returned negative log-likelihood. Its purpose is to
        keep a process-variance component from diverging to -inf (Sigma_bb ->
        0, a boundary solution at the edge of the positive-definite cone) so
        the optimum stays interior and the Hessian is computable. Default 0.0
        leaves behaviour unchanged.

    chol_ridge_center : float or array_like (d,), default 0.0
        Target log-variance the Gaussian Sigma-prior pulls toward (units of
        ``log Sigma_bb``). A scalar applies the same center to every band; a
        length-``d`` vector supplies a per-band center (e.g. the data-driven
        ``2*log(0.1*sigma_hat_obs_b)``). Only used when
        ``chol_ridge_lambda > 0``. Together with ``chol_ridge_lambda`` this term
        is a log-normal prior on the process variances, ``log Sigma_bb ~
        N(center, 1/chol_ridge_lambda)``.

    chol_ridge_onesided : bool, default False
        When False (default) the Sigma-prior is the symmetric Gaussian above.
        When True it becomes a one-sided soft FLOOR: only log Sigma_bb values
        BELOW ``center`` are penalised, via ``0.5 * chol_ridge_lambda *
        sum_b max(center_b - log Sigma_bb, 0)**2`` (a half-normal prior). This
        leaves well-identified / large variances exactly unbiased and pushes
        only collapsing variances (those the data cannot distinguish from the
        PD-cone boundary) up to the floor, where the prior supplies the
        curvature that makes the Hessian PD.

    chol_ridge_center_hi : array_like (d,) or None, default None
        Optional upper center (units of ``log Sigma_bb``) that turns the
        one-sided floor into a two-sided soft BOX. Only used when
        ``chol_ridge_onesided`` is True. When supplied, log Sigma_bb values
        ABOVE ``chol_ridge_center_hi`` are penalised by the same
        ``0.5 * chol_ridge_lambda * sum_b max(log Sigma_bb - center_hi_b, 0)**2``
        half-normal wall. The prior is flat between ``chol_ridge_center`` and
        ``chol_ridge_center_hi`` (no bias on physically plausible variances) and
        walls off the ``Sigma -> inf`` runaway that the Sigma<->AR-damping
        trade-off opens when the floor alone leaves the upper side unbounded.
        ``None`` (default) keeps the pure one-sided floor.

    ar_band_lambda, ma_band_lambda : float or None, default None
        Strengths (prior precisions) of the soft observable-band log-prior on
        the AR / MA root frequencies (see ``_band_prior_neglogp``). When BOTH
        are None the legacy near-hard hinge
        (``_observational_identifiability_penalty``, scale=1e8) is used,
        preserving previous behaviour for existing callers. When either is set
        (float, may be 0 to disable just that family) the soft log-frequency
        prior is used INSTEAD of the hinge, so the two are never double-counted.

    ar_damping_lambda, pole_zero_lambda : float or None, default None
        Strengths of the two priors that close the gaps of the
        observable-band prior (see ``_damping_anticancel_neglogp``).
        ``ar_damping_lambda`` is a one-sided log-floor on AR-pole damping
        ``|Re lambda_k|`` (penalising poles driven toward the imaginary axis /
        marginal stability, where the penalised likelihood otherwise has no
        interior optimum). ``pole_zero_lambda`` penalises an MA zero approaching
        an AR pole (the (2,1)->(1,0) redundancy). Both default to None/0 = off,
        added on top of whichever band prior is active.

    ar_pool_lambda, ma_pool_lambda : float or None, default None
        Partial pooling across bands: shrinks each band's log AR (or MA) root
        frequencies, and for AR the damping ratios of quadratic factors, toward
        their mean across bands. None or 0 turns it off.

    corr_ridge_lambda : float, default 0.0
        Ridge that shrinks the off-diagonal correlations of Sigma toward 0.

    diag_load_lambda : float, default 0.0
        Inside the likelihood, Sigma is replaced by
        ``Sigma + diag_load_lambda * mean(diag Sigma) * I``.

    Returns
    -------
    float
        Negative log-likelihood. Invalid parameterizations, unstable state
        matrices, or Kalman filter failures return a large penalty value.

    Notes
    -----
    The likelihood is computed from the continuous-time state-space
    realization returned by `build_state_space()` and evaluated with the
    Kalman innovations filter implemented in `kalman.loglik()`.

    Stability is enforced by requiring all eigenvalues of the continuous-time
    drift matrix F to lie strictly in the left half-plane.
    """
    try:
        d           = data.d
        mu_vec      = theta[-d:].reshape(d, 1)
        theta_carma = theta[:-d]
        ar_factors, ma_factors, Sigma = unpack_params_jones(theta_carma, d, p, q)

        F, G, H, Sigma = build_state_space(ar_factors, ma_factors, Sigma, d, p, q)

        # Optional diagonal loading: a MODEL regularizer (not a
        # penalty). Replace the driving covariance with Sigma + lam*mean(diag)*I
        # inside the likelihood, lifting the smallest eigenvalue off the near-
        # singular cross-band boundary. Relative (mean-diagonal) scaling keeps
        # diag_load_lambda dimensionless / cell-scale-free. Default 0 = off =
        # byte-identical. Mirrors jax_loglik._state_space; the numpy-vs-jax parity
        # test pins the two together.
        if diag_load_lambda and diag_load_lambda > 0.0:
            Sigma = Sigma + diag_load_lambda * (np.trace(Sigma) / d) * np.eye(d)

        lambda_max_real = np.max(np.real(np.linalg.eigvals(F)))
        if lambda_max_real >= -1e-4:
            return FAILURE_VALUE

        ll = loglik(data.t_obs, data.y_obs, F, G, H, Sigma,
                    data.C_list, data.R_list, mu_vec,
                    slopes=slopes,
                    lambda_max_real=lambda_max_real)
        if not np.isfinite(ll):
            return FAILURE_VALUE

        # AR/MA observable-band prior. Default (both None) keeps the legacy
        # near-hard hinge; otherwise use the soft log-frequency prior instead.
        if ar_band_lambda is None and ma_band_lambda is None:
            penalty = _observational_identifiability_penalty(
                theta_carma, data, p, q
            )
        else:
            penalty = _band_prior_neglogp(
                theta_carma, data, p, q,
                ar_lambda=(ar_band_lambda or 0.0),
                ma_lambda=(ma_band_lambda or 0.0),
                c_cadence=0.7, c_span=0.2,
            )

        # AR-pole damping floor + MA/AR pole-zero
        # anti-cancellation. Added on top of whichever band prior is active;
        # both default off (None/0) so behaviour is unchanged for old callers.
        if ar_damping_lambda or pole_zero_lambda:
            penalty += _damping_anticancel_neglogp(
                theta_carma, data, p, q,
                damp_lambda=(ar_damping_lambda or 0.0),
                cancel_lambda=(pole_zero_lambda or 0.0),
            )

        # Partial-pooling (hierarchical) prior coupling per-band AR/MA
        # frequencies toward an estimated shared mean. Both default off
        # (None/0) so existing callers are unchanged.
        if ar_pool_lambda or ma_pool_lambda:
            penalty += _band_pooling_neglogp(
                theta_carma, data, p, q,
                ar_pool_lambda=(ar_pool_lambda or 0.0),
                ma_pool_lambda=(ma_pool_lambda or 0.0),
            )

        ridge = 0.0
        if chol_ridge_lambda > 0.0:
            # Cholesky block is theta_carma[n_ar + n_ma:]; its diagonal entries
            # (tril positions with i == j) are packed as theta = 2*log L_bb =
            # log(L_bb^2) -- i.e. they ARE the log-variance already (see
            # unpack_params_jones: L_ii = exp(0.5*theta); reporting packer stores
            # 2*log L_ii). The Sigma-prior centers (chol_ridge_center[_hi]) are in
            # the same log-variance units (data-driven 2*log(floor_mult*sd)), so
            # logvar = diag directly.
            # NOTE (2026-07 bug fix): this was `logvar = 2.0 * diag`, which
            # double-counted the already-doubled param (-> 4*log L_bb) and made the
            # nominal 1e-4*sd floor bind ~100x too high in L_bb, clamping
            # well-identified small trailing-Cholesky diagonals at high rho and
            # collapsing multivariate coverage (0.96 -> 0.30).
            n_ar = d * p
            n_ma = d * q
            chol_block = theta_carma[n_ar + n_ma:]
            rows, cols = np.tril_indices(d)
            diag = chol_block[rows == cols]
            logvar = diag                            # log Sigma_bb (param is 2*log L_bb)
            center = np.asarray(chol_ridge_center, dtype=float)
            if chol_ridge_onesided:
                # One-sided soft FLOOR: penalise only log Sigma_bb BELOW the
                # center (variance collapsing toward the PD-cone boundary).
                # h(center - logvar) = max(center - logvar, 0) is exactly zero
                # for well-identified / large variances, so they are left
                # unbiased; only directions the data cannot pin down get lifted
                # to the floor. A one-sided (half-normal) prior on log Sigma_bb.
                dev = np.maximum(center - logvar, 0.0)
                ridge = 0.5 * chol_ridge_lambda * np.sum(dev ** 2)
                if chol_ridge_center_hi is not None:
                    # Optional soft CEILING -> two-sided soft BOX. Penalise only
                    # log Sigma_bb ABOVE chol_ridge_center_hi. Between the floor
                    # and ceiling the prior is flat (no bias on physically
                    # plausible variances); it walls off only the Sigma -> inf
                    # runaway that the Sigma<->AR-damping trade-off opens up when
                    # the floor alone leaves the upper side unbounded.
                    center_hi = np.asarray(chol_ridge_center_hi, dtype=float)
                    dev_hi = np.maximum(logvar - center_hi, 0.0)
                    ridge += 0.5 * chol_ridge_lambda * np.sum(dev_hi ** 2)
            else:
                # Symmetric Gaussian prior on log Sigma_bb (legacy shape).
                dev = logvar - center
                ridge = 0.5 * chol_ridge_lambda * np.sum(dev ** 2)

        # Cross-band correlation ridge. Shrinks the OFF-
        # diagonal correlations of the innovation covariance toward zero, i.e.
        # pulls the fitted Sigma away from the near-singular cross-band corner
        # that carries the +0.02..+0.03 rho over-estimation. This is the only
        # penalty that touches correlations; sigma_softbox/chol_ridge constrain
        # marginal variances only. Default off (lambda 0) so production and every
        # existing caller are byte-identical; a diagnostic refit arm, not
        # production. Penalty = 0.5 * lambda * sum_{b<c} R_bc^2 on the correlation
        # R = diag(Sigma)^-1/2 Sigma diag(Sigma)^-1/2.
        if corr_ridge_lambda > 0.0:
            sd = np.sqrt(np.clip(np.diag(Sigma), 1e-300, None))
            R = Sigma / np.outer(sd, sd)
            iu = np.triu_indices(d, 1)
            ridge = ridge + 0.5 * corr_ridge_lambda * np.sum(R[iu] ** 2)

        return -ll + penalty + ridge
    except NUMERICAL_ERRORS:
        return FAILURE_VALUE


PRECOND_CLAMP = 1e3
"""Widest departure from the median step scale the preconditioner may apply."""


def curvature_scales(hess_diag, clamp=PRECOND_CLAMP):
    """Per-parameter step scales that unstretch the likelihood surface.

    BFGS starts from an identity inverse Hessian, so it implicitly assumes every
    parameter wants the same step, and it has to learn the real shape from the
    steps it takes. The MCARMA likelihood is a bad match for that assumption:
    the curvature diagonal spans roughly twelve decades on an interior fit, so
    most of the iteration budget goes into learning the scaling rather than
    descending. That is consistent with what the arm shows -- the large majority
    of non-converged fits stop at maxiter, not at a stationary point. Optimizing
    in z with ``theta = scales * z`` makes the curvature in z roughly uniform,
    which is the regime BFGS is actually efficient in. Measured effect on 41
    real fits: condition number of the interior Hessians falls from about
    10^12.8 to 10^6.5.

    ``scales_i = |H_ii|^(-1/2)``, normalized to unit median and clipped to
    ``[1/clamp, clamp]``. The normalization matters: it keeps the gradient norm
    in z comparable to the one in theta, so ``gtol`` keeps its meaning and the
    downstream acceptance test (which runs in theta on the plain likelihood) is
    completely untouched by this change. The clip bounds how much damage a
    preconditioner built at a bad reference point can do, and at the default it
    still spans the six decades of step scale that twelve decades of curvature
    imply, so it is not binding on a healthy fit.

    A flat, zero or non-finite entry falls back to the MEDIAN curvature rather
    than to an enormous step, so a collapsing Sigma block cannot hand one
    coordinate a scale that swamps every other. If nothing is usable at all the
    result is all ones, which is exactly the un-preconditioned search.

    Parameters
    ----------
    hess_diag : array_like of shape (n_theta,)
        Diagonal of the objective's Hessian at the reference point.
    clamp : float
        Scales are clipped to ``[1/clamp, clamp]`` after median normalization.

    Returns
    -------
    ndarray of shape (n_theta,)
        Step scale per parameter.
    """
    h = np.abs(np.asarray(hess_diag, float)).ravel()
    good = np.isfinite(h) & (h > 0.0)
    if not good.any():
        return np.ones(h.size)
    h = np.where(good, h, np.median(h[good]))
    s = 1.0 / np.sqrt(h)
    s = s / np.median(s)
    return np.clip(s, 1.0 / float(clamp), float(clamp))


def curvature_scales_at(data, p, q, theta, slopes=None, clamp=PRECOND_CLAMP,
                        **prior):
    """Build curvature scales from the exact Hessian diagonal at ``theta``.

    Split out of fit() so a caller running SEVERAL searches from one point (the
    stage-2 ladder, which walks up to four rungs from the same warm start) pays
    for the Hessian once rather than once per rung. The Hessian costs n_theta
    forward-over-reverse passes, each about as expensive as one gradient, so on
    a long DDF curve it is not free.

    Raises whatever jax_loglik raises; callers decide whether an unavailable
    preconditioner is fatal (it should not be: the un-preconditioned search is
    what every fit to date already ran).

    Parameters
    ----------
    data : ObservationData
        The light curve being fitted.
    p, q : int
        AR and MA orders.
    theta : ndarray of shape (n_theta,)
        Reference point (usually the warm start).
    slopes : ndarray of shape (d,) or None
        Per-band linear trend held fixed inside the likelihood, or None.
    clamp : float
        Passed to `curvature_scales`.
    **prior
        Penalty keyword arguments of the objective whose Hessian is taken.
    """
    from .jax_loglik import make_scipy_hessian_hvp
    hess_fn = make_scipy_hessian_hvp(data, p, q, slopes=slopes, **prior)
    return curvature_scales(np.diag(hess_fn(np.asarray(theta, float))),
                            clamp=clamp)


def precondition_objective(fun_and_grad, scales):
    """Wrap a value+grad objective so the optimizer searches in scaled coords.

    ``g(z) = f(scales * z)`` and ``grad g(z) = scales * grad f(scales * z)``.

    Parameters
    ----------
    fun_and_grad : callable
        ``fun_and_grad(theta)`` returns ``(value, gradient)``.
    scales : array_like of shape (n_theta,)
        Step scales from `curvature_scales`.
    """
    s = np.asarray(scales, float)

    def g(z):
        val, grad = fun_and_grad(s * np.asarray(z, float))
        return val, s * np.asarray(grad, float)

    return g


def unscale_result(res, scales):
    """Map a scipy result back out of scaled coordinates into theta space.

    The point maps as ``theta = scales * z`` and the gradient as
    ``grad f = grad g / scales``. The inverse Hessian maps as
    ``H_theta^-1 = diag(s) H_z^-1 diag(s)``, and that one is load bearing: the
    BFGS inverse Hessian is what the ``hess_inv_diag`` standard errors are read
    off. Skipping it would leave every fitted value correct and silently rescale
    every SE, so it is handled here rather than left to the caller to remember.

    Parameters
    ----------
    res : scipy.optimize.OptimizeResult
        Result of a search run on `precondition_objective`; changed in place.
    scales : array_like of shape (n_theta,)
        The scales the search used.
    """
    s = np.asarray(scales, float)
    res.x = s * np.asarray(res.x, float)
    jac = getattr(res, "jac", None)
    if isinstance(jac, np.ndarray) and jac.shape == s.shape:
        res.jac = np.asarray(jac, float) / s
    hi = getattr(res, "hess_inv", None)
    if hi is not None and not isinstance(hi, np.ndarray) and hasattr(hi, "todense"):
        try:
            hi = np.asarray(hi.todense())
        except Exception:
            hi = None
    if isinstance(hi, np.ndarray) and hi.shape == (s.size, s.size):
        res.hess_inv = s[:, None] * hi * s[None, :]
    return res
