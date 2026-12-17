"""Starting values for the stage-1 penalized search.

`prepare_initial_params` draws one starting theta inside the region the band
priors allow (pole moduli between the fastest frequency the cadence resolves
and the slowest the span resolves); `prepare_initial_params_safe` redraws until
the state space is valid. The two AR resets move the poles of a warm start into
the under- or over-damped part of that region. `mcarma.penalized.fit` calls all
of these; they moved here from penalized.py in 0.4.0, which still re-exports them.

The warm starts (`build_perband_warm_theta`, `build_higher_order_warm_theta`)
build a starting theta from per-band fits or from a fitted lower order; they
moved here from mcarma.model_utils in 0.4.0.
"""

import logging
import warnings
from typing import Optional

import numpy as np

from .observation import ObservationData
from .parametrization import build_state_space, unpack_params_jones

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["build_higher_order_warm_theta", "build_perband_warm_theta"]

_log = logging.getLogger("mcarma.penalized")


def prepare_initial_params(data, p, q, random_state=None,
                            zeta_range=(0.05, 0.85), rho_min=0.5,
                            c_cadence=0.7, c_span=0.2,
                            ma_above_ar=False,
                            zeta_mode="under", zeta_over_range=(2.0, 6.0)):
    """
    Generate randomized initial parameters for MCARMA(p, q) optimisation.

    Parameters are produced directly in the unconstrained log-space required
    by the likelihood optimiser, so they can be passed directly to the
    solver without further transformation.

    AR initialisation
    -----------------
    The AR polynomial of each band is parameterised as a product of stable
    quadratic and/or linear factors (Section 2.1).  Quadratic factors are
    constructed in the frequency-damping pair ``(omega_n, zeta)``:

        root = -omega_n * (zeta +/- i * sqrt(1 - zeta^2))

    * ``omega_n`` is sampled log-uniformly from the **observable band**
      ``[omega_n_min, omega_n_max]``, where

        omega_n_min = 1 / (c_span * T_span)
        omega_n_max = 1 / (c_cadence * median(dt))

      with ``T_span = max(t_obs)-min(t_obs)`` and ``dt = t_i - t_{i-1}``.
    * ``zeta`` is drawn uniformly from ``zeta_range`` (default [0.05, 0.85])
      subject to the **same damping floor the penalty enforces**: the pole
      decay rate ``|Re lambda| = zeta * omega_n`` must be at least
      ``delta_min = 1/(c_span * T_span)`` (the 2c prior). This is imposed by
      clamping the lower zeta to ``max(zeta_range[0], delta_min/omega_n)``.
      Initialization and regularization therefore use ONE constraint set:
      the band prior 2b on ``omega_n`` and the damping floor 2c
      on ``|Re lambda|``. (The previous init used different rules -- a 3-period
      floor ``|Re lambda| >= 3/T`` and a persistence ceiling
      ``|Re lambda| <= -log(rho_min)/dt`` -- which matched neither the prior's
      floor nor had any prior counterpart; ``rho_min`` is now unused.)
    * Linear AR factors (when `p` is odd) are treated as a real pole
      at ``-omega_n`` with ``omega_n`` sampled log-uniformly from the
      observable band.

    The resulting parameters are stored as logarithms:
      - for each quadratic factor: ``log(2 * zeta * omega_n)``  (log a1),
        ``log(omega_n^2)``                                     (log a2);
      - for a linear factor: ``log(omega_n)``                   (log of the
        decay rate).

    MA initialisation
    -----------------
    MA roots are placed near the AR roots to avoid extreme pole-zero
    separations while staying in the minimum-phase region.  This is done
    through a **relative frequency** parametrisation ``eta``:

        eta = (1 / |MA zero|) / omega_n_ref

    where ``omega_n_ref`` is the mean of the ``omega_n`` values used for
    the quadratic AR factors of the same band.

    * ``eta`` is sampled log-uniformly in
      ``[omega_n_min / omega_n_ref, omega_n_max / omega_n_ref]``,
      guaranteeing that the MA zero frequency stays inside the observable
      band.
    * For a linear MA factor: ``b_ma = 1 / (eta * omega_n_ref)``,
      stored as ``log(b_ma)``.
    * For quadratic MA factors: the real part ``r_ma`` is set via
      ``r_ma = eta * omega_n_ref`` and the imaginary part is chosen
      independently as ``omega_ma = r_ma * exp(Uniform(log 0.5, log 3.0))``.
      The stored parameters are ``log(2 * r_ma)`` and
      ``log(r_ma^2 + omega_ma^2)``.

    Covariance initialisation
    -------------------------
    The latent driving covariance matrix is represented by the elements of
    its Cholesky factor.  Diagonal entries are initialised around
    ``0.1 * empirical_std(y_obs)`` with a small random perturbation,
    transformed to log-space as ``2 * log(value)`` to ensure positivity.
    Off-diagonal entries are set to small random normal values.

    Mean initialisation
    -------------------
    Per-band means are initialised as the empirical average of the
    observations in each band.

    Parameters
    ----------
    data : ObservationData
        Observed multi-band time series with attributes ``t_obs`` (array),
        ``y_obs`` (array), ``band`` (array of band indices), and ``d`` (int).
    p, q : int
        AR and MA orders.
    random_state : int, Generator, or None
        Random seed or NumPy random generator.
    zeta_range : tuple (float, float), optional
        Range for the damping ratio ``zeta``.  Only affects quadratic AR
        factors (default (0.05, 0.85)).
    rho_min : float, optional
        Minimum discrete-time persistence
        ``exp(-zeta * omega_n * dt_med)`` (default 0.5).
    c_cadence : float, optional
        Fraction of the median cadence that defines the fastest resolvable
        frequency (default 0.7; fit() uses 0.7 for both this init draw and the
        matching band prior _band_prior_neglogp so the launch region and the
        penalty edges agree).
    c_span : float, optional
        Fraction of the total time span that defines the slowest resolvable
        frequency (default 0.2).
    ma_above_ar : bool, optional
        Draw the MA zero frequency at or above the band's AR reference
        frequency (``eta >= 1``). When that conflicts with the observable band,
        the zero is kept in band, in the top half of the allowed ``eta`` range
        (default False).
    zeta_mode : {"under", "over", "both"}, optional
        Damping of each quadratic AR factor: "under" draws ``zeta`` from
        ``zeta_range`` (the historical draw); "over" draws ``zeta`` from
        ``zeta_over_range`` with ``omega_n`` log-uniform in
        ``[omega_n_min, min(5 omega_n_min, omega_n_max)]``; "both" picks one of
        the two per factor with probability 1/2 (default "under").
    zeta_over_range : tuple (float, float), optional
        Uniform range of ``zeta`` for an overdamped draw (default (2.0, 6.0)).

    Returns
    -------
    ndarray
        Unconstrained parameter vector suitable for direct optimisation.
        The ordering is: ``[ar_params, ma_params, chol_params, mu_params]``.
    """
    rng = (random_state if isinstance(random_state, np.random.Generator)
           else np.random.default_rng(random_state))

    d      = data.d
    # Observable band MUST match the band prior (_band_prior_neglogp) and the
    # truth design (run_task dt_perband), or the warm start places AR poles / MA
    # zeros outside the band the prior then penalizes. Two prior bugs lived here:
    #   * T was hardcoded to 200 (ignoring the real span), and
    #   * dt_med used the GLOBAL interleaved diff, which is ~d x finer than what
    #     any single band sees -> omega_n_max ceiling ~d x too high.
    # Both inflate the ceiling, so the ma_above_ar MA zero initialised at |root| ~
    # eta*omega_n_ref landed FAR above Nyquist (|root|~2 vs true ceiling ~0.34),
    # at a likelihood below the (2,0) nesting floor -> the (2,1) collapse. Use the
    # real span and the COARSEST per-band median cadence (resolvability is a
    # per-band property).
    t_obs  = np.asarray(data.t_obs, float)
    band   = np.asarray(data.band)
    T_span = float(t_obs.max() - t_obs.min()) if t_obs.size > 1 else 1.0
    perband_dt = [np.median(np.diff(np.sort(t_obs[band == b])))
                  for b in np.unique(band) if int(np.sum(band == b)) > 1]
    if perband_dt:
        dt_med = float(max(perband_dt))
    else:
        dd = np.diff(np.sort(t_obs))
        dt_med = float(np.median(dd)) if dd.size else 0.0
    n_chol = d * (d + 1) // 2

    # ------------------------------------------------------------------
    # Observable-band endpoints — same derivation as find_identifiable_*
    # ------------------------------------------------------------------
    # Slowest resolvable: one full period fits in c_span * T_span
    # Fastest resolvable: Nyquist-like cap from cadence
    _safe_T    = T_span  if T_span  > 0.0 else 1.0
    _safe_dt   = dt_med  if dt_med  > 0.0 else _safe_T / max(data.n - 1, 1)
    omega_n_min = 1.0 / (c_span   * _safe_T)
    omega_n_max = 1.0 / (c_cadence * _safe_dt)
    # Guard: if band is degenerate fall back to old T-relative range
    if omega_n_min >= omega_n_max:
        omega_n_min = 0.5  / _safe_T
        omega_n_max = 20.0 / _safe_T

    has_linear_ar = p % 2
    num_quads_ar  = p // 2
    has_linear_ma = q % 2
    num_quads_ma  = q // 2

    # ------------------------------------------------------------------
    # AR initialisation
    # ar_omega_n_per_band[b] = list of omega_n drawn for band b's quad factors
    # (used below when initialising MA via the eta parameterisation)
    # ------------------------------------------------------------------
    ar_init              = []
    ar_omega_n_per_band  = []   # list[list[float]]

    for b in range(d):
        band_log_params = []
        band_omega_n    = []   # omega_n values for MA eta bounds

        # Linear AR factor: root at -r; sample r in the observable band
        if has_linear_ar:
            r = float(np.exp(
                rng.uniform(np.log(omega_n_min), np.log(omega_n_max))
            ))
            band_log_params.append(np.log(r))
            band_omega_n.append(r)   # treat as omega_n for MA purposes

        # Quadratic AR factors: (omega_n, zeta) drawn under the SAME constraint
        # set the penalty regularizes (one constraint set for
        # regularization AND initialization). Both constraints are shared with
        # neg_loglik's priors, not re-invented here:
        #   (2b) band prior  -> pole modulus omega_n in [omega_n_min, omega_n_max]
        #   (2c) damping floor-> |Re lambda| = zeta*omega_n >= delta_min,
        #                        delta_min = 1/(c_span*T_span) (== omega_n_min).
        # The old init used DIFFERENT rules (a 3-period floor |Re lambda| >= 3/T
        # and a persistence ceiling |Re lambda| <= -log(rho_min)/dt): the floor
        # constant disagreed with the prior's 5/T and the ceiling had no prior
        # counterpart. Unifying makes the warm start live in exactly the region
        # the penalized objective does not push against.
        delta_min = omega_n_min                       # = 1/(c_span * T_span)
        for _ in range(num_quads_ar):
            # meeting 7/23 #2: the random start can seed the OVERDAMPED basin
            # too, not only the underdamped one, so order selection is not
            # biased by an underdamped-only init. zeta_mode "under" (default)
            # reproduces the historical draw; "over" always draws zeta>1 with
            # omega_n biased to the slow end (real overdamped poles are slow,
            # which keeps the fast pole omega_n*(zeta+sqrt(zeta^2-1)) inside the
            # band); "both" flips a coin per quadratic factor. Mirrors the
            # _overdamped_ar_reset seed used on the warm-start path.
            draw_over = (zeta_mode == "over"
                         or (zeta_mode == "both" and rng.random() < 0.5))
            if draw_over:
                omega_n = float(np.exp(rng.uniform(
                    np.log(omega_n_min),
                    np.log(min(5.0 * omega_n_min, omega_n_max)))))
                zeta = float(rng.uniform(*zeta_over_range))
            else:
                omega_n = float(np.exp(
                    rng.uniform(np.log(omega_n_min), np.log(omega_n_max))
                ))
                # Damping floor 2c: require zeta*omega_n >= delta_min, i.e.
                # zeta >= delta_min/omega_n, clamped into the fit-reachable band.
                zeta_lo = min(max(zeta_range[0], delta_min / omega_n), zeta_range[1])
                zeta = float(rng.uniform(zeta_lo, zeta_range[1]))

            r = zeta * omega_n                    # real part of poles = a1/2
            band_log_params.append(np.log(2.0 * r))     # log(a1)
            band_log_params.append(np.log(omega_n ** 2)) # log(a2)
            band_omega_n.append(omega_n)

        ar_init.extend(band_log_params)
        ar_omega_n_per_band.append(band_omega_n)

    ar_init = np.array(ar_init)

    # ------------------------------------------------------------------
    # MA initialisation via eta parameterisation
    # eta = (1/b) / omega_n_ref  so that the MA zero stays in the
    # observable band; sample eta log-uniformly in [omega_n_min/omega_n_ref,
    # omega_n_max/omega_n_ref].
    # For quadratic MA factors we reuse the same idea on the real part.
    # ------------------------------------------------------------------
    ma_init = []
    if q > 0:
        for b in range(d):
            # Reference omega_n: use the mean of the quad AR values for this band
            band_omega_n = ar_omega_n_per_band[b]
            omega_n_ref  = (float(np.mean(band_omega_n))
                            if band_omega_n else 1.0 / _safe_T)

            eta_lo = omega_n_min / omega_n_ref
            eta_hi = omega_n_max / omega_n_ref
            # Ensure a non-degenerate log interval
            if eta_lo <= 0.0 or eta_lo >= eta_hi:
                eta_lo = 1e-3
                eta_hi = max(eta_hi, eta_lo * 10.0)
            # MA-above-AR option: the MA zero modulus is eta * omega_n_ref, so
            # eta >= 1 starts the MA feature at or above the AR natural
            # frequency (PSD argument: the MA boost acts above the pole). This
            # also keeps the warm start out of the eta~1 pole-zero cancellation
            # basin where (2,1) collapses to (2,0).
            #
            # CRUCIAL: the MA zero must still stay INSIDE the observable band
            # (|zero| <= omega_n_max). When omega_n_ref is already near the band
            # ceiling, "above the AR pole" and "in band" conflict; the old code
            # expanded eta_hi = eta_lo*10, placing the zero at |root| ~ 10*omega_n_ref
            # FAR above Nyquist. There the warm-start ll sits below the (2,0)
            # nesting floor and L-BFGS stalls -> the (2,1) fit converges BELOW
            # (2,0) (the observed collapse: ll=-283 < -74, b_hat ~ 1 vs true ~9).
            # Prefer in-band: clamp eta DOWN into the top of the band rather than
            # pushing the zero out of it.
            if ma_above_ar:
                eta_lo = max(eta_lo, 1.0)
                if eta_lo >= eta_hi:
                    # cannot be both above the AR pole AND in band -> keep in band,
                    # placing the zero high in the observable window [0.5,1]*eta_hi
                    eta_lo = max(eta_hi * 0.5, omega_n_min / omega_n_ref)

            # Linear MA factor: 1 + b_ma*z,  zero at -1/b_ma
            if has_linear_ma:
                eta   = float(np.exp(
                    rng.uniform(np.log(eta_lo), np.log(eta_hi))
                ))
                b_ma  = 1.0 / (eta * omega_n_ref)
                ma_init.append(np.log(b_ma))

            # Quadratic MA factors: same eta idea on the real part r_ma,
            # then choose imaginary part independently within the band
            for _ in range(num_quads_ma):
                eta_r  = float(np.exp(
                    rng.uniform(np.log(eta_lo), np.log(eta_hi))
                ))
                r_ma   = eta_r * omega_n_ref
                # imaginary part: sample ratio omega_ma/r_ma in [0.5, 3]
                omega_ma = r_ma * float(np.exp(
                    rng.uniform(np.log(0.5), np.log(3.0))
                ))
                ma_init.append(np.log(2.0 * r_ma))
                ma_init.append(np.log(r_ma ** 2 + omega_ma ** 2))

    ma_init = np.array(ma_init) if ma_init else np.array([])

    # ------------------------------------------------------------------
    # Cholesky and mu — unchanged
    # ------------------------------------------------------------------
    emp_std = np.std(data.y_obs)
    if emp_std < 1e-8:
        emp_std = 1.0
    rows, cols = np.tril_indices(d)
    chol_init  = np.zeros(n_chol)
    for k in range(n_chol):
        i, j = int(rows[k]), int(cols[k])
        if i == j:
            raw_diag     = emp_std * 0.1 * (0.5 + 0.2 * abs(rng.standard_normal()))
            chol_init[k] = 2.0 * np.log(max(raw_diag, 1e-10))
        else:
            chol_init[k] = 0.01 * rng.standard_normal()

    mu_init = np.array([
        np.mean(data.y_obs[data.band == b]) if np.any(data.band == b) else 0.0
        for b in range(d)
    ])

    return np.concatenate([ar_init, ma_init, chol_init, mu_init])

def prepare_initial_params_safe(data, p, q, rng, max_tries=50,
                                ma_above_ar=False, zeta_mode="under"):
    """
    Generate a numerically valid initial parameter vector.

    Random initializations are repeatedly sampled until the resulting
    parameterization successfully produces a valid continuous-time
    state-space realization.

    A proposal is rejected if:

    - polynomial unpacking fails,
    - the state-space system cannot be constructed,
    - covariance parameterization becomes numerically invalid.

    Parameters
    ----------
    data : ObservationData
        Observed multi-band time series (see `prepare_initial_params`).
    p, q : int
        AR and MA orders.
    rng : numpy.random.Generator or int
        Random generator (or seed) passed to `prepare_initial_params` on each
        attempt.
    max_tries : int
        Maximum number of initialization attempts before failure.
    ma_above_ar, zeta_mode
        Passed to `prepare_initial_params`.

    Returns
    -------
    ndarray
        Valid unconstrained optimization vector.

    Raises
    ------
    RuntimeError
        If no valid initialization is found.
    """
    for attempt in range(max_tries):
        theta = prepare_initial_params(data, p, q, random_state=rng,
                                        ma_above_ar=ma_above_ar,
                                        zeta_mode=zeta_mode)
        try:
            ar_f, ma_f, Sigma = unpack_params_jones(theta[:-data.d], data.d, p, q)
            build_state_space(ar_f, ma_f, Sigma, data.d, p, q)
            return theta
        except Exception as e:
            if attempt == 0:
                _log.warning(f"[init] First attempt failed: {e}")
            last_exc = e
    raise RuntimeError(
        f"Failed to generate valid initial theta after {max_tries} retries. "
        f"Last error: {last_exc}"
    )


def _underdamped_ar_reset(warm_theta, data, p, q, rng,
                          c_cadence=0.7, c_span=0.2,
                          zeta_range=(0.10, 0.40)):
    """Return a copy of ``warm_theta`` with the AR quadratic factors reset to an
    underdamped, low-frequency draw (keeping the MA / Cholesky / mu blocks).

    Motivation (the (2,1) collapse, diagnosed June 2026)
    ----------------------------------------------------
    Warm-starting (2,1) from a converged (2,0) fit inherits the (2,0) AR, which
    for (2,1)-generated data sits near the critical-damping fold (zeta ~ 1) with
    the pole at the observable ceiling -- a strong local optimum of the (2,0)
    surface. From there L-BFGS cannot reach the true UNDERDAMPED low-frequency
    pole (zeta ~ 0.15), so the (2,1) fit converges BELOW (2,0) with the MA
    collapsed. The truth basin is stable once entered (fit-from-truth is a clean
    optimum), so it suffices to ALSO probe it: reset the AR to a low-omega,
    low-zeta draw and let the optimizer descend. Only quadratic AR factors are
    reset (the oscillatory poles); any linear factor is left untouched.
    """
    theta = np.asarray(warm_theta, float).copy()
    d = data.d
    t_obs = np.asarray(data.t_obs, float)
    band = np.asarray(data.band)
    T_span = float(t_obs.max() - t_obs.min()) if t_obs.size > 1 else 1.0
    perband_dt = [np.median(np.diff(np.sort(t_obs[band == b])))
                  for b in np.unique(band) if int(np.sum(band == b)) > 1]
    dt_med = (float(max(perband_dt)) if perband_dt
              else (float(np.median(np.diff(np.sort(t_obs)))) if t_obs.size > 1 else 1.0))
    omega_n_min = 1.0 / (c_span * T_span) if T_span > 0 else 1e-3
    omega_n_max = 1.0 / (c_cadence * dt_med) if dt_med > 0 else 1.0
    if not (0.0 < omega_n_min < omega_n_max):
        omega_n_min, omega_n_max = 0.5 / max(T_span, 1.0), 20.0 / max(T_span, 1.0)
    # bias to the LOWER half of the observable band (truth poles are slow)
    log_lo, log_mid = np.log(omega_n_min), np.log(np.sqrt(omega_n_min * omega_n_max))

    num_quads_ar = p // 2
    has_linear_ar = p % 2
    for b in range(d):
        base = b * p
        for k in range(num_quads_ar):
            omega_n = float(np.exp(rng.uniform(log_lo, log_mid)))
            zeta = float(rng.uniform(*zeta_range))
            theta[base + 2 * k]     = np.log(2.0 * zeta * omega_n)   # log a1
            theta[base + 2 * k + 1] = np.log(omega_n ** 2)           # log a2
        # leave any trailing linear AR factor (index base + 2*num_quads_ar) as-is
        _ = has_linear_ar
    return theta


def _overdamped_ar_reset(warm_theta, data, p, q, rng,
                         c_span=0.2, zeta_range=(2.0, 6.0)):
    """Return a copy of ``warm_theta`` with the AR quadratic factors reset to an
    OVERDAMPED, low-frequency draw (the mirror of ``_underdamped_ar_reset``).

    Motivation (meeting 7/17 #9, the overdamped-init arm)
    -----------------------------------------------------
    The real Stripe 82 quasars are OVERDAMPED (zeta ~ 3.9: a slow relaxation pole
    tau ~ 95-125 d plus a fast pole tau ~ 1.8 d), the opposite corner from the sim's
    underdamped resonances. The optimizer's only extra AR-reset seed is the
    UNDERDAMPED one, so the overdamped basin has no dedicated initialization and can
    be under-reached from a warm (2,0) start. This seeds it: reset each AR quadratic
    to a low natural frequency (slow relaxation) with zeta > 1, keeping the two real
    poles inside the observable band, and let the optimizer descend. Off by default;
    enabled per run so it cannot alter the underdamped-sim behaviour.
    """
    theta = np.asarray(warm_theta, float).copy()
    d = data.d
    t_obs = np.asarray(data.t_obs, float)
    T_span = float(t_obs.max() - t_obs.min()) if t_obs.size > 1 else 1.0
    band = np.asarray(data.band)
    perband_dt = [np.median(np.diff(np.sort(t_obs[band == b])))
                  for b in np.unique(band) if int(np.sum(band == b)) > 1]
    dt_med = (float(max(perband_dt)) if perband_dt
              else (float(np.median(np.diff(np.sort(t_obs)))) if t_obs.size > 1 else 1.0))
    omega_n_min = 1.0 / (c_span * T_span) if T_span > 0 else 1e-3
    # keep the FAST overdamped pole omega_n*(zeta+sqrt(zeta^2-1)) below Nyquist:
    # bias omega_n to the slow end of the band (real overdamped poles are slow).
    omega_n_slow = omega_n_min * np.array([1.0, 5.0])       # a narrow slow band
    log_lo, log_hi = np.log(omega_n_slow[0]), np.log(omega_n_slow[1])

    num_quads_ar = p // 2
    for b in range(d):
        base = b * p
        for k in range(num_quads_ar):
            omega_n = float(np.exp(rng.uniform(log_lo, log_hi)))
            zeta = float(rng.uniform(*zeta_range))
            theta[base + 2 * k]     = np.log(2.0 * zeta * omega_n)   # log a1
            theta[base + 2 * k + 1] = np.log(omega_n ** 2)           # log a2
    return theta


# ---------------------------------------------------------------------------
# Warm‑start from per‑band CARMA fits
# ---------------------------------------------------------------------------
def build_perband_warm_theta(
    t: np.ndarray, y: np.ndarray, band: np.ndarray, R: np.ndarray,
    d: int, p: int, q: int,
    n_restarts: int = 4,
    seed: Optional[int] = None,
    slopes: Optional[np.ndarray] = None,
    ma_above_ar: bool = False,
    use_jax_grad: bool = False,
    fd_value: str = "numpy",
) -> Optional[np.ndarray]:
    """
    Warm start for a joint fit, from independent single-band fits.

    Fits CARMA(p, q) to each band alone and stacks the results into a d-band
    theta. Off-diagonal Cholesky entries start at 0.

    Parameters
    ----------
    t : ndarray of shape (n,)
        Observation times.
    y : ndarray of shape (n,)
        Observed values.
    band : ndarray of int, shape (n,)
        Band index of each observation.
    R : ndarray of shape (n,)
        Measurement-noise variance of each observation.
    d : int
        Number of bands.
    p : int
        AR order.
    q : int
        MA order.
    n_restarts : int, default 4
        Restarts of each single-band fit.
    seed : int, optional
        Seed for the single-band fits.
    slopes : ndarray of shape (d,), optional
        Per-band slopes of a known linear trend, modeled inside each
        single-band fit. None means no trend.
    ma_above_ar : bool, default False
        Start each MA zero above the AR pole frequency.
    use_jax_grad : bool, default False
        Fit each band with the JAX analytic gradient. The JAX objective has no
        copy of the legacy hard hinge, so this also swaps the band prior for
        the soft log-frequency prior at the stage-1 strengths
        (``AR_BAND_LAMBDA``, ``MA_BAND_LAMBDA`` in ``mcarma.estimate``). False
        keeps the finite-difference fit under the hinge, which reproduces
        earlier results exactly.
    fd_value : {"numpy", "jax"}, default "numpy"
        Passed to ``fit`` when "jax": the finite-difference fit under the hinge
        evaluates a compiled copy of ``neg_loglik`` (same prior, same search up
        to rounding). Ignored when ``use_jax_grad`` is on.

    Returns
    -------
    ndarray or None
        The joint theta, or None if more than ``d // 2`` bands failed.
    """
    from mcarma.penalized import fit

    jax_kw = {}
    if use_jax_grad:
        from mcarma.estimate import AR_BAND_LAMBDA, MA_BAND_LAMBDA
        jax_kw = dict(use_jax_grad=True, ar_band_lambda=AR_BAND_LAMBDA,
                      ma_band_lambda=MA_BAND_LAMBDA)
    elif fd_value != "numpy":
        jax_kw = dict(fd_value=fd_value)

    rng = np.random.default_rng(seed)
    n_chol = d * (d + 1) // 2
    rows, cols = np.tril_indices(d)
    diag_pos = [k for k, (i, j) in enumerate(zip(rows, cols)) if i == j]

    ar_parts, ma_parts, mu_parts = [], [], []
    chol_warm = np.zeros(n_chol)
    n_failed = 0

    for b in range(d):
        mask = band == b
        if not np.any(mask):
            ar_parts.append(np.zeros(p))
            if q > 0:
                ma_parts.append(np.zeros(q))
            chol_warm[diag_pos[b]] = np.log(1e-6)
            mu_parts.append(0.0)
            n_failed += 1
            continue

        t_b = t[mask]
        y_b = y[mask]
        R_b = R[mask]
        band_b = np.zeros(len(t_b), dtype=int)
        data_b = ObservationData(t_b, y_b, band_b, R_b, d=1)

        slopes_b = (np.array([slopes[b]], dtype=float)
                    if slopes is not None else None)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = fit(data_b, p, q,
                          n_restarts=n_restarts,
                          seed=int(rng.integers(1 << 31)),
                          slopes=slopes_b,
                          ma_above_ar=ma_above_ar,
                          **jax_kw)
            theta_b = res["theta"]
            ar_parts.append(theta_b[:p].copy())
            if q > 0:
                ma_parts.append(theta_b[p:p + q].copy())
            chol_warm[diag_pos[b]] = float(theta_b[p + q])
            mu_parts.append(float(theta_b[p + q + 1]))
        except Exception:
            ar_parts.append(np.zeros(p))
            if q > 0:
                ma_parts.append(np.zeros(q))
            chol_warm[diag_pos[b]] = np.log(1e-6)
            mu_parts.append(0.0)
            n_failed += 1

    if n_failed > d // 2:
        return None

    parts = [np.concatenate(ar_parts)]
    if q > 0:
        parts.append(np.concatenate(ma_parts))
    parts.append(chol_warm)
    parts.append(np.array(mu_parts))
    return np.concatenate(parts)


def build_higher_order_warm_theta(
    theta_lower: np.ndarray,
    data: ObservationData,
    p: int,
    q_lower: int,
    q_higher: int,
    rng: Optional[np.random.Generator] = None,
    ma_above_ar: bool = False,
) -> np.ndarray:
    """
    Warm start for MCARMA(p, q_higher) from a fitted MCARMA(p, q_lower).

    The AR, Cholesky and mean blocks are copied from the lower-order fit. Each
    band keeps its ``q_lower`` MA coefficients and gets ``q_higher - q_lower``
    new ones from a random start, with the new MA roots placed near the AR
    roots. This is how the (2,1) fit starts from a converged (2,0) fit.

    Parameters
    ----------
    theta_lower : ndarray
        Fitted theta of the MCARMA(p, q_lower) model.
    data : ObservationData
        The light curve.
    p : int
        AR order (the same for both models).
    q_lower : int
        MA order of ``theta_lower``.
    q_higher : int
        MA order of the warm start; larger than ``q_lower``.
    rng : numpy.random.Generator, optional
        Random generator for the new MA coefficients.
    ma_above_ar : bool, default False
        Start each new MA zero above the AR pole frequency.

    Returns
    -------
    ndarray
        Theta of length ``count_params(d, p, q_higher)``.
    """
    from mcarma.penalized import prepare_initial_params_safe

    if q_higher <= q_lower:
        raise ValueError(
            f"q_higher ({q_higher}) must exceed q_lower ({q_lower})."
        )

    d = data.d
    n_ar = d * p
    n_chol = d * (d + 1) // 2
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

    ar_lower = theta_lower[:n_ar]
    ma_lower = theta_lower[n_ar:n_ar + d * q_lower]
    chol_lower = theta_lower[n_ar + d * q_lower:n_ar + d * q_lower + n_chol]
    mu_lower = theta_lower[-d:]

    # Fresh higher‑order draw supplies the new MA coefficients (band‑major).
    theta_seed = prepare_initial_params_safe(data, p, q_higher, rng=rng,
                                             ma_above_ar=ma_above_ar)
    ma_seed = theta_seed[n_ar:n_ar + d * q_higher]

    # Merge per band: keep the q_lower fitted MA coeffs, append fresh ones.
    ma_high = np.empty(d * q_higher)
    for b in range(d):
        merged = ma_seed[b * q_higher:(b + 1) * q_higher].copy()
        if q_lower > 0:
            merged[:q_lower] = ma_lower[b * q_lower:(b + 1) * q_lower]
        ma_high[b * q_higher:(b + 1) * q_higher] = merged

    return np.concatenate([ar_lower, ma_high, chol_lower, mu_lower])
