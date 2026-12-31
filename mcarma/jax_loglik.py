"""
mcarma/jax_loglik.py
====================
Analytic (autodiff) value-and-gradient for the MCARMA negative log-likelihood.

Motivation
----------
``fit.fit`` calls ``scipy.optimize.minimize`` with NO ``jac=``, so BFGS
finite-differences the gradient: ~ (n_theta + 1) full Kalman passes PER line
search step. For d=6, p=2, q=1 that is 46 loglik evals/step, and with the tight
``gtol=1e-9`` every fit burns the full ``maxiter`` without converging. This
module reimplements the EXACT same forward objective as ``fit.neg_loglik`` in
JAX so ``jax.value_and_grad`` returns the analytic gradient in ONE pass
(reverse-mode), and exposes a ``(value, grad)`` callable that scipy accepts via
``jac=True``. Combined with a looser ``gtol`` this removes the FD blow-up.

What is mirrored (and what is not)
----------------------------------
The forward map ``theta -> -loglik + penalties`` is reproduced exactly:
  unpack_params_jones -> build_state_space -> stationary_cov (Lyapunov) ->
  Phi=exp(F dt) (closed form per band for p <= 2, expm for p >= 3),
  Q=P0-Phi P0 Phi^T -> scalar Kalman innovations filter.
Supported priors (the production constraint set): the log-Cholesky Sigma prior
(symmetric / one-sided floor / two-sided box), the AR & MA observable-band
log-frequency walls, and the AR damping floor. The partial-pooling and
pole-zero priors are NOT implemented here; callers requesting them must fall
back to the finite-difference path (``supports_prior`` returns False).

Design
------
Everything that does not depend on ``theta`` (observation times, band indices,
R, the unique time-gap structure, the prior band edges) is precomputed ONCE in
numpy by ``build_objective`` and closed over as static constants. Only ``theta``
flows through JAX. The continuous-time eigen-decomposition is deliberately
avoided (``jnp.linalg.eig`` has no general autodiff rule); the large-dt regime
is handled implicitly because ``exp(F dt) -> 0`` for stable F, giving
``Q -> P0`` with no eigenvalue gate needed. Restricted to p in {1,2}, q in
{0,1} (the orders the study uses) the Jones factor -> coefficient map is
written out directly. Other orders (0.4.1) multiply the factors out and run
the filter in the rescaled state of ``statespace.balance_state_space`` when
p >= 3, as the numpy path does.
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm as jax_expm
from .jax_transitions import phi_companion
from .objective import FAILURE_VALUE, NUMERICAL_ERRORS

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["build_objective", "make_scipy_hessian_hvp", "make_scipy_objective"]

jax.config.update("jax_enable_x64", True)

_LOG2PI = float(np.log(2.0 * np.pi))


def supports(p, q, ar_pool_lambda=None, ma_pool_lambda=None,
             pole_zero_lambda=None):
    """Whether the JAX objective can represent this (p, q) + prior config.

    Any order with p >= 1 and 0 <= q < p (since 0.4.1; before that only
    p in {1,2}, q in {0,1}). The pooling and pole-zero priors are not
    implemented (caller must use the finite-difference path for those).

    Parameters
    ----------
    p, q : int
        AR and MA orders.
    ar_pool_lambda, ma_pool_lambda, pole_zero_lambda : float or None
        Weights of the pooling and pole-zero priors; any nonzero value makes the
        configuration unsupported.
    """
    if p < 1 or q < 0 or q >= p:
        return False
    if ar_pool_lambda or ma_pool_lambda or pole_zero_lambda:
        return False
    return True


def _precompute_static(data, p, q, slopes):
    """Numpy precompute of every theta-independent quantity used in the loop.

    Returns a dict of plain numpy arrays / python scalars.
    """
    t_obs = np.asarray(data.t_obs, dtype=float)
    y_obs = np.asarray(data.y_obs, dtype=float)
    n_obs = len(t_obs)
    d = int(data.d)

    # Band observed at each epoch (one scalar obs per epoch): argmax of the
    # (1, d) selector, matching kalman.loglik's band_idx.
    band_idx = np.argmax(np.asarray(data.C_list)[:, 0, :], axis=1).astype(int)
    R_arr = np.array([data.R_list[k][0, 0] for k in range(n_obs)], dtype=float)

    # Fixed deterministic per-band linear trend (folded into the mean offset).
    if slopes is not None:
        slopes = np.asarray(slopes, dtype=float).ravel()
        slope_term = slopes[band_idx] * t_obs
    else:
        slope_term = np.zeros(n_obs, dtype=float)

    # Unique time gaps. Each epoch k>=1 maps to either the identity slot (dt==0,
    # same timestamp across bands) or a unique-dt slot; epoch 0 uses identity.
    dts = np.array([t_obs[k] - t_obs[k - 1] for k in range(1, n_obs)])
    if (dts < 0.0).any():
        raise ValueError("observation times must be sorted")
    nonzero = dts > 0.0
    # Slots come from np.unique's inverse, as in jax_transitions. The old lookup
    # keyed a dict on Python round(dt, 4) while the slots came from np.round, and
    # the two disagree at some ties (KeyError(4.9313) on LSST curves, 2026-12-30).
    unique_dts, inv = np.unique(np.round(dts[nonzero], 4), return_inverse=True)

    sidx = np.zeros(n_obs, dtype=int)  # slot 0 == identity/dt0; 1+j == unique j
    sidx[1:][nonzero] = 1 + inv

    # Cholesky tril index bookkeeping (lower-triangular, row-major like numpy).
    rows, cols = np.tril_indices(d)
    diag_pos = np.where(rows == cols)[0]   # positions of L_ii inside the block

    # ---- prior band edges (theta-independent) ----------------------------
    band = np.asarray(data.band) if getattr(data, "band", None) is not None \
        else band_idx
    perband_dt = [np.median(np.diff(np.sort(t_obs[band == b])))
                  for b in np.unique(band) if int(np.sum(band == b)) > 1]
    dt_med_band = float(max(perband_dt)) if perband_dt \
        else float(np.median(np.diff(t_obs)))
    dt_med_glob = float(np.median(np.diff(t_obs))) if n_obs > 1 else 1.0
    T_span = float(t_obs.max() - t_obs.min())

    c_cadence_band, c_span = 0.7, 0.2          # neg_loglik's band-prior call
    log_min = np.log(1.0 / (c_span * T_span))
    log_max = np.log(1.0 / (c_cadence_band * dt_med_band))
    log_floor = np.log(1.0 / (c_span * T_span))   # damping floor (c_span only)

    return dict(
        n_obs=n_obs, d=d, p=p, q=q,
        y_obs=y_obs, R_arr=R_arr, band_idx=band_idx, slope_term=slope_term,
        unique_dts=unique_dts, sidx=sidx,
        rows=rows, cols=cols, diag_pos=diag_pos,
        log_min=log_min, log_max=log_max, log_floor=log_floor,
        dt_med_band=dt_med_band, dt_med_glob=dt_med_glob, T_span=T_span,
    )


def _quad_root_mag_re(a1, a2):
    """|root| and |Re root| for both roots of monic s^2 + a1 s + a2.

    Complex arithmetic so the real (overdamped, disc>0) and complex
    (underdamped, disc<0) branches are handled uniformly, matching
    parametrization._ar_roots_from_factor exactly.
    """
    disc = (a1 * a1 - 4.0 * a2).astype(jnp.complex128)
    sq = jnp.sqrt(disc)
    r1 = 0.5 * (-a1 + sq)
    r2 = 0.5 * (-a1 - sq)
    mags = jnp.stack([jnp.abs(r1), jnp.abs(r2)])
    res = jnp.stack([jnp.abs(jnp.real(r1)), jnp.abs(jnp.real(r2))])
    return mags, res


def _quad_ma_root_mag_re(b1, b2):
    """|root| and |Re root| for both roots of the MA factor b1 s^2 + b2 s + 1.

    The convention of ``parametrization._ma_roots_from_factor``.
    """
    disc = (b2 * b2 - 4.0 * b1).astype(jnp.complex128)
    sq = jnp.sqrt(disc)
    r1 = (-b2 + sq) / (2.0 * b1)
    r2 = (-b2 - sq) / (2.0 * b1)
    mags = jnp.stack([jnp.abs(r1), jnp.abs(r2)])
    res = jnp.stack([jnp.abs(jnp.real(r1)), jnp.abs(jnp.real(r2))])
    return mags, res


def _factor_blocks(n):
    """Column slices of one band's n log-coefficients: a linear factor first
    when n is odd, then quadratics (``parametrization.unpack_params_jones``)."""
    out = [slice(0, 1)] if n % 2 else []
    start = n % 2
    out += [slice(start + 2 * k, start + 2 * k + 2) for k in range(n // 2)]
    return out


def _polymul_rows(a, b):
    """Row-wise product of polynomials (highest power first): a (d, m), b (d, k)."""
    m, k = a.shape[1], b.shape[1]
    out = jnp.zeros((a.shape[0], m + k - 1))
    for j in range(k):
        out = out.at[:, j:j + m].add(a * b[:, j:j + 1])
    return out


def _wall_log(mags, log_min, log_max):
    """sum_k h(log_min - log m_k)^2 + h(log m_k - log_max)^2 (soft band walls)."""
    lm = jnp.log(jnp.maximum(mags, 1e-300))
    lo = jnp.maximum(log_min - lm, 0.0)
    hi = jnp.maximum(lm - log_max, 0.0)
    return jnp.sum(lo * lo + hi * hi)


def build_objective(data, p, q, slopes=None,
                    chol_ridge_lambda=0.0, chol_ridge_center=0.0,
                    ar_band_lambda=None, ma_band_lambda=None,
                    chol_ridge_onesided=False, chol_ridge_center_hi=None,
                    ar_damping_lambda=None, corr_ridge_lambda=0.0,
                    diag_load_lambda=0.0,
                    with_scores=False, kalman_impl="sequential",
                    numpy_mirror=False):
    """
    Build the jitted JAX penalized negative log-likelihood and its derivatives.

    Parameters
    ----------
    data : ObservationData
        The light curve to fit.
    p : int
        AR order.
    q : int
        MA order.
    slopes : ndarray of shape (d,), optional
        Per-band slopes of a known linear trend. None means no trend.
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
    corr_ridge_lambda : float, default 0.0
        Ridge that shrinks the off-diagonal correlations of Sigma toward 0.
    diag_load_lambda : float, default 0.0
        Inside the likelihood, Sigma is replaced by
        ``Sigma + diag_load_lambda * mean(diag Sigma) * I``.
    with_scores : bool, default False
        Also return the per-observation log-likelihood function, which the GIC
        uses.
    kalman_impl : {"sequential", "assoc"}, default "sequential"
        How the Kalman filter runs. "sequential" is the usual recursion
        (``jax.lax.scan``, n steps in a row). "assoc" computes the same filtered
        moments with the parallel prefix scan of Sarkka and Garcia-Fernandez
        (2021, Lemmas 7-8; ``jax.lax.associative_scan``, about log2(n) rounds of
        batched work), then the one-step predictions and innovations for all
        epochs at once. Both give the same log-likelihood up to rounding; "assoc"
        does several times more arithmetic, so it only pays where the batched
        rounds run in parallel (a GPU, or very long light curves). Experimental.
    numpy_mirror : bool, default False
        Reproduce ``fit.neg_loglik`` value for value, for use as a value-only
        objective under a finite-difference optimizer. This adds what the
        default leaves out: the legacy hinge prior when both band lambdas are
        None (scale 1e8 on squared distances of the root moduli outside
        ``[1/(0.2 T_span), 1/(0.3 dt_med)]``), the 1e10 return when the largest
        real part of an AR root is at least -1e-4, the projection of P0 onto
        eigenvalues >= 1e-9, the long-gap shortcut ``Phi = 0, Q = P0`` where
        ``exp(lambda_max dt) < 1e-10``, the projection of a Q with an eigenvalue
        below -1e-10, and the filter's degeneracy checks (innovation variance
        not positive, covariance not finite or with a diagonal entry below
        -1e-10), each of which makes the value 1e10. It also drops the 1e-10
        ridge on the Lyapunov solve, which only exists to bound the gradient.
        Its derivatives are not meant to be used.

    Returns
    -------
    value_fn : callable
        ``theta -> objective`` (a JAX scalar).
    value_and_grad_fn : callable
        ``theta -> (objective, gradient)``.
    hessian_fn : callable
        ``theta -> Hessian`` of the objective.
    ll_vec_fn : callable
        ``theta -> (n_obs,)`` per-observation log-likelihood without the
        penalty. Only with ``with_scores=True``.

    Notes
    -----
    Each function takes one theta of length ``n_ar + n_ma + n_chol + d``. Use
    ``make_scipy_objective`` for a numpy callable that scipy can minimize.
    """
    if not supports(p, q):
        raise NotImplementedError(f"jax_loglik needs p >= 1 and 0 <= q < p; got ({p},{q})")
    # p <= 2, q <= 1 keep the original code except Phi (closed form, not expm)
    # and P0 (no jitter or floor), changed 2026-12-21 (AUDIT.md); other orders
    # take the general branches (0.4.1).
    general = p >= 3 or q >= 2
    balance = p >= 3
    if numpy_mirror and general:
        raise NotImplementedError("numpy_mirror covers p <= 2, q <= 1 only")

    s = _precompute_static(data, p, q, slopes)
    d, n_obs = s["d"], s["n_obs"]
    dp = d * p
    n_ar, n_ma = d * p, d * q
    n_chol = d * (d + 1) // 2

    # Static jnp constants.
    y_obs = jnp.asarray(s["y_obs"])
    R_arr = jnp.asarray(s["R_arr"])
    band_idx = jnp.asarray(s["band_idx"])
    slope_term = jnp.asarray(s["slope_term"])
    unique_dts = jnp.asarray(s["unique_dts"]) if len(s["unique_dts"]) else None
    sidx = jnp.asarray(s["sidx"])
    rows_np, cols_np, diag_pos_np = s["rows"], s["cols"], s["diag_pos"]
    rows = jnp.asarray(rows_np)
    cols = jnp.asarray(cols_np)
    diag_pos = jnp.asarray(diag_pos_np)
    log_min, log_max, log_floor = s["log_min"], s["log_max"], s["log_floor"]

    eye_dp = jnp.eye(dp)
    eye_d = jnp.eye(d)
    # Kron operator pieces for the Lyapunov solve are theta-dependent (F), so
    # built inside; only the identities are constant.
    eye_n2_kron_left = jnp.eye(dp)

    # Resolve prior config to concrete floats (None -> 0 / off).
    cr_lambda = float(chol_ridge_lambda or 0.0)
    cr_center = jnp.asarray(np.asarray(chol_ridge_center, dtype=float))
    cr_onesided = bool(chol_ridge_onesided)
    cr_center_hi = (jnp.asarray(np.asarray(chol_ridge_center_hi, dtype=float))
                    if chol_ridge_center_hi is not None else None)
    arb = float(ar_band_lambda or 0.0)
    mab = float(ma_band_lambda or 0.0)
    ard = float(ar_damping_lambda or 0.0)
    corr_lambda = float(corr_ridge_lambda or 0.0)
    # Diagonal loading: a MODEL regularizer, not a penalty.
    # Replaces the driving covariance V with V + dl_lambda*mean(diag(V))*I inside
    # the likelihood, lifting the smallest eigenvalue off the near-singular cross-
    # band boundary. Relative (mean-diagonal) scaling makes dl_lambda dimensionless
    # and cell-scale-free. Default 0 = off = byte-identical forward map.
    dl_lambda = float(diag_load_lambda or 0.0)
    # Static strict-upper-triangle indices of the d x d correlation matrix, used
    # by the optional cross-band correlation ridge below.
    _iu = np.triu_indices(d, 1)
    corr_iu_r = jnp.asarray(_iu[0])
    corr_iu_c = jnp.asarray(_iu[1])
    use_band = (ar_band_lambda is not None) or (ma_band_lambda is not None)
    # numpy_mirror: the legacy hinge of fit._observational_identifiability_penalty
    # (both band lambdas None), with its walls on the root MODULI in linear units.
    use_hinge = bool(numpy_mirror) and not use_band
    T_span_s, dt_med_s = s["T_span"], s["dt_med_glob"]
    hinge_on = use_hinge and n_obs > 1 and dt_med_s > 0.0 and T_span_s > 0.0
    if hinge_on:
        h_min = 1.0 / (0.2 * T_span_s)
        h_max = 1.0 / (0.3 * dt_med_s)

    def _unpack(theta):
        ar_log = theta[:n_ar]
        ma_log = theta[n_ar:n_ar + n_ma]
        chol = theta[n_ar + n_ma:n_ar + n_ma + n_chol]
        mu = theta[n_ar + n_ma + n_chol:]
        return ar_log, ma_log, chol, mu

    def _general_cols(ar_log, ma_log):
        # Multiply each band's factors out: monic AR polynomial
        # [1, c_1, ..., c_p] and MA polynomial [m_q, ..., m_1, 1], as
        # expand_jones_to_coeffs and ma_polynomial do.
        A = jnp.exp(jnp.reshape(ar_log, (d, p)))
        poly = jnp.ones((d, 1))
        for sl in _factor_blocks(p):
            poly = _polymul_rows(poly, jnp.concatenate(
                [jnp.ones((d, 1)), A[:, sl]], axis=1))
        ar_cols = [poly[:, p - lag] for lag in range(p)]   # lag 0 = c_p
        ma_cols = []
        if q > 0:
            M = jnp.exp(jnp.reshape(ma_log, (d, q)))
            mpoly = jnp.ones((d, 1))
            for sl in _factor_blocks(q):
                mpoly = _polymul_rows(mpoly, jnp.concatenate(
                    [M[:, sl], jnp.ones((d, 1))], axis=1))
            ma_cols = [mpoly[:, q - 1 - lag] for lag in range(q)]   # m_1..m_q
        return ar_cols, ma_cols

    def _state_space(ar_log, ma_log, chol):
        # AR coefficient columns (d, p): build_state_space uses coeffs[1:][::-1].
        if general:
            ar_cols, ma_cols = _general_cols(ar_log, ma_log)
        elif p == 2:
            a1 = jnp.exp(ar_log[0::2])           # (d,)
            a2 = jnp.exp(ar_log[1::2])           # (d,)
            ar_cols = [a2, a1]                   # lag 0, lag 1
        else:  # p == 1
            a0 = jnp.exp(ar_log)
            ar_cols = [a0]
        # MA coefficient columns (d, q).
        if not general:
            ma_cols = []
            if q == 1:
                ma_cols = [jnp.exp(ma_log)]          # b0

        # F (dp, dp): super-diagonal identity blocks + bottom -diag(ar) blocks.
        F = jnp.zeros((dp, dp))
        for i in range(p - 1):
            F = F.at[i * d:(i + 1) * d, (i + 1) * d:(i + 2) * d].set(eye_d)
        for lag in range(p):
            F = F.at[(p - 1) * d:p * d, lag * d:(lag + 1) * d].set(
                -jnp.diag(ar_cols[lag]))
        G = jnp.zeros((dp, d)).at[(p - 1) * d:p * d, :].set(eye_d)
        H = jnp.zeros((d, dp)).at[:, 0:d].set(eye_d)
        for lag in range(q):
            H = H.at[:, (lag + 1) * d:(lag + 2) * d].set(jnp.diag(ma_cols[lag]))
        if balance:
            # statespace.balance_state_space: Z' = D Z with D = s_b^k for band b,
            # lag k, s_b = |det F_b|^(-1/p) = c_p^(-1/p) for a companion block.
            s_b = ar_cols[0] ** (-1.0 / p)
            Dg = jnp.concatenate([s_b ** k for k in range(p)])
            F = F * Dg[:, None] / Dg[None, :]
            G = G * Dg[:, None]
            H = H / Dg[None, :]

        # V = L L^T from log-Cholesky block (diag stores log(L_ii^2)).
        entry = jnp.where(rows == cols, jnp.exp(0.5 * chol), chol)
        L = jnp.zeros((d, d)).at[rows, cols].set(entry)
        V = L @ L.T
        # Optional diagonal loading (model regularizer; see dl_lambda note above).
        if dl_lambda > 0.0:
            V = V + dl_lambda * (jnp.trace(V) / d) * eye_d
        return F, G, H, V

    def _stationary_cov(F, G, V):
        Qc = G @ V @ G.T                                   # (dp, dp)
        # Solve F P + P F^T = -Qc via column-stack vec + Kronecker operator.
        # A tiny ridge on A conditions the BACKWARD pass: reverse-mode through
        # jnp.linalg.solve re-solves the transposed system with the same A, which
        # is near-singular when F approaches marginal stability (eigval -> 0).
        # 1e-10 is negligible forward (Qc entries are O(1), so P0 shifts ~1e-11,
        # below the 1e-12 P0 jitter) but bounds the gradient there. This is the
        # lesson from the failed torch port, where an un-ridged solve NaN'd the
        # gradient and a 1e-6 ridge over-regularized and biased the landscape.
        A = jnp.kron(eye_n2_kron_left, F) + jnp.kron(F, eye_dp)
        if not numpy_mirror and not balance:
            A = A + 1e-10 * jnp.eye(dp * dp)
        rhs = -jnp.reshape(Qc, (dp * dp,), order="F")
        vecP = jnp.linalg.solve(A, rhs)
        P0 = jnp.reshape(vecP, (dp, dp), order="F")
        if balance:
            # statespace.stationary_init for p >= 3: no absolute jitter. (Its
            # relative eigenvalue floor is left out: it acts only on a P0 that is
            # singular to 1e-12, and eigh has no usable derivative there.)
            return 0.5 * (P0 + P0.T)
        # No jitter and no floor (statespace.stationary_init for p <= 2 since
        # 2026-12-21; the old 1e-12 jitter and 1e-9 floor biased fits with a
        # near-singular Sigma, AUDIT.md Q1).
        P0 = 0.5 * (P0 + P0.T)
        if numpy_mirror:
            # stationary_init clips to PSD at 0 only if an eigenvalue is < 0.
            neg = jnp.linalg.eigvalsh(P0).min() < 0.0
            P0 = jnp.where(neg, _project_pd(P0, 0.0), P0)
        return P0

    def _project_pd(M, min_eig=1e-9):
        # parametrization.project_pd for one symmetric matrix.
        M = 0.5 * (M + M.T)
        w, U = jnp.linalg.eigh(M)
        return (U * jnp.maximum(w, min_eig)) @ U.T

    def _phi_u(F):
        # exp(F dt) at the unique gaps. p <= 2: the per-band closed form
        # (jax_transitions.phi_companion), read off F's companion blocks;
        # expm overflowed at fast AR roots over seasonal gaps (AUDIT.md).
        if p == 1:
            return phi_companion(1, (-jnp.diagonal(F),), unique_dts)
        if p == 2 and not balance:
            a1 = -jnp.diagonal(F[d:, d:])
            a2 = -jnp.diagonal(F[d:, :d])
            return phi_companion(2, (a1, a2), unique_dts)
        return jax.vmap(lambda dt: jax_expm(F * dt))(unique_dts)

    def _transitions_mirror(F, P0, lam_max):
        # jax_transitions.precompute_transitions_jax, branch for branch.
        if unique_dts is None:
            return eye_dp[None][sidx], jnp.zeros((1, dp, dp))[sidx]
        Phi_u = _phi_u(F)
        PhiP = jnp.einsum("uij,jk->uik", Phi_u, P0)
        Q_u = P0[None] - jnp.einsum("uik,ulk->uil", PhiP, Phi_u)
        Q_u = 0.5 * (Q_u + jnp.transpose(Q_u, (0, 2, 1)))
        fallback = (jnp.exp(lam_max * unique_dts) < 1e-10) & (lam_max < 0)
        finite = (jnp.isfinite(Phi_u).all(axis=(1, 2))
                  & jnp.isfinite(Q_u).all(axis=(1, 2)))
        fallback = fallback | ~finite
        Q_safe = jnp.where(finite[:, None, None], Q_u, 0.0)
        w = jnp.linalg.eigvalsh(Q_safe)
        need = w.min(axis=1) < -1e-10
        Q_proj = jax.vmap(lambda M: _project_pd(M, 0.0))(Q_safe)
        Q_u = jnp.where(need[:, None, None], Q_proj, Q_u)
        Phi_u = jnp.where(fallback[:, None, None], 0.0, Phi_u)
        Q_u = jnp.where(fallback[:, None, None], P0[None], Q_u)
        Phi_all = jnp.concatenate([eye_dp[None], Phi_u], axis=0)
        Q_all = jnp.concatenate([jnp.zeros((1, dp, dp)), Q_u], axis=0)
        return Phi_all[sidx], Q_all[sidx]

    def _kalman_mirror(Phi_seq, Q_seq, H, mu, P0):
        # _kalman plus kalman.loglik's degeneracy checks, as a per-step flag.
        c_seq = H[band_idx]
        mu_seq = mu[band_idx] + slope_term

        def step(carry, inp):
            x, P = carry
            Phi, Q, c, m, R, y, first = inp
            # kalman.loglik skips the prediction at k = 0.
            x_pred = jnp.where(first, x, Phi @ x)
            P_pred = Phi @ P @ Phi.T + Q
            P_pred = jnp.where(first, P, 0.5 * (P_pred + P_pred.T))
            v = y - (m + c @ x_pred)
            Pc = P_pred @ c
            S = c @ Pc + R
            ll_k = -0.5 * (jnp.log(S) + v * v / S + _LOG2PI)
            K = Pc / S
            x_new = x_pred + K * v
            IKC = eye_dp - jnp.outer(K, c)
            P_new = IKC @ P_pred @ IKC.T + R * jnp.outer(K, K)
            bad = (~jnp.isfinite(S)) | (S <= 0.0) | (~jnp.isfinite(P_new).all())
            P_new = 0.5 * (P_new + P_new.T)
            bad = bad | (jnp.diagonal(P_new).min() < -1e-10)
            return (x_new, P_new), (ll_k, bad)

        first = jnp.arange(n_obs) == 0
        xs = (Phi_seq, Q_seq, c_seq, mu_seq, R_arr, y_obs, first)
        _, (ll_seq, bad_seq) = jax.lax.scan(step, (jnp.zeros(dp), P0), xs)
        return ll_seq, bad_seq.any()

    def _max_root_re(ar_log):
        # Largest real part of the AR roots = of the eigenvalues of F.
        if p == 2:
            a1 = jnp.exp(ar_log[0::2]); a2 = jnp.exp(ar_log[1::2])
            disc = (a1 * a1 - 4.0 * a2).astype(jnp.complex128)
            return jnp.max(jnp.real(0.5 * (-a1 + jnp.sqrt(disc))))
        return jnp.max(-jnp.exp(ar_log))

    def _transitions(F, P0):
        if unique_dts is None:
            Phi_all = eye_dp[None]
            Q_all = jnp.zeros((1, dp, dp))
        else:
            Phi_u = _phi_u(F)                                         # (U,n,n)
            PhiP = jnp.einsum("uij,jk->uik", Phi_u, P0)
            Q_u = P0[None] - jnp.einsum("uik,ulk->uil", PhiP, Phi_u)
            Q_u = 0.5 * (Q_u + jnp.transpose(Q_u, (0, 2, 1)))
            Phi_all = jnp.concatenate([eye_dp[None], Phi_u], axis=0)
            Q_all = jnp.concatenate([jnp.zeros((1, dp, dp)), Q_u], axis=0)
        return Phi_all[sidx], Q_all[sidx]    # (n_obs, n, n) each

    def _kalman(Phi_seq, Q_seq, H, mu, P0):
        c_seq = H[band_idx]                              # (n_obs, dp)
        mu_seq = mu[band_idx] + slope_term               # (n_obs,)

        def step(carry, inp):
            x, P = carry
            Phi, Q, c, m, R, y = inp
            x_pred = Phi @ x
            P_pred = Phi @ P @ Phi.T + Q
            P_pred = 0.5 * (P_pred + P_pred.T)
            y_pred = m + c @ x_pred
            v = y - y_pred
            Pc = P_pred @ c
            S = c @ Pc + R
            ll_k = -0.5 * (jnp.log(S) + v * v / S + _LOG2PI)
            K = Pc / S
            x_new = x_pred + K * v
            IKC = eye_dp - jnp.outer(K, c)
            P_new = IKC @ P_pred @ IKC.T + R * jnp.outer(K, K)
            P_new = 0.5 * (P_new + P_new.T)
            return (x_new, P_new), ll_k

        x0 = jnp.zeros(dp)
        xs = (Phi_seq, Q_seq, c_seq, mu_seq, R_arr, y_obs)
        (_, _), ll_seq = jax.lax.scan(step, (x0, P0), xs)
        # Return the PER-OBSERVATION log-likelihood contributions (one scalar
        # per band-epoch innovation). value_fn sums them; the GIC score matrix
        # (mcarma/gic.py) needs the vector before the sum.
        return ll_seq

    def _kalman_assoc(Phi_seq, Q_seq, H, mu, P0):
        # Parallel-in-time filter. Elements a_k = (A, b, C, eta, J) and the
        # combination rule are Sarkka & Garcia-Fernandez (2021), Lemma 7 eqs.
        # (10)-(12) and Lemma 8 (arXiv:1905.13002v2, Sec. IV-A), for
        # x_k = F x_{k-1} + q, y_k = H x_k + d_k + r with scalar y_k. Here F_{k-1}
        # is Phi_seq[k], Q_{k-1} is Q_seq[k], d_k = mu_seq[k], m_0 = 0 and
        # P_0 = P0, the same indexing as _kalman. Reading (b, C) of the prefix
        # result as the filtered mean and covariance follows from A_1 = 0 (our
        # reading of Theorem 3). The log-likelihood is then the usual innovation
        # form, evaluated for every epoch at once from the filtered moments at
        # k-1: this last step is ours, and it is exactly what _kalman computes.
        c_seq = H[band_idx]                              # (n, dp)
        d_seq = mu[band_idx] + slope_term                # (n,)
        e = y_obs - d_seq                                # (n,)
        # k >= 2 elements (eq. 10, 12), batched over all epochs.
        S = jnp.einsum("ki,kij,kj->k", c_seq, Q_seq, c_seq) + R_arr
        Qc = jnp.einsum("kij,kj->ki", Q_seq, c_seq)
        K = Qc / S[:, None]
        IKC = eye_dp[None] - K[:, :, None] * c_seq[:, None, :]
        A = jnp.einsum("kij,kjl->kil", IKC, Phi_seq)
        b = K * e[:, None]
        C = jnp.einsum("kij,kjl->kil", IKC, Q_seq)
        Fc = jnp.einsum("kji,kj->ki", Phi_seq, c_seq)   # F^T c
        eta = Fc * (e / S)[:, None]
        J = Fc[:, :, None] * Fc[:, None, :] / S[:, None, None]
        # k = 1 element (eq. 11): m_0 = 0, so m_1^- = 0.
        P1 = Phi_seq[0] @ P0 @ Phi_seq[0].T + Q_seq[0]
        c1 = c_seq[0]
        S1 = c1 @ P1 @ c1 + R_arr[0]
        K1 = P1 @ c1 / S1
        A = A.at[0].set(jnp.zeros((dp, dp)))
        b = b.at[0].set(K1 * e[0])
        C = C.at[0].set(P1 - S1 * jnp.outer(K1, K1))
        eta = eta.at[0].set(jnp.zeros(dp))
        J = J.at[0].set(jnp.zeros((dp, dp)))

        def combine(ei, ej):
            Ai, bi, Ci, etai, Ji = ei
            Aj, bj, Cj, etaj, Jj = ej
            M = eye_dp + jnp.einsum("...ij,...jk->...ik", Ci, Jj)
            Minv = jnp.linalg.inv(M)                     # (I + C_i J_j)^{-1}
            AjM = jnp.einsum("...ij,...jk->...ik", Aj, Minv)
            # (I + J_j C_i)^{-1} = Minv^T because C_i, J_j are symmetric.
            AiTMt = jnp.einsum("...ji,...kj->...ik", Ai, Minv)
            Aij = jnp.einsum("...ij,...jk->...ik", AjM, Ai)
            bij = jnp.einsum("...ij,...j->...i", AjM,
                             bi + jnp.einsum("...ij,...j->...i", Ci, etaj)) + bj
            Cij = jnp.einsum("...ij,...jk,...lk->...il", AjM, Ci, Aj) + Cj
            etaij = jnp.einsum("...ij,...j->...i", AiTMt,
                               etaj - jnp.einsum("...ij,...j->...i", Jj, bi)) + etai
            Jij = jnp.einsum("...ij,...jk,...kl->...il", AiTMt, Jj, Ai) + Ji
            Cij = 0.5 * (Cij + jnp.swapaxes(Cij, -1, -2))
            Jij = 0.5 * (Jij + jnp.swapaxes(Jij, -1, -2))
            return Aij, bij, Cij, etaij, Jij

        _, m_f, P_f, _, _ = jax.lax.associative_scan(combine, (A, b, C, eta, J))
        # One-step predictions from the filtered moments at k-1 (k=1 from m_0, P0).
        m_prev = jnp.concatenate([jnp.zeros((1, dp)), m_f[:-1]], axis=0)
        P_prev = jnp.concatenate([P0[None], P_f[:-1]], axis=0)
        x_pred = jnp.einsum("kij,kj->ki", Phi_seq, m_prev)
        P_pred = jnp.einsum("kij,kjl,kml->kim", Phi_seq, P_prev, Phi_seq) + Q_seq
        Sp = jnp.einsum("ki,kij,kj->k", c_seq, P_pred, c_seq) + R_arr
        v = e - jnp.einsum("ki,ki->k", c_seq, x_pred)
        return -0.5 * (jnp.log(Sp) + v * v / Sp + _LOG2PI)

    if kalman_impl == "assoc":
        _kalman_used = _kalman_assoc
    elif kalman_impl == "sequential":
        _kalman_used = _kalman
    else:
        raise ValueError(f"kalman_impl must be 'sequential' or 'assoc', got {kalman_impl!r}")

    def _general_roots(ar_log, ma_log):
        # Per band: (AR |root|, AR |Re root|, MA |root|) over all factors.
        A = jnp.reshape(jnp.exp(ar_log), (d, p))
        M = jnp.reshape(jnp.exp(ma_log), (d, q)) if q > 0 else None
        out = []
        for b in range(d):
            am, ar_ = [], []
            for sl in _factor_blocks(p):
                f = A[b, sl]
                if f.shape[0] == 1:
                    am.append(f); ar_.append(f)
                else:
                    m_, r_ = _quad_root_mag_re(f[0], f[1])
                    am.append(m_); ar_.append(r_)
            mm = []
            for sl in _factor_blocks(q):
                f = M[b, sl]
                mm.append(1.0 / f if f.shape[0] == 1
                          else _quad_ma_root_mag_re(f[0], f[1])[0])
            out.append((jnp.concatenate(am), jnp.concatenate(ar_),
                        jnp.concatenate(mm) if mm else None))
        return out

    def _priors(ar_log, ma_log, chol):
        pen = 0.0
        groots = _general_roots(ar_log, ma_log) if general else None
        # ---- legacy hinge (numpy_mirror with no band lambdas) ----
        if hinge_on:
            viol = 0.0
            for b in range(d):
                if p == 2:
                    mags, _ = _quad_root_mag_re(jnp.exp(ar_log[2 * b]),
                                                jnp.exp(ar_log[2 * b + 1]))
                else:
                    mags = jnp.reshape(jnp.exp(ar_log[b]), (1,))
                if q == 1:
                    mags = jnp.concatenate(
                        [mags, jnp.reshape(1.0 / jnp.exp(ma_log[b]), (1,))])
                lo = jnp.maximum(h_min - mags, 0.0)
                hi = jnp.maximum(mags - h_max, 0.0)
                viol = viol + jnp.sum(lo * lo + hi * hi)
            pen = pen + 1e8 * viol
        # ---- AR/MA observable-band walls + AR damping floor ----
        if use_band or ard > 0.0:
            ar_mags_all = []
            ar_re_all = []
            ma_mags_all = []
            for b in range(d):
                if general:
                    am, ar_, mm = groots[b]
                    ar_mags_all.append(am); ar_re_all.append(ar_)
                    if mm is not None:
                        ma_mags_all.append(mm)
                elif p == 2:
                    a1 = jnp.exp(ar_log[2 * b]); a2 = jnp.exp(ar_log[2 * b + 1])
                    mags, res = _quad_root_mag_re(a1, a2)
                    ar_mags_all.append(mags); ar_re_all.append(res)
                else:
                    a0 = jnp.exp(ar_log[b])
                    ar_mags_all.append(jnp.reshape(a0, (1,)))
                    ar_re_all.append(jnp.reshape(a0, (1,)))
                if q == 1 and not general:
                    b0 = jnp.exp(ma_log[b])
                    ma_mags_all.append(jnp.reshape(1.0 / b0, (1,)))
            if use_band:
                if arb > 0.0:
                    for mags in ar_mags_all:
                        pen = pen + 0.5 * arb * _wall_log(mags, log_min, log_max)
                if mab > 0.0:
                    for mags in ma_mags_all:
                        pen = pen + 0.5 * mab * _wall_log(mags, log_min, log_max)
            if ard > 0.0:
                for res in ar_re_all:
                    lr = jnp.log(jnp.maximum(res, 1e-12))
                    dev = jnp.maximum(log_floor - lr, 0.0)
                    pen = pen + 0.5 * ard * jnp.sum(dev * dev)
        # ---- log-Cholesky Sigma prior ----
        if cr_lambda > 0.0:
            diag = chol[diag_pos]
            logvar = diag   # 2026-07 fix: param is 2*log L_bb (already log-variance); was 2.0*diag (see the note in penalized.py neg_loglik)
            if cr_onesided:
                dev = jnp.maximum(cr_center - logvar, 0.0)
                pen = pen + 0.5 * cr_lambda * jnp.sum(dev * dev)
                if cr_center_hi is not None:
                    dev_hi = jnp.maximum(logvar - cr_center_hi, 0.0)
                    pen = pen + 0.5 * cr_lambda * jnp.sum(dev_hi * dev_hi)
            else:
                dev = logvar - cr_center
                pen = pen + 0.5 * cr_lambda * jnp.sum(dev * dev)
        # ---- cross-band correlation ridge ----
        # Shrinks the OFF-diagonal correlations of Sigma toward zero, pulling the
        # fit away from the near-singular cross-band corner that carries the
        # +rho over-estimation. Mirror of penalized.py neg_loglik; the only correlation-
        # touching penalty. Default off (lambda 0) so the forward map is
        # byte-identical to production. Penalty = 0.5*lambda*sum_{b<c} R_bc^2.
        if corr_lambda > 0.0:
            entry = jnp.where(rows == cols, jnp.exp(0.5 * chol), chol)
            L = jnp.zeros((d, d)).at[rows, cols].set(entry)
            V = L @ L.T
            sd = jnp.sqrt(jnp.clip(jnp.diag(V), 1e-300, None))
            R = V / jnp.outer(sd, sd)
            off = R[corr_iu_r, corr_iu_c]
            pen = pen + 0.5 * corr_lambda * jnp.sum(off * off)
        return pen

    def _ll_vec(theta):
        """Per-observation log-likelihood contributions (n_obs,), no penalty.

        This is the model score seam for the GIC bias correction: its Jacobian
        in theta is the per-observation score matrix whose outer product is the
        Konishi-Kitagawa 'meat' matrix K.
        """
        ar_log, ma_log, chol, mu = _unpack(theta)
        F, G, H, V = _state_space(ar_log, ma_log, chol)
        P0 = _stationary_cov(F, G, V)
        Phi_seq, Q_seq = _transitions(F, P0)
        return _kalman_used(Phi_seq, Q_seq, H, mu, P0)

    def value_fn(theta):
        ar_log, ma_log, chol, mu = _unpack(theta)
        F, G, H, V = _state_space(ar_log, ma_log, chol)
        P0 = _stationary_cov(F, G, V)
        Phi_seq, Q_seq = _transitions(F, P0)
        ll = jnp.sum(_kalman_used(Phi_seq, Q_seq, H, mu, P0))
        pen = _priors(ar_log, ma_log, chol)
        return -ll + pen

    def value_mirror(theta):
        ar_log, ma_log, chol, mu = _unpack(theta)
        F, G, H, V = _state_space(ar_log, ma_log, chol)
        lam_max = _max_root_re(ar_log)
        P0 = _stationary_cov(F, G, V)
        Phi_seq, Q_seq = _transitions_mirror(F, P0, lam_max)
        ll_seq, bad = _kalman_mirror(Phi_seq, Q_seq, H, mu, P0)
        ll = jnp.sum(ll_seq)
        val = -ll + _priors(ar_log, ma_log, chol)
        reject = (lam_max >= -1e-4) | bad | ~jnp.isfinite(ll) | ~jnp.isfinite(val)
        return jnp.where(reject, 1e10, val)

    if numpy_mirror:
        if kalman_impl != "sequential" or with_scores:
            raise ValueError("numpy_mirror supports kalman_impl='sequential' "
                             "without scores only")
        value_fn = value_mirror

    value_fn_j = jax.jit(value_fn)
    vg_j = jax.jit(jax.value_and_grad(value_fn))
    # Analytic Hessian via forward-over-reverse (jacfwd of jacrev): the exact
    # curvature of the SAME penalized objective, in one autodiff pass. Replaces
    # the study's FD/Richardson Hessian (approx_hessian) -- no step-size or
    # truncation error (a documented source of the optimistic SEs -> coverage),
    # and far cheaper than ~n_theta^2 likelihood evals. The hinge-squared priors
    # have a well-defined Hessian away from their kinks (zero curvature below the
    # wall, 2*lambda above), so this is exact at an interior optimum. At an
    # optimum resting ON a wall the objective is still twice differentiable, but
    # the full Hessian is no longer the matrix to test for definiteness -- see
    # inference.polished_cov.
    hess_j = jax.jit(jax.jacfwd(jax.jacrev(value_fn)))
    if with_scores:
        ll_vec_j = jax.jit(_ll_vec)
        return value_fn_j, vg_j, hess_j, ll_vec_j
    return value_fn_j, vg_j, hess_j


def make_scipy_objective(data, p, q, slopes=None, sanitize_value=FAILURE_VALUE,
                         **prior):
    """
    Numpy ``f(theta) -> (value, gradient)`` for ``scipy.optimize.minimize``.

    Use with ``jac=True``. Where the value or gradient is not finite (theta in an
    unstable or degenerate region) it returns ``(sanitize_value, zeros)``, so a
    line search backs away from the step. Extra positional arguments are
    ignored, so scipy can pass its ``args`` tuple.

    The zeros are not a gradient. An optimizer started at such a point stops
    there at once and reports success, and a gradient-norm test reads it as
    stationary. Every consumer must test the value with
    ``objective.is_failure_value`` before it uses either number; ``fit`` and the
    stage-2 certificate do (tests/test_failure_contracts.py).

    Parameters
    ----------
    data : ObservationData
        The light curve to fit.
    p : int
        AR order.
    q : int
        MA order.
    slopes : ndarray of shape (d,), optional
        Per-band slopes of a known linear trend. None means no trend.
    sanitize_value : float, default 1e10
        Objective value returned where the objective is not finite.
    **prior
        Penalty keyword arguments of ``build_objective``.

    Returns
    -------
    callable
        ``f(theta, *ignored) -> (float, ndarray)``.
    """
    _, vg, _ = build_objective(data, p, q, slopes=slopes, **prior)
    n_theta = p * data.d + q * data.d + data.d * (data.d + 1) // 2 + data.d

    def f(theta, *ignored):
        val, grad = vg(jnp.asarray(theta, dtype=jnp.float64))
        val = float(val)
        grad = np.asarray(grad, dtype=float)
        if not np.isfinite(val) or not np.isfinite(grad).all():
            return float(sanitize_value), np.zeros(n_theta)
        return val, grad

    return f


def make_scipy_value(data, p, q, slopes=None, **prior):
    """
    Numpy ``f(theta) -> float`` equal to ``fit.neg_loglik``, compiled once.

    For a finite-difference optimizer: scipy differences this value exactly as
    it differences ``neg_loglik``, but each call is one compiled JAX pass
    instead of numpy set-up plus a Python loop over the observations. Built
    with ``build_objective(numpy_mirror=True)``; see there for what is
    mirrored. Extra positional arguments are ignored.

    Parameters
    ----------
    data : ObservationData
        The light curve to fit.
    p : int
        AR order.
    q : int
        MA order.
    slopes : ndarray of shape (d,), optional
        Per-band slopes of a known linear trend. None means no trend.
    **prior
        Penalty keyword arguments of ``build_objective``. Both band lambdas
        None (the default) selects the legacy hinge, as in ``neg_loglik``.

    Returns
    -------
    callable
        ``f(theta, *ignored) -> float``.
    """
    value, _, _ = build_objective(data, p, q, slopes=slopes, numpy_mirror=True,
                                  **prior)

    def f(theta, *ignored):
        try:
            v = float(value(jnp.asarray(theta, dtype=jnp.float64)))
        except NUMERICAL_ERRORS:
            return FAILURE_VALUE
        return v if np.isfinite(v) else FAILURE_VALUE

    return f


def make_scipy_hessian(data, p, q, slopes=None, **prior):
    """Return a numpy ``f(theta, *ignored) -> (n_theta, n_theta)`` analytic Hessian.

    Drop-in replacement for the study's ``approx_hessian`` (central-FD) at the
    optimum: exact second derivatives of the penalized objective via autodiff,
    symmetrised. Invert (or pinv) for the parameter covariance, then apply the
    same change-of-variables the FD path uses.

    Parameters
    ----------
    data : ObservationData
        The light curve.
    p, q : int
        AR and MA orders.
    slopes : ndarray of shape (d,) or None
        Per-band linear trend held fixed inside the likelihood, or None.
    **prior
        Penalty keyword arguments of the objective (see `build_objective`).
    """
    _, _, hess = build_objective(data, p, q, slopes=slopes, **prior)

    def f(theta, *ignored):
        H = np.asarray(hess(jnp.asarray(theta, dtype=jnp.float64)), dtype=float)
        return 0.5 * (H + H.T)

    return f


def make_scipy_hessian_hvp(data, p, q, slopes=None, **prior):
    """
    Exact Hessian of the penalized objective, one column at a time.

    Builds the Hessian column by column with ``jax.jvp`` of the gradient
    (Hessian-vector products). The vectorized ``jacfwd(jacrev)`` version runs
    out of memory on long light curves; this one uses about as much memory as
    one gradient and takes seconds, against about 660 s for a central finite
    difference Hessian of a 35-parameter fit.

    Parameters
    ----------
    data : ObservationData
        The light curve that was fitted.
    p : int
        AR order.
    q : int
        MA order.
    slopes : ndarray of shape (d,), optional
        Per-band slopes of a known linear trend. None means no trend.
    **prior
        Penalty keyword arguments of ``build_objective``.

    Returns
    -------
    callable
        ``f(theta, *ignored) -> ndarray`` of shape (n_theta, n_theta), the
        symmetrized Hessian. Non-finite entries give a zero matrix, so the
        caller's positive-definiteness check catches it.
    """
    value_fn_j, _, _ = build_objective(data, p, q, slopes=slopes, **prior)
    grad_fn = jax.grad(value_fn_j)
    hvp = jax.jit(lambda x, v: jax.jvp(grad_fn, (x,), (v,))[1])
    n_theta = p * data.d + q * data.d + data.d * (data.d + 1) // 2 + data.d
    eye = jnp.eye(n_theta, dtype=jnp.float64)

    def f(theta, *ignored):
        x = jnp.asarray(theta, dtype=jnp.float64)
        cols = [np.asarray(hvp(x, eye[i]), dtype=float) for i in range(n_theta)]
        H = np.array(cols)
        if not np.isfinite(H).all():
            return np.zeros((n_theta, n_theta))
        return 0.5 * (H + H.T)

    return f
