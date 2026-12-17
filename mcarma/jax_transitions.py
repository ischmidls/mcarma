"""
mcarma/jax_transitions.py
==========================
Batched discrete-time transition precomputation via JAX, with overflow guards.

Replaces the per-step _transition_cache loop in kalman.loglik.

Discretization
--------------
For ``dZ = F Z dt + G dB`` with ``Cov(dB)=V dt`` and stationary covariance
``P0`` (Lyapunov solution of ``F P0 + P0 Fᵀ + G V Gᵀ = 0``), the exact
discrete-time transition over a gap ``dt`` is

    Phi = exp(F·dt),   Q = P0 − Phi P0 Phiᵀ.

This Lyapunov form is used instead of the Van Loan augmented-matrix extraction.
The earlier Van Loan code built ``[[F, GVGᵀ],[0,-Fᵀ]]`` (a sign-flipped
convention) and so produced a wrong ``Q`` — off by ~2× even at moderate dt and
divergent at the ~100-unit seasonal gaps, where the anti-stable ``-Fᵀ`` block
makes ``expm`` overflow (Phi~1e39, Q~1e182, not even PSD). The Lyapunov form
needs only the bounded ``Phi`` and ``P0``, so it is stable for every dt and
matches the defining integral to floating-point precision.

Guards retained
---------------
- Non-finite fallback: if ``jax_expm(F·dt)`` is non-finite (only when F is
  near-unstable, i.e. an out-of-range parameter during optimisation), that dt
  falls back to ``Phi = 0, Q = P_stationary``.
- ``Q`` is symmetrised (``0.5*(Q+Q.T)``) and projected to PSD only if a tiny
  negative eigenvalue appears.
"""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm as jax_expm
import numpy as np

# Internal module: nothing here is public API (tests/test_public_api.py).
__all__ = []

jax.config.update("jax_enable_x64", True)


@jax.jit
def _lyap_batch(F_j, P0_j, dts):
    """
    Batched discrete-time transition via the exact Lyapunov form.

    Returns (Phis, Qs) each of shape (k, n, n), where

        Phi = exp(F*dt)
        Q   = P0 - Phi P0 Phi^T   ( = integral_0^dt e^{Fs} G V G^T e^{F^T s} ds ).

    This replaces the previous Van Loan extraction, which used a sign-flipped
    augmented matrix [[F, GVGT],[0,-F^T]] and so produced a wrong Qd (off by ~2x
    even at moderate dt, and divergent at large dt because the anti-stable -F^T
    block overflows expm). The Lyapunov form needs only the bounded Phi=exp(F*dt)
    and the stationary covariance P0, so it is stable for all dt.
    """
    def single(dt):
        Phi = jax_expm(F_j * dt)
        Q   = P0_j - Phi @ P0_j @ Phi.T
        Q   = 0.5 * (Q + Q.T)
        return Phi, Q

    return jax.vmap(single)(dts)


def _bucket(k):
    """Batch length for k unique gaps: the next power of two, at least 8.

    jax.jit compiles once per input shape. Padding every batch to a power of
    two means one light curve compiles once (its unique gaps are fixed), and
    light curves of similar length share a compilation.
    """
    return max(8, 1 << (int(k) - 1).bit_length())


def precompute_transitions_jax(t_obs, F, G, Sigma,
                                lambda_max_real, P_stationary):
    """
    Precompute discrete-time transitions for all unique time gaps in t_obs.

    Parameters
    ----------
    t_obs : ndarray of shape (n,)
        Observation times, sorted.
    F : ndarray of shape (m, m)
        Drift matrix.
    G : ndarray of shape (m, d)
        Input matrix (unused; kept for the caller's signature).
    Sigma : ndarray of shape (d, d)
        Driving covariance (unused; kept for the caller's signature).
    lambda_max_real : float
        Largest real part of the eigenvalues of F.
    P_stationary : ndarray of shape (m, m)
        Stationary state covariance.

    Returns
    -------
    Phi_arr, Q_arr : list of length n
        ``Phi_arr[k], Q_arr[k]`` take the state from epoch k-1 to epoch k.
        Entry 0 is None. A zero gap gives ``(I, 0)``.

    Notes
    -----
    Gaps are rounded to 1e-4 days and each unique gap is computed once. All
    unique gaps go to ``_lyap_batch`` in one call, zero-padded to ``_bucket``
    length, so the call has the same shape for every theta of a light curve
    and jax compiles it once. Gaps with ``exp(lambda_max_real dt) < 1e-10`` are
    then set to ``Phi = 0, Q = P_stationary`` (the process has forgotten its
    state), as before. Until 2026-12 only the remaining gaps were sent, so the
    batch shape changed with theta and each new shape triggered a compile.

    Overflow guard: if ``expm`` gives non-finite values for a gap (F near
    unstable), that gap also falls back to ``Phi = 0, Q = P_stationary``.
    ``Q`` is symmetrised and projected to the PSD cone only when its smallest
    eigenvalue is below -1e-10.
    """
    n     = F.shape[0]
    n_obs = len(t_obs)
    eps   = 1e-10

    t = np.asarray(t_obs, dtype=float)
    dts = t[1:] - t[:-1]
    nonzero = dts > 0.0
    unique_dts, inv = np.unique(np.round(dts[nonzero], 4), return_inverse=True)
    U = len(unique_dts)

    # Slot 0 = zero gap (I, 0); slot 1 + j = unique gap j.
    Phi_all = np.empty((U + 1, n, n))
    Q_all   = np.empty((U + 1, n, n))
    Phi_all[0] = np.eye(n)
    Q_all[0]   = 0.0

    if U > 0:
        padded = np.zeros(_bucket(U))
        padded[:U] = unique_dts
        Phis_j, Qs_j = _lyap_batch(jnp.asarray(F, dtype=jnp.float64),
                                   jnp.asarray(P_stationary, dtype=jnp.float64),
                                   jnp.asarray(padded))
        Phis = np.array(Phis_j[:U])
        Qs   = np.array(Qs_j[:U])

        if lambda_max_real < 0:
            fallback = np.exp(lambda_max_real * unique_dts) < eps
        else:
            fallback = np.zeros(U, dtype=bool)
        finite = (np.isfinite(Phis).all(axis=(1, 2))
                  & np.isfinite(Qs).all(axis=(1, 2)))
        fallback |= ~finite

        Qs = 0.5 * (Qs + np.transpose(Qs, (0, 2, 1)))
        ok = ~fallback
        if ok.any():
            min_eig = np.linalg.eigvalsh(Qs[ok]).min(axis=1)
            bad = np.flatnonzero(ok)[min_eig < -1e-10]
            if bad.size:
                from mcarma.parametrization import project_pd
                for i in bad:
                    Qs[i] = project_pd(Qs[i])
        Phis[fallback] = 0.0
        Qs[fallback]   = P_stationary
        Phi_all[1:] = Phis
        Q_all[1:]   = Qs

    slot = np.zeros(n_obs - 1, dtype=int) if n_obs > 1 else np.zeros(0, int)
    slot[nonzero] = 1 + inv
    Phi_arr = [None] + list(Phi_all[slot])
    Q_arr   = [None] + list(Q_all[slot])
    return Phi_arr, Q_arr
