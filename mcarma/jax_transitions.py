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
- For p <= 2, Phi is the closed form per band (``phi_companion``), not
  ``expm``, which overflowed at fast AR roots over seasonal gaps.
- Non-finite fallback: if Phi or Q is non-finite for a dt, that dt falls back
  to ``Phi = 0, Q = P_stationary``.
- ``Q`` is symmetrised (``0.5*(Q+Q.T)``) and clipped to PSD only if a tiny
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


def companion_coeffs(a1, a2, dt):
    """
    Closed-form ``exp(F_b dt)`` for one band's 2x2 companion block.

    For ``F_b = [[0, 1], [-a2, -a1]]`` (characteristic polynomial
    ``s^2 + a1 s + a2``, both roots in the left half plane when a1, a2 > 0),
    Sylvester's formula gives ``exp(F_b dt) = c0 I + c1 F_b``. Returns
    ``(c0, c1, c22)`` with ``c22 = c0 - a1 c1``, so the block is
    ``[[c0, c1], [-a2 c1, c22]]``. Arrays broadcast.

    With ``m = -a1/2`` and ``s = a1^2/4 - a2`` the roots are ``m +- sqrt(s)``
    and ``c1 = e^{m dt} sinh(sqrt(s) dt)/sqrt(s)``,
    ``c0 = e^{m dt} (cosh(sqrt(s) dt) - m sinh(sqrt(s) dt)/sqrt(s))``, both
    entire in s. Three branches:

    - ``|s| dt^2 < 1e-3``: Taylor series in ``s dt^2`` (near-critical damping,
      where the root form loses precision); truncation error below 1e-16.
    - ``s > 0`` (overdamped): written with the slow root
      ``r_s = -a2/(a1/2 + sqrt(s))`` (no cancellation) as
      ``e^{r_s dt}`` times terms in ``e^{-2 sqrt(s) dt}``, so a fast root and a
      long gap underflow to 0 instead of overflowing.
    - ``s < 0`` (underdamped): cos/sin of ``sqrt(-s) dt``.

    ``jax.scipy.linalg.expm`` (scaling and squaring) overflowed at fast AR
    roots and seasonal gaps; this replaces it for p <= 2 (AUDIT.md, Step 0).
    Each branch receives a safe argument where it is not selected, so the
    gradient has no NaN from the unused branches.
    """
    m = -0.5 * a1
    s = 0.25 * a1 * a1 - a2
    z = s * dt * dt
    small = jnp.abs(z) < 1e-3
    em = jnp.exp(m * dt)

    zs = jnp.where(small, z, 0.0)
    S1 = 1.0 + zs / 6.0 + zs * zs / 120.0 + zs ** 3 / 5040.0   # sinh(x)/x
    C = 1.0 + zs / 2.0 + zs * zs / 24.0 + zs ** 3 / 720.0       # cosh(x)
    c1_ser = em * dt * S1
    c0_ser = em * (C - m * dt * S1)
    c22_ser = em * (C + m * dt * S1)

    pos = (~small) & (s > 0.0)
    dl = jnp.sqrt(jnp.where(pos, s, 1.0))
    rs = -a2 / (0.5 * a1 + dl)                  # slow root m + sqrt(s)
    er = jnp.exp(rs * dt)
    e2 = jnp.exp(-2.0 * dl * dt)
    sh = -jnp.expm1(-2.0 * dl * dt) / (2.0 * dl)   # e^{-sqrt(s) dt} sinh/sqrt(s)
    c1_h = er * sh
    c0_h = er * (e2 + (dl - m) * sh)
    c22_h = er * (e2 + rs * sh)

    neg = (~small) & (s < 0.0)
    w = jnp.sqrt(jnp.where(neg, -s, 1.0))
    sw = jnp.sin(w * dt) / w
    cw = jnp.cos(w * dt)
    c1_t = em * sw
    c0_t = em * (cw - m * sw)
    c22_t = em * (cw + m * sw)

    def pick(a, b, c):
        return jnp.where(small, a, jnp.where(pos, b, c))

    return (pick(c0_ser, c0_h, c0_t), pick(c1_ser, c1_h, c1_t),
            pick(c22_ser, c22_h, c22_t))


def phi_companion(p, a, dts):
    """
    ``exp(F dt)`` for each dt, for a lag-major block-companion F with p <= 2.

    Parameters
    ----------
    p : int, 1 or 2
    a : tuple of arrays of shape (d,)
        ``(a0,)`` for p = 1 (``F = -diag(a0)``); ``(a1, a2)`` for p = 2
        (``F = [[0, I], [-diag(a2), -diag(a1)]]``).
    dts : array of shape (k,)

    Returns
    -------
    array of shape (k, d p, d p)
    """
    if p == 1:
        (a0,) = a
        e = jnp.exp(-a0[None, :] * dts[:, None])          # (k, d)
        return jax.vmap(jnp.diag)(e)
    a1, a2 = a
    c0, c1, c22 = companion_coeffs(a1[None, :], a2[None, :], dts[:, None])
    D = jax.vmap(jnp.diag)
    top = jnp.concatenate([D(c0), D(c1)], axis=2)
    bot = jnp.concatenate([D(-a2[None, :] * c1), D(c22)], axis=2)
    return jnp.concatenate([top, bot], axis=1)


def companion_structure(F):
    """
    ``(p, a)`` if F is a lag-major block-companion drift with p <= 2, else None.

    ``a`` is as in ``phi_companion``. Every p <= 2 model from
    ``statespace.build_state_space`` has this form; balanced p >= 3 models
    do not, and keep ``expm``.
    """
    F = np.asarray(F, dtype=float)
    n = F.shape[0]
    off = F - np.diag(np.diag(F))
    if not off.any():
        return 1, (-np.diag(F),)
    if n % 2:
        return None
    d = n // 2
    A, B, C, Dm = F[:d, :d], F[:d, d:], F[d:, :d], F[d:, d:]
    if (A.any() or not np.array_equal(B, np.eye(d))
            or (C - np.diag(np.diag(C))).any()
            or (Dm - np.diag(np.diag(Dm))).any()):
        return None
    return 2, (-np.diag(Dm), -np.diag(C))


@jax.jit
def _lyap_batch_p1(a0, P0_j, dts):
    Phis = phi_companion(1, (a0,), dts)
    Qs = P0_j[None] - jnp.einsum("kij,jl,kml->kim", Phis, P0_j, Phis)
    return Phis, 0.5 * (Qs + jnp.transpose(Qs, (0, 2, 1)))


@jax.jit
def _lyap_batch_p2(a1, a2, P0_j, dts):
    Phis = phi_companion(2, (a1, a2), dts)
    Qs = P0_j[None] - jnp.einsum("kij,jl,kml->kim", Phis, P0_j, Phis)
    return Phis, 0.5 * (Qs + jnp.transpose(Qs, (0, 2, 1)))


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

    Phi: for p <= 2 (``companion_structure``) the closed form
    ``phi_companion``, which cannot overflow; otherwise ``expm``. Since
    2026-12-21; before, ``expm`` overflowed at fast AR roots and long gaps
    (AUDIT.md). If Phi or Q is still non-finite for a gap, that gap falls back
    to ``Phi = 0, Q = P_stationary``. ``Q`` is symmetrised and clipped to the
    PSD cone (eigenvalues at 0) only when its smallest eigenvalue is below
    -1e-10.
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
        P0_j = jnp.asarray(P_stationary, dtype=jnp.float64)
        cs = companion_structure(F)
        if cs is None:
            Phis_j, Qs_j = _lyap_batch(jnp.asarray(F, dtype=jnp.float64),
                                       P0_j, jnp.asarray(padded))
        elif cs[0] == 1:
            Phis_j, Qs_j = _lyap_batch_p1(jnp.asarray(cs[1][0]), P0_j,
                                          jnp.asarray(padded))
        else:
            Phis_j, Qs_j = _lyap_batch_p2(jnp.asarray(cs[1][0]),
                                          jnp.asarray(cs[1][1]), P0_j,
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
                    # Clip to the PSD cone at 0 (an absolute 1e-9 floor
                    # biased fits with small variances; AUDIT.md Q1).
                    Qs[i] = project_pd(Qs[i], min_eig=0.0)
        Phis[fallback] = 0.0
        Qs[fallback]   = P_stationary
        Phi_all[1:] = Phis
        Q_all[1:]   = Qs

    slot = np.zeros(n_obs - 1, dtype=int) if n_obs > 1 else np.zeros(0, int)
    slot[nonzero] = 1 + inv
    Phi_arr = [None] + list(Phi_all[slot])
    Q_arr   = [None] + list(Q_all[slot])
    return Phi_arr, Q_arr
