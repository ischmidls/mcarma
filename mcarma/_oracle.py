"""Exact Gaussian log-likelihood by dense covariance, for audits and tests only (not a fitting path).

The MCARMA observation vector y (n observations, each one band at one time) is Gaussian with mean
m_k = mu_b(k) + s_b(k) t_k (s = the fixed per-band slopes, or 0) and covariance K + diag(R), where

    K[j, k] = h_b(k)' Phi(t_k - t_j) P0 h_b(j),   t_k >= t_j,

h_b is band b's row of H, Phi(tau) = exp(F tau) and P0 solves F P0 + P0 F' + G Sigma G' = 0. This
module builds K without the filter's code path: P0 by a Kronecker linear solve (not scipy's Lyapunov
solver), Phi from the eigendecomposition of F (exact for distinct eigenvalues, no expm overflow, no
long-gap shortcut, no projection, no jitter). The parametrization (theta -> F, G, H, Sigma) is shared
with the filter on purpose; tests/test_higher_order_loglik.py checks it separately.

Cost is O(n^2 d p) for K and O(n^3) for the Cholesky, so n up to a few thousand.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular

from .parametrization import build_state_space, unpack_params_jones

__all__ = []


def state_space(theta, d, p, q):
    ar, ma, Sigma = unpack_params_jones(theta[:-d], d, p, q)
    F, G, H, Sigma = build_state_space(ar, ma, Sigma, d, p, q)
    return F, G, H, Sigma, np.asarray(theta[-d:], float)


def stationary_cov_kron(F, G, Sigma):
    """P0 from (I kron F + F kron I) vec(P0) = -vec(G Sigma G')."""
    n = F.shape[0]
    A = np.kron(np.eye(n), F) + np.kron(F, np.eye(n))
    P = np.linalg.solve(A, -(G @ Sigma @ G.T).reshape(-1, order="F")).reshape(n, n, order="F")
    return 0.5 * (P + P.T)


def covariance(t, band, F, G, H, Sigma, max_cond=1e8):
    """Dense K (n x n) at the observed (time, band) pairs, without measurement error."""
    lam, V = np.linalg.eig(F)
    if np.linalg.cond(V) > max_cond:
        raise np.linalg.LinAlgError(f"eigenvectors of F ill-conditioned (cond {np.linalg.cond(V):.2e})")
    Vinv = np.linalg.inv(V)
    P0 = stationary_cov_kron(F, G, Sigma)
    t = np.asarray(t, float)
    hb = H[np.asarray(band, int)]                       # (n, m): row k is h_b(k)
    a = hb @ V                                          # (n, m) left factors
    c = Vinv @ P0 @ hb.T                                # (m, n) right factors
    tau = np.maximum(t[:, None] - t[None, :], 0.0)      # tau[k, j] = t_k - t_j, kept where t_k >= t_j
    K = np.zeros((len(t), len(t)), complex)
    with np.errstate(over="ignore", under="ignore"):
        for i in range(len(lam)):                       # K[k, j] = sum_i a[k, i] e^{lam_i tau} c[i, j]
            K += np.outer(a[:, i], c[i, :]) * np.exp(lam[i] * tau)
    K = np.real(K)
    low = np.tril(K)
    return low + np.tril(low, -1).T


def dense_loglik(theta, t, y, band, R, d, p, q, slopes=None):
    """log N(y; m, K + diag R) by Cholesky in float64. Returns nan if K + R is not PD."""
    F, G, H, Sigma, mu = state_space(np.asarray(theta, float), d, p, q)
    band = np.asarray(band, int)
    t = np.asarray(t, float)
    m = mu[band] + (0.0 if slopes is None else np.asarray(slopes, float)[band] * t)
    Kf = covariance(t, band, F, G, H, Sigma)
    Kf[np.diag_indices_from(Kf)] += np.asarray(R, float)
    try:
        L = np.linalg.cholesky(Kf)
    except np.linalg.LinAlgError:
        return float("nan")
    z = np.linalg.solve(L, np.asarray(y, float) - m)
    return float(-0.5 * z @ z - np.log(np.diag(L)).sum() - 0.5 * len(t) * np.log(2 * np.pi))


def dense_loglik_blocked(theta, t, y, band, R, d, p, q, block=1000):
    """dense_loglik for n in the tens of thousands: one n x n float64 array, K filled in row blocks (lower
    triangle only) and factored in place. t must be sorted. Returns nan if K + R is not PD."""
    F, G, H, Sigma, mu = state_space(np.asarray(theta, float), d, p, q)
    band = np.asarray(band, int)
    t = np.asarray(t, float)
    if np.any(np.diff(t) < 0):
        raise ValueError("t must be sorted")
    lam, V = np.linalg.eig(F)
    if np.linalg.cond(V) > 1e8:
        raise np.linalg.LinAlgError(f"eigenvectors of F ill-conditioned (cond {np.linalg.cond(V):.2e})")
    hb = H[band]
    a = hb @ V
    c = np.linalg.inv(V) @ stationary_cov_kron(F, G, Sigma) @ hb.T
    n = len(t)
    K = np.empty((n, n), order="F")
    with np.errstate(over="ignore", under="ignore"):
        for s in range(0, n, block):
            e = min(s + block, n)
            tau = np.maximum(t[s:e, None] - t[None, :e], 0.0)
            acc = np.zeros((e - s, e), complex)
            for i in range(len(lam)):
                term = np.exp(lam[i] * tau)
                term *= a[s:e, i][:, None]
                term *= c[i, :e][None, :]
                acc += term
            K[s:e, :e] = acc.real
    K[np.diag_indices(n)] += np.asarray(R, float)
    try:
        L = cholesky(K, lower=True, overwrite_a=True, check_finite=False)
    except np.linalg.LinAlgError:
        return float("nan")
    z = solve_triangular(L, np.asarray(y, float) - mu[band], lower=True, check_finite=False)
    return float(-0.5 * z @ z - np.log(np.diag(L)).sum() - 0.5 * n * np.log(2 * np.pi))


def rounded_gap_times(t, decimals=4):
    """Times whose consecutive gaps are the gaps the Kalman filters use: precompute_transitions_jax and the JAX
    objective compute each transition at np.round(t_i - t_(i-1), decimals). t'_0 = t_0, t'_i = t'_(i-1) +
    round(t_i - t_(i-1)); a positive gap that rounds to 0 becomes a tie, as in the filters (Phi = I, Q = 0)."""
    t = np.asarray(t, float)
    g = np.round(np.diff(t), decimals)
    return np.concatenate([[0.0], np.cumsum(g)]) + t[0]


def dense_loglik_data(theta, data, p, q, slopes=None):
    """dense_loglik on an ObservationData."""
    R = np.array([r[0, 0] for r in data.R_list])
    return dense_loglik(theta, data.t_obs, data.y_obs, data.band, R, data.d, p, q, slopes=slopes)
