"""MCARMA(p, q) above second order: the numpy and JAX likelihoods are the exact Gaussian likelihood.

The numpy path is objective.neg_loglik -> build_state_space -> kalman.loglik; the JAX path is
jax_loglik.build_objective (any q < p since 0.4.1). No other test runs either above second
order, so this file checks the numpy path two ways and then the JAX value, gradient and Hessian.

1. Representation. For band b the transfer function of the state-space model,
   e_b' H (i w I - F)^{-1} G e_b, must equal b_b(i w) / a_b(i w), where
   a_b(z) is the product of the AR Jones factors (z + a) and (z^2 + a1 z + a2) and
   b_b(z) is the product of the MA factors in MA form, (b_0 z + 1) and (b_1 z^2 + b_2 z + 1)
   (parametrization.ma_polynomial). Off-diagonal entries must be zero, and the eigenvalues
   of F must be the roots of the a_b. The MA zeros from _ma_roots_from_factor and
   reporting.timescales must be the zeros of b_b. (Before 0.4.1, build_state_space used
   1 + c_q z + ... + c_1 z^q from the monic product, wrong for q >= 3, and the root
   helpers read quadratic factors the other way round, wrong for q >= 2.)

2. Likelihood. With every prior off, -neg_loglik must equal the log density of
   y ~ N(m, K), with m_k = mu_{b_k} and
   K_kj = h_k' expm(F (t_k - t_j)) P h_j + R_k [j = k]  for t_j <= t_k,
   where h_k = H' e_{b_k} and P solves F P + P F' + G V G' = 0 (the stationary state
   covariance). P and expm come from scipy, not from the package, so the discretization
   and the filter are both checked. Sigma is scaled so each band's stationary sd is 0.1,
   as for normalized flux. The reference is computed in time units of S days
   (Z_u = D Z with D = diag(S^k), F_u = S D F D^-1, G V G' -> S D G V G' D, H_u = H D^-1),
   which keeps P well conditioned up to p = 6; the answer does not depend on S.
   Before 0.4.1, p >= 3 failed by up to hundreds of nats: in day units P0 got an absolute
   1e-12 on its diagonal, its eigenvalues were floored at 1e-9, and Q = P0 - Phi P0 Phi'
   lost its small entries to cancellation. From 0.4.1 the filter works in balanced
   coordinates for p >= 3 (statespace.balance_state_space). Tolerance 1e-5 nats for
   p >= 3. Orders p <= 2 keep the old code path, which is off by about 1e-4 nats at (2, 1)
   (same causes, smaller), so their tolerance is 1e-3 nats, far below any AICc difference.
"""
import os
import sys

import numpy as np
import pytest
from scipy.linalg import expm, solve_continuous_lyapunov

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcarma.observation import ObservationData  # noqa: E402
from mcarma.objective import neg_loglik  # noqa: E402
from mcarma.parametrization import (  # noqa: E402
    _ma_roots_from_factor, build_state_space, pack_params_jones, unpack_params_jones)
from mcarma.reporting import timescales  # noqa: E402
from mcarma.simulate import simulate  # noqa: E402
from mcarma.smoother import smooth  # noqa: E402

ORDERS = [(1, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (5, 2), (6, 0), (6, 3)]
PRIORS_OFF = dict(ar_band_lambda=0.0, ma_band_lambda=0.0)
S_DAYS = 60.0


def _ll_atol(p):
    return 1e-5 if p >= 3 else 1e-3


def _factors(order, rng):
    """Jones factors with timescales between about 5 and 200 days.

    Linear factor (z + a): root -a. Quadratic (z^2 + a1 z + a2): a2 = w0^2, a1 = 2 zeta w0,
    with zeta in (0.3, 2), so both under- and overdamped pairs occur.
    """
    out = []
    if order % 2:
        out.append((1.0 / rng.uniform(5.0, 200.0),))
    for _ in range(order // 2):
        w0 = 1.0 / rng.uniform(5.0, 200.0)
        zeta = rng.uniform(0.3, 2.0)
        out.append((2.0 * zeta * w0, w0 ** 2))
    return out


def _ma_factors(order, rng):
    """MA factors in MA form: (b z + 1) has its zero at -1/b; b in timescale units (days)."""
    out = []
    if order % 2:
        out.append((rng.uniform(0.5, 20.0),))
    for _ in range(order // 2):
        out.append((rng.uniform(1.0, 20.0), rng.uniform(1.0, 50.0)))
    return out


def _design(d, n, seed):
    """Irregular times with some ties (several bands at one epoch), as in the real data."""
    rng = np.random.default_rng(seed)
    t = np.sort(np.round(rng.uniform(0.0, 800.0, size=n)))
    band = rng.integers(0, d, size=n)
    R = rng.uniform(0.005, 0.03, size=n) ** 2
    return t, band, R


def _theta(d, p, q, seed, output_sd=None):
    rng = np.random.default_rng(seed)
    ar = [_factors(p, rng) for _ in range(d)]
    ma = [_ma_factors(q, rng) for _ in range(d)]
    A = rng.normal(size=(d, d))
    S = A @ A.T + d * np.eye(d)
    corr = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
    sd = rng.uniform(0.02, 0.1, size=d)
    V = corr * np.outer(sd, sd)
    mu = rng.normal(size=d)
    if output_sd is not None:
        F, G, H, _ = build_state_space(*unpack_params_jones(pack_params_jones(ar, ma, V), d, p, q),
                                       d, p, q)
        P = _stationary_cov_balanced(F, G, V, p, d)
        c = output_sd / np.sqrt(np.einsum("bi,ij,bj->b", H, P, H))
        V = V * np.outer(c, c)
    return np.concatenate([pack_params_jones(ar, ma, V), mu]), ar, ma, V, mu


def _balance(p, d, s=S_DAYS):
    D = np.kron(np.diag(s ** np.arange(p)), np.eye(d))
    return D, np.linalg.inv(D)


def _stationary_cov_balanced(F, G, V, p, d, s=S_DAYS):
    """P solving F P + P F' + G V G' = 0, computed in time units of s days."""
    D, Di = _balance(p, d, s)
    Pu = solve_continuous_lyapunov(s * D @ F @ Di, -s * D @ G @ V @ G.T @ D)
    return Di @ (0.5 * (Pu + Pu.T)) @ Di


def _exact_loglik(t, y, band, R, F, G, H, V, mu, p, d, s=S_DAYS):
    """log N(y; m, K), with K built from scipy's Lyapunov solve and expm in units of s days."""
    D, Di = _balance(p, d, s)
    Fu = s * D @ F @ Di
    Pu = solve_continuous_lyapunov(Fu, -s * D @ G @ V @ G.T @ D)
    Pu = 0.5 * (Pu + Pu.T)
    hs = (H @ Di).T[:, band]                # (dp, n): column k is h_k in the scaled units
    u = t / s
    n = len(t)
    K = np.empty((n, n))
    for j in range(n):
        for k in range(j, n):
            c = hs[:, k] @ expm(Fu * (u[k] - u[j])) @ Pu @ hs[:, j]   # Cov(Y_k, Y_j), t_k >= t_j
            K[j, k] = K[k, j] = c
    K[np.diag_indices(n)] += R
    r = y - mu[band]
    L = np.linalg.cholesky(K)
    z = np.linalg.solve(L, r)
    return -0.5 * (z @ z) - np.log(np.diag(L)).sum() - 0.5 * n * np.log(2 * np.pi)


def _poly(factors):
    """Product of AR-form factors, highest power first."""
    out = np.array([1.0])
    for f in factors:
        out = np.convolve(out, [1.0, *f])
    return out


def _ma_poly(factors):
    """Product of MA-form factors (b_0 z + 1), (b_1 z^2 + b_2 z + 1), highest power first."""
    out = np.array([1.0])
    for f in factors:
        out = np.convolve(out, [*f, 1.0])
    return out


@pytest.mark.parametrize("p,q", ORDERS)
def test_transfer_function_is_carma(p, q):
    d = 2
    theta, ar, ma, V, _ = _theta(d, p, q, seed=10 * p + q)
    ar_u, ma_u, V_u = unpack_params_jones(theta[:-d], d, p, q)
    F, G, H, _ = build_state_space(ar_u, ma_u, V_u, d, p, q)
    assert F.shape == (d * p, d * p)
    roots = np.concatenate([np.roots(_poly(ar[b])) for b in range(d)])
    eig = np.linalg.eigvals(F)
    assert np.allclose(np.sort_complex(eig), np.sort_complex(roots), rtol=1e-8, atol=1e-12)
    for w in [1e-3, 0.02, 0.3]:
        T = H @ np.linalg.solve(1j * w * np.eye(d * p) - F, G)
        for b in range(d):
            a_b = np.polyval(_poly(ar[b]), 1j * w)
            m_b = np.polyval(_ma_poly(ma[b]), 1j * w) if q else 1.0
            assert np.isclose(T[b, b], m_b / a_b, rtol=1e-8)
            for c in range(d):
                if c != b:
                    assert abs(T[b, c]) < 1e-12 * abs(T[b, b])
    if q:
        zeros = {b: np.sort_complex(np.roots(_ma_poly(ma[b]))) for b in range(d)}
        tsc = timescales(theta, d, p, q)["ma_roots"]
        for b in range(d):
            helper = np.sort_complex(np.concatenate(
                [_ma_roots_from_factor(f) for f in ma_u[b]]))
            assert np.allclose(helper, zeros[b], rtol=1e-9)
            assert np.allclose(np.sort_complex(tsc[b]), zeros[b], rtol=1e-9)


@pytest.mark.parametrize("p,q", [(3, 1), (4, 3), (6, 0)])
def test_simulate_and_smoother_run_above_second_order(p, q):
    """simulate draws with the stationary variance; the smoother's sd is finite and positive."""
    d = 2
    t = np.arange(0.0, 3000.0, 3.0)
    band = np.arange(len(t)) % d
    R = np.full(len(t), 1e-6)
    theta, _, _, _, mu = _theta(d, p, q, seed=7 * p + q, output_sd=0.1)
    sim = simulate(theta, ObservationData(t, np.zeros(len(t)), band, R, d), p, q, seed=3)
    y = sim.data.y_obs
    for b in range(d):
        sd = np.std(y[band == b])
        assert 0.05 < sd < 0.2, (b, sd)        # stationary sd 0.1, one long draw
    ar_u, ma_u, V_u = unpack_params_jones(theta[:-d], d, p, q)
    F, G, H, V = build_state_space(ar_u, ma_u, V_u, d, p, q)
    out = smooth(sim.data.t_obs, y, F, G, H, V,
                     sim.data.C_list, sim.data.R_list, mu.reshape(d, 1))
    assert out is not None
    assert np.all(np.isfinite(out["yhat_smooth"])) and np.all(out["std_state"] > 0)


@pytest.mark.parametrize("p,q", ORDERS)
def test_numpy_loglik_is_exact_gaussian(p, q):
    d = 3
    t, band, R = _design(d, 45, seed=p * 7 + q)
    theta, _, _, _, mu = _theta(d, p, q, seed=100 + 10 * p + q, output_sd=0.1)
    ar_u, ma_u, V_u = unpack_params_jones(theta[:-d], d, p, q)
    F, G, H, V = build_state_space(ar_u, ma_u, V_u, d, p, q)
    rng = np.random.default_rng(5)
    y = mu[band] + rng.normal(scale=0.1, size=len(t))
    data = ObservationData(t, y, band, R, d)
    nll = neg_loglik(theta, data, p, q, **PRIORS_OFF)
    ll_exact = _exact_loglik(t, y, band, R, F, G, H, V, mu, p, d)
    assert np.isfinite(nll)
    assert abs(-nll - ll_exact) < _ll_atol(p), (p, q, -nll, ll_exact)


# ---- JAX objective (any order since 0.4.1) ------------------------------------------
# Priors on in the gradient and Hessian checks: the band and damping priors read the AR
# and MA roots, which have their own code for p >= 3 or q >= 2 (jax_loglik._general_roots).
JAX_PRIORS = dict(ar_band_lambda=1.0, ma_band_lambda=1.0, ar_damping_lambda=1.0,
                  chol_ridge_lambda=0.5, chol_ridge_center=np.log(0.05 ** 2),
                  chol_ridge_onesided=True)


def _jax_case(p, q, d=3):
    t, band, R = _design(d, 45, seed=p * 7 + q)
    theta, _, _, _, mu = _theta(d, p, q, seed=100 + 10 * p + q, output_sd=0.1)
    y = mu[band] + np.random.default_rng(5).normal(scale=0.1, size=len(t))
    return theta, mu, (t, y, band, R), ObservationData(t, y, band, R, d)


def _fd_steps(theta, d, p, q):
    # Relative steps: the Cholesky off-diagonals are ~1e-9 in day units for slow roots,
    # so a fixed step leaves the region where the objective is quadratic.
    h = 1e-6 * np.maximum(np.abs(theta), 1e-3)
    ii = np.tril_indices(d)
    off = d * p + d * q + np.flatnonzero(ii[0] != ii[1])
    h[off] = 1e-8 * np.maximum(np.abs(theta[off]), 1e-12)
    return h


@pytest.mark.parametrize("p,q", ORDERS)
def test_jax_loglik_is_exact_gaussian(p, q):
    J = pytest.importorskip("mcarma.jax_loglik")
    assert J.supports(p, q)
    theta, mu, (t, y, band, R), data = _jax_case(p, q)
    d = data.d
    F, G, H, V = build_state_space(*unpack_params_jones(theta[:-d], d, p, q), d, p, q)
    ll_exact = _exact_loglik(t, y, band, R, F, G, H, V, mu, p, d)
    v, g = J.make_scipy_objective(data, p, q, **PRIORS_OFF)(theta)
    assert np.all(np.isfinite(g))
    assert abs(-v - ll_exact) < _ll_atol(p), (p, q, -v, ll_exact)
    # numpy and JAX must give the same penalized objective
    assert abs(v - neg_loglik(theta, data, p, q, **PRIORS_OFF)) < _ll_atol(p)
    vp = J.make_scipy_objective(data, p, q, **JAX_PRIORS)(theta)[0]
    assert abs(vp - neg_loglik(theta, data, p, q, **JAX_PRIORS)) < _ll_atol(p)


@pytest.mark.parametrize("p,q", [(1, 0), (2, 1), (3, 0), (3, 2), (4, 1), (5, 2), (6, 3)])
def test_jax_gradient_matches_finite_differences(p, q):
    J = pytest.importorskip("mcarma.jax_loglik")
    theta, _, _, data = _jax_case(p, q)
    f = J.make_scipy_objective(data, p, q, **JAX_PRIORS)
    _, g = f(theta)
    E = np.eye(len(theta))
    fd = np.array([(f(theta + h * e)[0] - f(theta - h * e)[0]) / (2 * h)
                   for h, e in zip(_fd_steps(theta, data.d, p, q), E)])
    err = np.abs(fd - g) / np.maximum(np.abs(g), 1.0)
    assert err.max() < 1e-3, (p, q, int(err.argmax()), err.max())


@pytest.mark.parametrize("p,q", [(2, 1), (3, 1), (4, 2)])
def test_jax_hvp_hessian_matches_gradient_differences(p, q):
    J = pytest.importorskip("mcarma.jax_loglik")
    theta, _, _, data = _jax_case(p, q)
    f = J.make_scipy_objective(data, p, q, **JAX_PRIORS)
    Hs = J.make_scipy_hessian_hvp(data, p, q, **JAX_PRIORS)(theta)
    assert np.all(np.isfinite(Hs)) and np.allclose(Hs, Hs.T)
    hs = _fd_steps(theta, data.d, p, q)
    for k in range(0, len(theta), 3):
        e = np.zeros_like(theta)
        e[k] = hs[k]
        col = (f(theta + e)[1] - f(theta - e)[1]) / (2 * hs[k])
        scale = np.maximum(np.abs(Hs[:, k]), np.abs(Hs[k, k]) ** 0.5 + 1.0)
        assert np.max(np.abs(col - Hs[:, k]) / scale) < 1e-3, (p, q, k)


@pytest.mark.parametrize("p,q", ORDERS)
@pytest.mark.parametrize("scale", [25.0, 0.125])
def test_rescaled_time_gives_the_same_likelihood(p, q, scale):
    """parametrization.rescale_time_theta: fitting in time units of `scale` days loses nothing.

    -neg_loglik(theta, t) must equal -neg_loglik(rescale_time_theta(theta, scale), t / scale)
    with priors off (y and R do not change), and the inverse map must return theta.
    The filters cache transitions on gaps rounded to 1e-4 time units, so the scales are
    chosen to keep the integer-day gaps of _design exact. Orders p <= 2 are checked only
    for scale > 1: their absolute floors on P0 (see the module docstring) grow relative to
    Sigma when Sigma shrinks by scale^(2p - 1).
    """
    from mcarma.parametrization import rescale_time_theta
    if p <= 2 and scale < 1:
        pytest.skip("absolute P0 floors of the p <= 2 path")
    theta, mu, (t, y, band, R), data = _jax_case(p, q)
    d = data.d
    th_u = rescale_time_theta(theta, d, p, q, scale)
    data_u = ObservationData(t / scale, y, band, R, d)
    ll = -neg_loglik(theta, data, p, q, **PRIORS_OFF)
    ll_u = -neg_loglik(th_u, data_u, p, q, **PRIORS_OFF)
    assert abs(ll - ll_u) < _ll_atol(p), (p, q, ll, ll_u)
    assert np.allclose(rescale_time_theta(th_u, d, p, q, 1.0 / scale), theta, rtol=1e-12)
    np.testing.assert_array_equal(th_u[-d:], mu)
    J = pytest.importorskip("mcarma.jax_loglik")
    v_u = J.make_scipy_objective(data_u, p, q, **PRIORS_OFF)(th_u)[0]
    assert abs(-v_u - ll) < _ll_atol(p), (p, q, -v_u, ll)
