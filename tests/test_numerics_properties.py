"""
Likelihood, derivative, SE and AICc checks, each against an independent reference.

Reference: the dense Gaussian oracle (mcarma/_oracle.py). The filters round time gaps to 1e-4 day
(jax_loglik._precompute_static, jax_transitions.precompute_transitions_jax), so the oracle is evaluated on the
times rebuilt from the rounded gaps. SEs are checked at the plain likelihood (PLAIN_PK), the stage-2 objective.
"""
import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

import mcarma  # noqa: F401  (enables x64 jax)
from mcarma import _oracle as O
from mcarma.observation import ObservationData
from mcarma.penalized import neg_loglik
from mcarma.selection import compute_aicc, count_params
from mcarma.stage2 import PLAIN_PK, plain_score

jax = pytest.importorskip("jax")
JL = pytest.importorskip("mcarma.jax_loglik")

ORDERS = [(1, 0), (2, 0), (2, 1)]


def _pack(base, V, d, mu):
    """theta = [AR | MA | log-Cholesky | mu] with the given noise covariance V."""
    L = np.linalg.cholesky(V)
    r, c = np.tril_indices(d)
    chol = [2 * np.log(L[i, j]) if i == j else L[i, j] for i, j in zip(r, c)]
    return np.concatenate([base, chol, mu])


def _theta(d, p, q, seed=0):
    """A random interior theta with stationary output sd 0.1 in every band."""
    rng = np.random.default_rng(seed)
    if p == 1:
        ar = np.log(1 / rng.uniform(30, 200, d))
    else:
        r1, r2 = 1 / rng.uniform(30, 200, d), 1 / rng.uniform(0.5, 5, d)
        ar = np.stack([np.log(r1 + r2), np.log(r1 * r2)], axis=1).ravel()
    base = np.concatenate([ar, np.log(rng.uniform(0.5, 5, d * q))])
    A = rng.normal(size=(d, d))
    S = A @ A.T + d * np.eye(d)
    C = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
    F, G, H, V, _ = O.state_space(_pack(base, C, d, np.zeros(d)), d, p, q)
    P = O.stationary_cov_kron(F, G, V)
    D = np.diag(0.1 / np.sqrt(np.einsum("bi,ij,bj->b", H, P, H)))
    return _pack(base, D @ C @ D, d, rng.normal(0, 0.1, d))


def _design(d, n, seed):
    """Irregular times with all bands at one epoch, one band per epoch, filters 0.00083 d apart, a same-time
    repeat, a gap under the 5e-5 d rounding threshold, the 4.90005 d tie, and one 700 d gap."""
    rng = np.random.default_rng(seed)
    t, b = [0.0, 4.90005, 4.90005 + 3e-5, 4.90005 + 3e-5], [0, d - 1, 0, d - 1]
    while len(t) < n:
        base = rng.uniform(10, 120) + (820.0 if rng.random() < 0.5 else 0.0)
        kind = rng.integers(3)
        if kind == 0:
            t += [base] * d
            b += list(range(d))
        elif kind == 1:
            t.append(base)
            b.append(int(rng.integers(d)))
        else:
            t += list(base + 0.00083 * np.arange(d))
            b += list(range(d))
    t, b = np.array(t[:n]), np.array(b[:n])
    o = np.argsort(t, kind="stable")
    return t[o], b[o]


def _data(theta, d, p, q, n, seed):
    t, band = _design(d, n, seed)
    rng = np.random.default_rng(seed + 100)
    R = rng.uniform(0.005, 0.05, n) ** 2
    F, G, H, V, mu = O.state_space(theta, d, p, q)
    K = O.covariance(t, band, F, G, H, V) + np.diag(R)
    y = mu[band] + np.linalg.cholesky(K) @ rng.standard_normal(n)
    return ObservationData(t, y, band, R, d)


def _R(data):
    return np.array([r.item() for r in data.R_list])


def _rounded_times(t):
    return np.concatenate([[t[0]], t[0] + np.cumsum(np.round(np.diff(t), 4))])


def _oracle_ll(theta, data, p, q):
    return O.dense_loglik(theta, _rounded_times(data.t_obs), data.y_obs, data.band, _R(data), data.d, p, q)


def _case(d, p, q, n, seed=0):
    theta = _theta(d, p, q, seed)
    return theta, _data(theta, d, p, q, n, seed)


def _scale(theta, d, p, q):
    """Per-coordinate step scale: the Cholesky off-diagonals are far smaller than 1."""
    s = np.maximum(np.abs(theta), 1e-3)
    r, c = np.tril_indices(d)
    off = d * p + d * q + np.flatnonzero(r != c)
    s[off] = 1e-2 * np.maximum(np.abs(theta[off]), 1e-12)
    return s


def _central(f, x, h):
    out = []
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h[j]
        out.append((np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * h[j]))
    return np.stack(out, axis=-1)


# 1. likelihood ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("d,p,q", [(d, p, q) for d in (1, 2, 3) for p, q in ORDERS] + [(6, 2, 1)])
def test_numpy_and_jax_loglik_match_dense_oracle(d, p, q):
    theta, data = _case(d, p, q, n=90, seed=1)
    dt = np.diff(data.t_obs)
    assert dt.max() > 600 and ((dt > 0) & (dt < 5e-5)).any() and (dt == 0).any()
    ref = _oracle_ll(theta, data, p, q)
    assert -neg_loglik(theta, data, p, q, **PLAIN_PK) == pytest.approx(ref, rel=1e-6)
    assert -float(JL.build_objective(data, p, q, **PLAIN_PK)[0](theta)) == pytest.approx(ref, rel=1e-6)


def test_oracle_matches_drw_closed_form():
    """MCARMA(1,0): Cov(x_i(t), x_j(s)) = exp(-a_i (t - s)) V_ij / (a_i + a_j) for t >= s."""
    d = 3
    theta, data = _case(d, 1, 0, n=40, seed=2)
    a = np.exp(theta[:d])
    L = np.zeros((d, d))
    r, c = np.tril_indices(d)
    L[r, c] = np.where(r == c, np.exp(theta[d:-d] / 2), theta[d:-d])
    V = L @ L.T
    t, b = _rounded_times(data.t_obs), data.band
    lag = t[:, None] - t[None, :]
    later = np.where(lag >= 0, b[:, None], b[None, :])
    K = np.exp(-a[later] * np.abs(lag)) * V[np.ix_(b, b)] / (a[b][:, None] + a[b][None, :]) + np.diag(_R(data))
    res = data.y_obs - theta[-d:][b]
    ll = -0.5 * (res @ np.linalg.solve(K, res) + np.linalg.slogdet(K)[1] + len(t) * np.log(2 * np.pi))
    assert _oracle_ll(theta, data, 1, 0) == pytest.approx(ll, rel=1e-10)


# 2. derivatives -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("d,p,q", [(2, 1, 0), (2, 2, 0), (2, 2, 1), (6, 2, 1)])
def test_plain_gradient_matches_finite_differences(d, p, q):
    theta, data = _case(d, p, q, n=80, seed=3)
    value, vg = JL.build_objective(data, p, q, **PLAIN_PK)[:2]
    s = _scale(theta, d, p, q)
    g = np.asarray(vg(theta)[1]) * s
    fd = _central(value, theta, 1e-6 * s) * s
    np.testing.assert_allclose(g, fd, rtol=0, atol=1e-5 * max(1.0, np.abs(g).max()))


def test_plain_hvp_hessian_is_symmetric_and_matches_finite_differences():
    d, p, q = 2, 2, 1
    theta, data = _case(d, p, q, n=60, seed=4)
    value, vg = JL.build_objective(data, p, q, **PLAIN_PK)[:2]
    s = _scale(theta, d, p, q)
    S = np.outer(s, s)
    H = JL.make_scipy_hessian_hvp(data, p, q, **PLAIN_PK)(theta) * S
    top = np.abs(H).max()
    np.testing.assert_allclose(H, H.T, rtol=0, atol=1e-8 * top)
    from_grad = _central(lambda x: vg(x)[1], theta, 1e-6 * s) * S
    np.testing.assert_allclose(H, from_grad, rtol=0, atol=1e-5 * top)
    h = 1e-4
    E = np.diag(h * s)
    f = lambda x: float(value(x))  # noqa: E731
    from_value = np.array([[f(theta + a + b) - f(theta + a - b) - f(theta - a + b) + f(theta - a - b)
                            for b in E] for a in E]) / (4 * h * h)
    np.testing.assert_allclose(H, from_value, rtol=0, atol=1e-4 * top)


# 3. score and information identity ----------------------------------------------------------------------------
@pytest.mark.parametrize("p,q", ORDERS)
def test_score_has_mean_zero_and_information_identity(p, q):
    """M curves drawn from the oracle's N(m, K). E[score] = 0 and E[score score'] = E[-Hessian of ll] = J, with
    J_jk = tr(K^-1 dK_j K^-1 dK_k) / 2 + dm_j' K^-1 dm_k. The curves are stacked 1e5 days apart, where the
    transition matrix is zero, so one likelihood call gives every curve's score."""
    d, n, M = 2, 20, 1000
    theta = _theta(d, p, q, 5)
    rng = np.random.default_rng(6)
    t = np.sort(np.round(rng.uniform(0, 300, n), 2))
    band = np.tile([0, 1], n // 2)
    R = rng.uniform(0.01, 0.05, n) ** 2

    def moments(th):
        F, G, H, V, mu = O.state_space(th, d, p, q)
        return mu[band], O.covariance(t, band, F, G, H, V) + np.diag(R)

    m, K = moments(theta)
    Y = m + rng.standard_normal((M, n)) @ np.linalg.cholesky(K).T
    s = _scale(theta, d, p, q)
    dm = _central(lambda x: moments(x)[0], theta, 1e-5 * s)
    dK = _central(lambda x: moments(x)[1], theta, 1e-5 * s)
    cf = cho_factor(K)
    W = [cho_solve(cf, dK[..., j]) for j in range(theta.size)]
    J = np.array([[0.5 * np.trace(a @ b) for b in W] for a in W]) + dm.T @ cho_solve(cf, dm)

    stacked = ObservationData((t[None, :] + 1e5 * np.arange(M)[:, None]).ravel(), Y.ravel(),
                              np.tile(band, M), np.tile(R, M), d)
    _, vg, _, ll_vec = JL.build_objective(stacked, p, q, with_scores=True, **PLAIN_PK)
    scores = np.asarray(jax.jit(jax.jacfwd(ll_vec))(theta)).reshape(M, n, theta.size).sum(axis=1)
    np.testing.assert_allclose(scores.sum(0), -np.asarray(vg(theta)[1]), rtol=1e-8, atol=1e-6)

    sd = np.sqrt(np.diag(J))
    z_mean = scores.mean(0) / (sd / np.sqrt(M))
    assert np.abs(z_mean).max() < 4.5
    prod = scores[:, :, None] * scores[:, None, :]
    se = prod.std(0) / np.sqrt(M)
    assert np.abs((prod.mean(0) - J) / se).max() < 5.0
    # Per-curve Hessians give the Monte Carlo error of the mean Hessian, which is far larger than J's own scale for a
    # weakly informative coefficient such as an MA term. (The HVP Hessian is checked in the test above.)
    per_curve = lambda th: -ll_vec(th).reshape(M, n).sum(axis=1)  # noqa: E731
    Hm = np.asarray(jax.jit(jax.jacfwd(jax.jacfwd(per_curve)))(theta))
    diff, se_h = Hm.mean(0) - J, Hm.std(0) / np.sqrt(M)
    exact = se_h < 1e-6 * np.outer(sd, sd)  # the mu block does not depend on the data
    np.testing.assert_allclose((diff / np.outer(sd, sd))[exact], 0.0, rtol=0, atol=1e-5)
    assert np.abs(diff[~exact] / se_h[~exact]).max() < 5.0


# 4. SEs of rho12 and alpha11 ----------------------------------------------------------------------------------
def _sigma(theta, d, p, q):
    return O.state_space(theta, d, p, q)[3]


def _rho_alpha(theta, d, p, q, dl):
    V = _sigma(theta, d, p, q)
    V = V + dl * np.trace(V) / d * np.eye(d)
    alpha = -O.state_space(theta, d, p, q)[0][(p - 1) * d, (p - 1) * d]
    return np.array([V[1, 0] / np.sqrt(V[0, 0] * V[1, 1]), alpha])


@pytest.mark.parametrize("d,dl", [(2, 0.0), (3, 0.05), (6, 0.0), (6, 0.05)])
def test_delta_method_se_of_rho12_and_alpha11(d, dl):
    from mcarma.inference import extract_alpha11, extract_rho12
    p, q = 2, 1
    theta = _theta(d, p, q, 7)
    s = _scale(theta, d, p, q)
    A = np.random.default_rng(8).normal(size=(theta.size, theta.size))
    cov = (A @ A.T / theta.size) * np.outer(1e-2 * s, 1e-2 * s)
    G = _central(lambda x: _rho_alpha(x, d, p, q, dl), theta, 1e-6 * s)
    ref_se = np.sqrt(np.einsum("ij,jk,ik->i", G, cov, G))
    val = _rho_alpha(theta, d, p, q, dl)
    rho = extract_rho12(theta, cov, p, q, d, diag_load_lambda=dl)
    alpha = extract_alpha11(theta, cov)
    assert (rho["value"], alpha["raw"]) == pytest.approx(tuple(val), rel=1e-10)
    assert (rho["se"], alpha["raw_se"]) == pytest.approx(tuple(ref_se), rel=1e-5)


def test_chol_jacobian_matches_finite_differences():
    from mcarma.reporting import chol_jacobian
    d = 6
    theta = _theta(d, 1, 0, 9)
    block = theta[d:-d]
    s = _scale(theta, d, 1, 0)[d:-d]

    def vech(x):
        return _sigma(np.concatenate([theta[:d], x, theta[-d:]]), d, 1, 0)[np.tril_indices(d)]

    fd = _central(vech, block, 1e-6 * s) * s
    np.testing.assert_allclose(chol_jacobian(block, d) * s, fd, rtol=0, atol=1e-7 * np.abs(fd).max())


def test_polished_covariance_matches_inverse_oracle_hessian():
    """standard_errors end to end: the reported covariance is the inverse Hessian of the oracle's negative
    log-likelihood at the reported point."""
    from mcarma.inference import standard_errors
    d = 2
    theta, data = _case(d, 1, 0, n=90, seed=10)
    out = standard_errors(theta, data, 1, 0, use_jax=True)
    x = out["theta_se"]
    assert out["pd"] and "jax_hvp_hess" in out["se_backend"]
    h = 1e-2 * np.sqrt(np.diag(out["cov"]))  # a step of 0.01 SE keeps the second difference above rounding
    f = lambda v: -_oracle_ll(v, data, 1, 0)  # noqa: E731
    E = np.diag(h)
    H = np.array([[f(x + a + b) - f(x + a - b) - f(x - a + b) + f(x - a - b) for b in E] for a in E])
    cov = np.linalg.inv(H / (4 * np.outer(h, h)))
    np.testing.assert_allclose(np.sqrt(np.diag(out["cov"])), np.sqrt(np.diag(cov)), rtol=1e-3)


# 5. AICc ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("p,q,k", [(1, 0, 33), (2, 0, 39), (2, 1, 45)])
def test_aicc_six_bands_uses_k_and_number_of_observations(p, q, k):
    theta, data = _case(6, p, q, n=90, seed=11)
    assert count_params(6, p, q) == len(theta) == k
    ll, aicc = plain_score(theta, data, p, q)
    n = data.n
    expected = (2 * k - 2 * ll) + 2 * k * (k + 1) / (n - k - 1)
    assert aicc == pytest.approx(expected, rel=1e-12)
    assert compute_aicc(ll, k, n) == pytest.approx(expected, rel=1e-12)
