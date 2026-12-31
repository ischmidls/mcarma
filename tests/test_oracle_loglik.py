"""The filter likelihood against the exact dense Gaussian density (AUDIT.md, 2026-12-21).

Before 2026-12-21 two things made the p <= 2 likelihood wrong at fits with a fast AR root or a
near-singular Sigma: jax expm overflowed over seasonal gaps (JAX NaN, and numpy fell back to
Phi = 0), and the numpy P0 had every eigenvalue raised to 1e-9 (up to 32 nats off on lad). The rule
fixed before the fix: at ordinary and at degenerate points, numpy neg_loglik and the JAX value both
match mcarma._oracle.dense_loglik to 1e-6 nats (JAX 1e-3: its 1e-10 Lyapunov ridge), and the closed-form Phi matches scipy expm to 1e-8
(relative) wherever expm is finite.

Run: PYTHONUTF8=1 python -m pytest tests/test_oracle_loglik.py
"""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mcarma.jax_loglik as J  # noqa: E402
from mcarma import _oracle as O  # noqa: E402
from mcarma.jax_transitions import companion_coeffs, phi_companion  # noqa: E402
from mcarma.observation import ObservationData  # noqa: E402
from mcarma.penalized import neg_loglik  # noqa: E402

PK = dict(ar_band_lambda=0.0, ma_band_lambda=0.0)
DTS = [1e-4, 0.01, 0.5, 3.0, 16.0, 120.0, 744.0]


def _phi(a1, a2, dt):
    return np.array(phi_companion(2, (jnp.array([a1]), jnp.array([a2])), jnp.array([dt])))[0]


@pytest.mark.parametrize("a1,a2", [(2.0, 1.0), (2.0, 1.0 + 1e-9), (0.3, 0.5), (4e4, 4e4 / 95),
                                   (1e-3, 1e-2), (10.0, 1e-3), (0.2, 0.01)])
def test_phi_matches_expm(a1, a2):
    F = np.array([[0.0, 1.0], [-a2, -a1]])
    for dt in DTS:
        E = expm(F * dt)
        if not np.isfinite(E).all():
            continue
        P = _phi(a1, a2, dt)
        assert np.abs(P - E).max() <= 1e-8 * np.abs(E).max() + 1e-300, (a1, a2, dt)


def test_phi_fast_root_long_gap_is_finite_and_keeps_the_slow_mode():
    # The failure case: roots -1/95 and about -4e4 per day over a 744-day gap.
    a1, a2 = 4e4 + 1 / 95, 4e4 / 95
    lam, V = np.linalg.eig(np.array([[0.0, 1.0], [-a2, -a1]]))
    for dt in [16.0, 744.0]:
        P = _phi(a1, a2, dt)
        exact = np.real(V @ np.diag(np.exp(lam * dt)) @ np.linalg.inv(V))
        assert np.isfinite(P).all()
        assert np.allclose(P, exact, rtol=1e-8, atol=1e-300)
        assert P[0, 0] > 0.0          # the slow mode survives (the old fallback set Phi = 0)


def test_phi_gradient_is_finite_across_critical_damping():
    # The series branch takes over near s = a1^2/4 - a2 = 0; the gradient must not jump or NaN.
    def f(x):
        c0, c1, c22 = companion_coeffs(x[0], x[1], 3.0)
        return c0 + 2.0 * c1 + 3.0 * c22
    g = jax.grad(f)
    for a2 in [1.0 - 1e-3, 1.0 - 1e-6, 1.0, 1.0 + 1e-6, 1.0 + 1e-3]:
        x = jnp.array([2.0, a2])
        gx = np.array(g(x))
        h = 1e-6
        fd = [(f(x.at[i].add(h)) - f(x.at[i].add(-h))) / (2 * h) for i in range(2)]
        assert np.isfinite(gx).all()
        assert np.allclose(gx, fd, rtol=1e-5, atol=1e-8), (a2, gx, fd)


def _data(d, n, seed, long_gaps=True):
    rng = np.random.default_rng(seed)
    if long_gaps:   # three seasons of 60 days separated by 300- and 744-day gaps
        t = np.concatenate([rng.uniform(0, 60, n // 3), rng.uniform(360, 420, n // 3),
                            rng.uniform(1164, 1224, n - 2 * (n // 3))])
    else:
        t = rng.uniform(0, 200, n)
    t = np.sort(np.round(t, 4))       # the filter keys gaps on 1e-4 d
    band = rng.integers(0, d, n)
    y = rng.normal(0, 0.3, n)
    R = np.full(n, 0.03 ** 2)
    return ObservationData(t, y, band, R, d=d)


def _theta(d, p, q, rng, fast=False, tiny=None):
    if p == 2:
        ar = np.empty(2 * d)
        for b in range(d):    # roots -1/tau_slow and -1/tau_fast
            r1 = 1 / rng.uniform(30, 200)
            r2 = 4e4 if (fast and b == 0) else 1 / rng.uniform(0.5, 5)
            ar[2 * b], ar[2 * b + 1] = np.log(r1 + r2), np.log(r1 * r2)
    else:
        ar = np.log(1 / rng.uniform(30, 200, d))
    ma = np.log(rng.uniform(0.5, 5, d * q))
    rows, cols = np.tril_indices(d)
    chol = np.where(rows == cols, rng.uniform(-6, -3, len(rows)), rng.normal(0, 0.02, len(rows)))
    if tiny is not None:
        chol[np.flatnonzero(rows == cols)[tiny]] = -37.0
    mu = rng.normal(0, 0.1, d)
    return np.concatenate([ar, ma, chol, mu])


CASES = [  # (d, p, q, fast root in band 0, Sigma_ii collapsed for band i)
    (1, 1, 0, False, None), (3, 1, 0, False, 1),
    (3, 2, 0, False, None), (3, 2, 1, False, None),
    (3, 2, 0, True, None), (3, 2, 1, True, 2), (3, 2, 0, False, 2),
]


@pytest.mark.parametrize("d,p,q,fast,tiny", CASES)
def test_numpy_and_jax_match_dense_density(d, p, q, fast, tiny):
    data = _data(d, 240, seed=10 * d + p + q)
    rng = np.random.default_rng(100 + 10 * p + q + 3 * fast)
    for _ in range(3):
        th = _theta(d, p, q, rng, fast=fast, tiny=tiny)
        F, *_ = O.state_space(th, d, p, q)
        exact = O.dense_loglik_data(th, data, p, q)
        assert np.isfinite(exact)
        ll_np = -neg_loglik(th, data, p, q, **PK)
        ll_jx = -float(J.build_objective(data, p, q, **PK)[0](th))
        assert abs(ll_np - exact) < 1e-6, (ll_np, exact, np.linalg.eigvals(F))
        # JAX adds 1e-10 to the Lyapunov operator to keep its backward pass finite near marginal
        # stability (jax_loglik._stationary_cov); that moves P0 by ~1e-8 relative and the value by
        # 1e-5 to 1e-4 nats here, below the 0.01-nat rule of AUDIT.md Q1.
        assert abs(ll_jx - exact) < 1e-3, (ll_jx, exact, np.linalg.eigvals(F))


@pytest.mark.parametrize("p,q", [(1, 0), (2, 0), (2, 1)])
def test_blocked_dense_matches_dense(p, q):
    """dense_loglik_blocked (the DDF form of the final rescore: K in row blocks, lower triangle only, factored in
    place) equals dense_loglik to 1e-8 nats at n = 1500, six bands, with tied times, a block size that does not
    divide n, and the band means taken from theta as in dense_loglik (no slopes; the LSST scores use none)."""
    d, n = 6, 1500
    data = _data(d, n, seed=11)
    t = data.t_obs.copy()
    t[100:104] = t[100]                   # tied times inside one block and across a block edge
    t[210:213] = t[210]
    theta = _theta(d, p, q, np.random.default_rng(5))
    R = np.array([r[0, 0] for r in data.R_list])
    a = O.dense_loglik(theta, t, data.y_obs, data.band, R, d, p, q)
    b = O.dense_loglik_blocked(theta, t, data.y_obs, data.band, R, d, p, q, block=211)
    assert np.isfinite(a) and abs(a - b) < 1e-8, (a, b)
    with pytest.raises(ValueError):
        O.dense_loglik_blocked(theta, t[::-1], data.y_obs, data.band, R, d, p, q)


def test_lower_cholesky_ignores_upper_triangle():
    """dense_loglik_blocked leaves the upper triangle of K unset; scipy's lower Cholesky must never read it."""
    from scipy.linalg import cholesky
    rng = np.random.default_rng(0)
    A = rng.normal(size=(300, 300))
    S = A @ A.T + 300 * np.eye(300)
    G = np.asfortranarray(S.copy())
    G[np.triu_indices(300, 1)] = np.nan
    L = cholesky(G, lower=True, overwrite_a=True, check_finite=False)
    assert np.allclose(np.tril(L), np.linalg.cholesky(S), rtol=1e-12, atol=1e-12)


def test_rounded_gap_times_reproduce_the_filter_gaps():
    """rounded_gap_times (the 2026-12-31 rounded-gap check of the DDF dense likelihood): the gaps of t' are the
    gaps the filters use, np.round(dt, 4), on a DDF-like curve (MJD-sized times, many gaps under 0.05 d, some under
    5e-5 d that round to 0); the numpy and JAX filters give the same value on t and t'; and at t' the numpy filter
    equals the exact dense density, so dense at t' measures the dense method alone."""
    d, p, q, n = 6, 2, 1, 600
    rng = np.random.default_rng(3)
    gaps = np.concatenate([rng.uniform(0.001, 0.05, n - 60), rng.uniform(0, 5e-5, 30), rng.uniform(1, 30, 29)])
    t = 60000.0 + np.concatenate([[0.0], np.cumsum(rng.permutation(gaps))])
    tp = O.rounded_gap_times(t, 4)
    g = np.round(np.diff(t), 4)
    assert np.abs(np.diff(tp) - g).max() < 1e-9
    assert np.array_equal(np.round(np.diff(tp), 4), g)
    assert (np.diff(tp) == 0).sum() >= (np.diff(t) < 5e-5).sum() > 0
    band, y, R = rng.integers(0, d, n), rng.normal(0, 0.3, n), np.full(n, 0.03 ** 2)
    a, b = ObservationData(t, y, band, R, d=d), ObservationData(tp, y, band, R, d=d)
    th = _theta(d, p, q, np.random.default_rng(8))
    np_t, np_tp = -neg_loglik(th, a, p, q, **PK), -neg_loglik(th, b, p, q, **PK)
    jx_t, jx_tp = (-float(J.build_objective(x, p, q, **PK)[0](th)) for x in (a, b))
    assert abs(np_t - np_tp) < 1e-8 and abs(jx_t - jx_tp) < 1e-8, (np_t, np_tp, jx_t, jx_tp)
    assert abs(np_tp - O.dense_loglik_blocked(th, tp, y, band, R, d, p, q, block=97)) < 1e-6
