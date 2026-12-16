"""Compiled finite-difference value (speed option 2, 2026-12-14).

jax_loglik.make_scipy_value is a compiled copy of fit.neg_loglik for the
finite-difference fits (the per-band warm start runs these under the legacy
hinge). Rule fixed before writing it: on random thetas it agrees with
neg_loglik to 1e-9 relative where both are finite, and it returns the 1e10
rejection exactly where neg_loglik does. Measured 2026-12-14: one-band cases
pass; one two-band (2,1) theta of 40 missed by 2.9e-9, where the stationary
covariance has condition number 1.9e8 (a mode with damping ratio 0.015), so
the two Lyapunov solvers (scipy Bartels-Stewart, a Kronecker solve here)
differ by rounding times that condition number. Two-band cases are therefore
checked at 1e-7; the warm start, the intended use, fits one band at a time. fit(fd_value="jax") must then reach
the same optimum as fit(fd_value="numpy") on a small light curve.

Run: PYTHONUTF8=1 python -m pytest tests/test_fd_value_jax.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mcarma.penalized  # noqa: E402,F401
from mcarma.jax_loglik import make_scipy_value  # noqa: E402
from mcarma.observation import ObservationData  # noqa: E402

F = sys.modules["mcarma.penalized"]


def _data(d, n=240, seed=0):
    rng = np.random.default_rng(seed)
    t = np.sort(np.concatenate([rng.uniform(0, 150, n // 2),
                                rng.uniform(400, 550, n - n // 2)]))
    t = np.round(t, 3)
    band = np.arange(n) % d
    y = 0.3 * np.sin(t / 40.0) + rng.normal(0, 0.05, n)
    R = np.full(n, 0.03 ** 2)
    return ObservationData(t, y, band, R, d=d)


def _theta(d, p, q, rng):
    rows, cols = np.tril_indices(d)
    chol = np.where(rows == cols, rng.uniform(-9, -2, len(rows)),
                    rng.normal(0, 0.01, len(rows)))
    return np.concatenate([rng.uniform(-7, 3, d * p),  # includes hinge hits
                           rng.uniform(-2, 4, d * q), chol,
                           rng.normal(0, 0.1, d)])


@pytest.mark.parametrize("d,p,q", [(1, 1, 0), (1, 2, 0), (1, 2, 1), (2, 2, 1)])
def test_value_matches_neg_loglik(d, p, q):
    data = _data(d)
    f = make_scipy_value(data, p, q)
    rng = np.random.default_rng(100 + 10 * d + 3 * p + q)
    n_fin = 0
    for _ in range(40):
        th = _theta(d, p, q, rng)
        a, b = F.neg_loglik(th, data, p, q), f(th)
        if a == 1e10:
            assert b == 1e10
            continue
        n_fin += 1
        tol = 1e-9 if d == 1 else 1e-7
        assert abs(a - b) <= tol * max(abs(a), 1.0), (th, a, b)
    assert n_fin >= 20
    # The stability rejection: an AR root at -1e-5 is too close to 0.
    th = _theta(d, p, q, rng)
    th[0] = np.log(1e-5)
    if p == 2:
        th[1] = np.log(1e-12)
    assert F.neg_loglik(th, data, p, q) == 1e10 and f(th) == 1e10


def test_fit_same_optimum():
    data = _data(1, n=120, seed=4)
    kw = dict(n_restarts=2, seed=7, maxiter=200)
    a = F.fit(data, 2, 0, **kw)
    b = F.fit(data, 2, 0, fd_value="jax", **kw)
    assert abs(a["loglik"] - b["loglik"]) < 1e-3, (a["loglik"], b["loglik"])
