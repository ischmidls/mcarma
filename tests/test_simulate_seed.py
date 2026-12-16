"""Regression test: ``simulate`` must be reproducible from its seed alone.

Before 2026-08-24 the process noise came from numpy's global stream, so the same ``seed`` gave a different
light curve each time and no earlier simulated curve can be rebuilt from its recorded seed.
"""
import numpy as np

from mcarma.observation import ObservationData
from mcarma.optimizer_utils import pack_params_jones
from mcarma.simulate import simulate


def _setup(d=2, n=120):
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0.0, 1000.0, size=n))
    band = rng.integers(0, d, size=n)
    data = ObservationData(t, np.zeros(n), band, np.full(n, 0.01), d)
    wn, zeta = 0.05, 0.4
    ar = [[(2 * zeta * wn, wn ** 2)] for _ in range(d)]
    ma = [[(1 / (2.5 * wn),)] for _ in range(d)]
    theta = np.concatenate([pack_params_jones(ar, ma, 0.5 * np.eye(d)), np.zeros(d)])
    return theta, data


def test_same_seed_same_curve_whatever_the_global_stream():
    theta, data = _setup()
    np.random.seed(1)
    a = simulate(theta, data, 2, 1, seed=42).data.y_obs
    np.random.seed(2)
    b = simulate(theta, data, 2, 1, seed=42).data.y_obs
    np.testing.assert_array_equal(a, b)


def test_different_seed_different_curve():
    theta, data = _setup()
    a = simulate(theta, data, 2, 1, seed=42).data.y_obs
    b = simulate(theta, data, 2, 1, seed=43).data.y_obs
    assert not np.allclose(a, b)
