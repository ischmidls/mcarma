"""The parallel-in-time filter (kalman_impl="assoc") gives the sequential filter's likelihood.

Sarkka & Garcia-Fernandez (2021) Lemmas 7-8 compute the same filtered moments as the
usual recursion, so the per-observation log-likelihood and its gradient must agree
to rounding. The design repeats some timestamps (dt = 0 steps, identity transition
and zero Q) because the multiband light curves have them.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.test_gic import _theta_true  # noqa: E402


def _design_ties(d, n_per, seed):
    from mcarma.observation import ObservationData
    rng = np.random.default_rng(seed)
    n = n_per * d
    t = np.sort(np.round(rng.uniform(0.0, 600.0, size=n)))   # integer days: ties
    band = rng.integers(0, d, size=n)
    R = rng.uniform(0.005, 0.03, size=n)
    return ObservationData(t, np.zeros(n), band, R, d)


def test_assoc_matches_sequential():
    import jax
    jax.config.update("jax_enable_x64", True)
    from mcarma.jax_loglik import build_objective
    from mcarma.simulate import simulate
    for p, q in [(1, 0), (2, 0), (2, 1)]:
        d = 3
        data = _design_ties(d, 80, seed=3)
        assert np.any(np.diff(np.asarray(data.t_obs)) == 0.0)
        th = _theta_true(d, p, q)
        sim = simulate(th, data, p, q, seed=11)
        kw = dict(ar_band_lambda=1.0, ma_band_lambda=1.0, diag_load_lambda=0.05)
        _, vg_s, _, llv_s = build_objective(sim.data, p, q, with_scores=True, **kw)
        _, vg_a, _, llv_a = build_objective(sim.data, p, q, with_scores=True,
                                            kalman_impl="assoc", **kw)
        x = np.asarray(th) + 0.05 * np.random.default_rng(p + q).standard_normal(len(th))
        l_s, l_a = np.asarray(llv_s(x)), np.asarray(llv_a(x))
        assert np.max(np.abs(l_s - l_a)) < 1e-8, (p, q, np.max(np.abs(l_s - l_a)))
        (v_s, g_s), (v_a, g_a) = vg_s(x), vg_a(x)
        assert abs(float(v_s) - float(v_a)) < 1e-7
        g_s, g_a = np.asarray(g_s), np.asarray(g_a)
        assert np.max(np.abs(g_s - g_a)) < 1e-6 * max(1.0, np.max(np.abs(g_s))), (p, q)


def test_unknown_impl_is_refused():
    import pytest
    from mcarma.jax_loglik import build_objective
    data = _design_ties(2, 10, seed=0)
    with pytest.raises(ValueError):
        build_objective(data, 1, 0, kalman_impl="nope")
