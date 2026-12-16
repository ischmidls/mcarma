"""estimate.fit(standardize=True): the back-transform and its plumbing.

* unscale_theta gives Sigma -> S Sigma S, mu -> S mu, AR/MA unchanged.
* band_scale_jacobian matches a finite difference of unscale_theta.
* The ordinary log-likelihood is equivariant: nll(theta, y) = nll(theta_s, y/s)
  + sum_b n_b log s_b, for (1,0), (2,0), (2,1).
* fit(standardize=True) feeds the optimizers y/s, R/s^2 and maps the stage-2
  result back (stubbed optimizers, no real fit).

Run: PYTHONUTF8=1 python -m pytest tests/test_standardize.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mcarma.estimate as E  # noqa: E402
from mcarma.penalized import neg_loglik  # noqa: E402
from mcarma.observation import ObservationData  # noqa: E402
from mcarma.reporting import chol_theta_to_sigma  # noqa: E402
from mcarma.stage2 import PLAIN_PK  # noqa: E402

D = 2
SCALE = np.array([0.3, 40.0])


def _theta(p, q, seed=0):
    rng = np.random.default_rng(seed)
    ar = rng.uniform(-4.0, -2.5, D * p)
    ma = rng.uniform(1.0, 2.5, D * q)
    chol = np.array([-2.0, 0.3, -2.4])
    mu = rng.normal(0, 0.05, D)
    return np.concatenate([ar, ma, chol, mu])


def _data(n=60, seed=3, scale=None):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 500, n))
    band = np.arange(n) % D
    y = rng.normal(0, 0.2, n)
    R = np.full(n, 0.03 ** 2)
    if scale is not None:
        y, R = y * scale[band], R * scale[band] ** 2
    return ObservationData(t, y, band, R, d=D)


def test_unscale_theta_maps_sigma_and_mu():
    for p, q in [(1, 0), (2, 0), (2, 1)]:
        th = _theta(p, q)
        out = E.unscale_theta(th, SCALE, D, p, q)
        off = D * p + D * q
        assert np.array_equal(out[:off], th[:off])
        _, S0 = chol_theta_to_sigma(th[off:off + 3], D)
        _, S1 = chol_theta_to_sigma(out[off:off + 3], D)
        assert np.allclose(S1, S0 * np.outer(SCALE, SCALE), rtol=1e-12)
        assert np.allclose(out[-D:], th[-D:] * SCALE)


def test_jacobian_matches_finite_difference():
    p, q = 2, 1
    th = _theta(p, q)
    J = E.band_scale_jacobian(SCALE, D, p, q)
    h = 1e-6
    for i in range(th.size):
        e = np.zeros_like(th); e[i] = h
        fd = (E.unscale_theta(th + e, SCALE, D, p, q)
              - E.unscale_theta(th - e, SCALE, D, p, q)) / (2 * h)
        expect = np.zeros_like(th); expect[i] = J[i]
        assert np.allclose(fd, expect, atol=1e-6), i


def test_loglik_equivariance():
    z = _data()
    y = _data(scale=SCALE)
    shift = float(np.sum(np.log(SCALE[np.asarray(z.band)])))
    for p, q in [(1, 0), (2, 0), (2, 1)]:
        th = _theta(p, q)
        nz = float(neg_loglik(th, z, p, q, **PLAIN_PK))
        ny = float(neg_loglik(E.unscale_theta(th, SCALE, D, p, q), y, p, q,
                              **PLAIN_PK))
        assert np.isclose(ny, nz + shift, rtol=0, atol=1e-7 * max(1, abs(ny)))


def test_fit_standardize_plumbing():
    p, q = 1, 0
    y = _data(scale=SCALE)
    th_std = _theta(p, q)
    seen = {}

    def stub_pen(cdata, p_, q_, **kw):
        seen["y"] = np.asarray(cdata.y_obs, float)
        seen["R"] = np.asarray(cdata.R_list, float).reshape(-1)
        return {"theta": th_std}

    def stub_fin(cdata, p_, q_, theta0, **kw):
        return {"theta": th_std, "ll": -10.0, "ll_start": -12.0,
                "converged": True, "grad_norm": 0.0, "attempt": "stub",
                "trail": [], "fit_result": {"hess_inv": np.eye(th_std.size)}}

    old = E.fit_penalized, E.finish_mle
    E.fit_penalized, E.finish_mle = stub_pen, stub_fin
    try:
        res = E.fit(y, p, q, warm=False, standardize=True)
    finally:
        E.fit_penalized, E.finish_mle = old

    band = np.asarray(y.band)
    for b in range(D):
        assert np.isclose(np.std(seen["y"][band == b]), 1.0)
    yo = np.asarray(y.y_obs, float)
    assert np.allclose(res["scale"], [np.std(yo[band == b]) for b in range(D)])
    shift = float(np.sum(np.log(res["scale"][band])))
    assert np.isclose(res["loglik"], -10.0 - shift)
    assert np.isclose(res["loglik_stage1"], -12.0 - shift)
    off = D * p + D * q
    _, S0 = chol_theta_to_sigma(th_std[off:off + 3], D)
    s = res["scale"]
    assert np.allclose(res["Sigma"], S0 * np.outer(s, s), rtol=1e-10)
    J = E.band_scale_jacobian(s, D, p, q)
    assert np.allclose(np.diag(res["hess_inv"]), J ** 2)
