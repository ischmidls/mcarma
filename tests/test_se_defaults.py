"""SE and bootstrap defaults (0.3.0): None means the estimator `mcarma.fit` reports.

* inference: prior_kwargs=None differentiates the plain likelihood (PLAIN_PK);
  {} keeps neg_loglik's own defaults (the pre-0.3.0 meaning of None).
* inference: slopes reach the objective.
* bootstrap: prior=None refits with the two-stage estimator; a dict refits with
  fit_penalized under those keywords. Stubs only, no real fits.

Run: PYTHONUTF8=1 python -m pytest tests/test_se_defaults.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mcarma.bootstrap as B  # noqa: E402
import mcarma.inference as I  # noqa: E402
from mcarma.observation import ObservationData  # noqa: E402
from mcarma.stage2 import PLAIN_PK  # noqa: E402

D, P, Q = 2, 1, 0
THETA = np.array([-3.0, -3.2, -2.3, 0.2, -2.5, 0.0, 0.0])


def _data(slopes=None, n=40, seed=1):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 400, n))
    band = np.arange(n) % D
    y = rng.normal(0, 0.2, n)
    if slopes is not None:
        y = y + np.asarray(slopes)[band] * t
    R = np.full(n, 0.02 ** 2)
    return ObservationData(t, y, band, R, d=D)


def test_resolve_prior():
    assert I._resolve_prior(None) == PLAIN_PK
    assert I._resolve_prior({}) == {}
    pk = {"ar_band_lambda": 5.0}
    out = I._resolve_prior(pk)
    assert out == pk and out is not pk


def test_mle_cov_none_is_plain():
    data = _data()
    c_none, _ = I.mle_cov(THETA, data, P, Q)
    c_plain, _ = I.mle_cov(THETA, data, P, Q, dict(PLAIN_PK))
    assert np.array_equal(c_none, c_plain, equal_nan=True)  # NaN where the Hessian is flat


def test_mle_cov_slopes_reach_objective():
    s = np.array([1e-3, -2e-3])
    c_trend, _ = I.mle_cov(THETA, _data(slopes=s), P, Q, slopes=s)
    c_flat, _ = I.mle_cov(THETA, _data(), P, Q)
    # equal up to finite-difference noise (~1e-5 relative) ...
    # (THETA is not a maximum: coordinates whose pseudo-inverse variance is not
    # positive are NaN on both sides, and must be NaN in the same places.)
    assert np.allclose(c_trend, c_flat, rtol=1e-3, atol=1e-6, equal_nan=True)
    # ... and leaving the trend out of the objective changes the answer
    c_miss, _ = I.mle_cov(THETA, _data(slopes=s), P, Q)
    ok = np.isfinite(c_miss) & np.isfinite(c_flat)
    assert ok.any()
    assert not np.allclose(c_miss[ok], c_flat[ok], rtol=1e-2, atol=1e-4)


class _Rec:
    def __init__(self):
        self.calls = []

    def __call__(self, db, p, q, **kw):
        self.calls.append(kw)
        return {"theta": np.array(THETA)}


def _with_stubs(fn):
    old = B.fit_two_stage, B.fit, B.build_perband_warm_theta
    two, pen = _Rec(), _Rec()
    B.fit_two_stage, B.fit = two, pen
    B.build_perband_warm_theta = lambda *a, **k: np.array(THETA)
    try:
        fn()
    finally:
        B.fit_two_stage, B.fit, B.build_perband_warm_theta = old
    return two, pen


def test_bootstrap_none_uses_two_stage():
    data = _data()
    two, pen = _with_stubs(lambda: B.parametric_bootstrap_se(
        THETA, data, P, Q, n_boot=3, n_restarts_perband=1))
    assert len(two.calls) == 3 and not pen.calls


def test_bootstrap_dict_uses_fit_penalized():
    data = _data()
    two, pen = _with_stubs(lambda: B.subsampling_se(
        THETA, data, P, Q, prior={"ar_band_lambda": 0.0}, n_sub=3,
        n_restarts_perband=1))
    assert len(pen.calls) == 3 and not two.calls
    assert all(c["ar_band_lambda"] == 0.0 and "warm_theta" in c for c in pen.calls)
