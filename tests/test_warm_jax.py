"""build_perband_warm_theta(use_jax_grad=...): the A3 speed candidate.

* Off (default) calls fit() exactly as before: no JAX flag, no band lambdas,
  so the legacy finite-difference fit under the hinge is unchanged.
* On passes use_jax_grad=True with the stage-1 soft band strengths, which is
  the configuration fit() can run on the JAX objective (the hinge has no JAX
  copy, so without band lambdas fit() would fall back to finite differences).
* One small real (1,0) warm start on two bands returns a finite theta.

Run: PYTHONUTF8=1 python -m pytest tests/test_warm_jax.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mcarma.penalized  # noqa: E402,F401  (load the submodule)
from mcarma.estimate import AR_BAND_LAMBDA, MA_BAND_LAMBDA  # noqa: E402
from mcarma.model_utils import build_perband_warm_theta  # noqa: E402

# mcarma.fit names the public function, so fetch the submodule itself.
F = sys.modules["mcarma.penalized"]

D = 2


def _arrays(n=80, seed=5):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 800, n))
    band = np.arange(n) % D
    y = rng.normal(0, 0.2, n)
    R = np.full(n, 0.03 ** 2)
    return t, y, band, R


def _capture(monkeypatch):
    calls = []

    def fake_fit(data, p, q=0, **kw):
        calls.append(kw)
        k = data.d * p + data.d * q + data.d * (data.d + 1) // 2 + data.d
        return {"theta": np.zeros(k), "status": "ok"}

    monkeypatch.setattr(F, "fit", fake_fit)
    return calls


def test_default_keeps_legacy_call(monkeypatch):
    calls = _capture(monkeypatch)
    t, y, band, R = _arrays()
    build_perband_warm_theta(t, y, band, R, d=D, p=1, q=0, seed=1)
    assert len(calls) == D
    for kw in calls:
        assert "use_jax_grad" not in kw
        assert "ar_band_lambda" not in kw and "ma_band_lambda" not in kw


def test_jax_flag_passes_soft_band_prior(monkeypatch):
    calls = _capture(monkeypatch)
    t, y, band, R = _arrays()
    build_perband_warm_theta(t, y, band, R, d=D, p=2, q=1, seed=1,
                             use_jax_grad=True)
    assert len(calls) == D
    for kw in calls:
        assert kw["use_jax_grad"] is True
        assert kw["ar_band_lambda"] == AR_BAND_LAMBDA
        assert kw["ma_band_lambda"] == MA_BAND_LAMBDA


def test_jax_warm_start_runs():
    t, y, band, R = _arrays()
    th = build_perband_warm_theta(t, y, band, R, d=D, p=1, q=0, n_restarts=1,
                                  seed=2, use_jax_grad=True)
    assert th is not None
    assert th.shape == (D * 1 + D * (D + 1) // 2 + D,)
    assert np.all(np.isfinite(th))
