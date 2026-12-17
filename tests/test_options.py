"""Priors / OptimizerOptions (0.4.0): grouped keywords give the same fit as the
plain keywords, keep the keyword defaults, and refuse a keyword set both ways."""
import inspect

import numpy as np
import pytest

from mcarma import OptimizerOptions, Priors, fit_penalized
from mcarma.estimate import stage1_priors
from mcarma.objective import neg_loglik
from mcarma.observation import ObservationData


def _data():
    rng = np.random.default_rng(3)
    n = 120
    t = np.sort(rng.uniform(0, 400, n))
    band = np.tile([0, 1], n // 2)
    y = np.sin(t / 40.0) + 0.3 * rng.standard_normal(n)
    return ObservationData(t, y, band, np.full(n, 0.05), 2)


def test_field_defaults_match_the_keywords():
    sig = inspect.signature(fit_penalized).parameters
    for cls in (Priors, OptimizerOptions):
        for name, f in cls.__dataclass_fields__.items():
            assert name in sig, name
            assert f.default is sig[name].default or f.default == sig[name].default, name


def test_both_call_styles_give_the_same_fit():
    data = _data()
    pri_kw = dict(stage1_priors(data.y_obs, data.band, data.d), diag_load_lambda=0.05)
    opt_kw = dict(n_restarts=3, maxiter=200)
    a = fit_penalized(data, 1, 0, seed=7, **pri_kw, **opt_kw)
    b = fit_penalized(data, 1, 0, seed=7, priors=Priors(**pri_kw), options=OptimizerOptions(**opt_kw))
    np.testing.assert_array_equal(a["theta"], b["theta"])
    assert a["loglik"] == b["loglik"] and a["loglik_pure"] == b["loglik_pure"]
    assert a["restarts"] == b["restarts"]
    # and the objective at that theta is the same function value either way
    assert np.isfinite(neg_loglik(a["theta"], data, 1, 0))


def test_keyword_set_both_ways_is_refused():
    data = _data()
    with pytest.raises(TypeError, match="n_restarts"):
        fit_penalized(data, 1, 0, n_restarts=2, options=OptimizerOptions(n_restarts=3))
    with pytest.raises(TypeError, match="Priors"):
        fit_penalized(data, 1, 0, priors=OptimizerOptions())
