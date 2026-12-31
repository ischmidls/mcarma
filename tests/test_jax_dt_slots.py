"""Time-gap slots in the JAX likelihood (mcarma/jax_loglik.py, 2026-12-30).

The slot of each gap once came from a dict keyed on Python round(dt, 4), while the slots themselves came from
np.round(dt, 4). The two disagree at some ties (4.90005 -> 4.9 by np.round, 4.9001 by round), which raised
KeyError on 60 LSST curves in the subspace SE run. The slots now come from np.unique's inverse.
"""
import numpy as np

from mcarma.jax_loglik import _precompute_static
from mcarma.observation import ObservationData


def test_gap_where_the_two_roundings_disagree():
    assert np.round(4.90005, 4) != round(4.90005, 4)
    t = np.array([0.0, 4.90005, 4.90005, 9.8001, 12.0])
    band = np.array([0, 1, 0, 1, 0])
    y = np.array([0.1, -0.2, 0.05, 0.3, -0.1])
    R = np.full(5, 0.01)
    s = _precompute_static(ObservationData(t, y, band, R, d=2), 1, 0, None)
    dts = np.diff(t)
    assert s["sidx"][0] == 0 and s["sidx"][2] == 0          # first epoch and the same-time pair use identity
    for k in (1, 3, 4):
        assert s["unique_dts"][s["sidx"][k] - 1] == np.round(dts[k - 1], 4)
