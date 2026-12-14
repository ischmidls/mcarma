"""Guards on mcarma.photometry (magnitude -> flux) and on the unit invariance the
flux fits rely on:

  * Pogson and SDSS asinh conversions invert exactly;
  * the delta-method error uses the analytic df/dm (checked against a finite
    difference), evaluated at m_ref when one is given;
  * an SDSS asinh magnitude of -ln(b)/K (zero flux) maps to zero flux;
  * normalize_bands / rescale_sigma / loglik_offset are consistent: scaling band
    b by s_b and Sigma by S Sigma S shifts the Kalman log-likelihood by exactly
    -sum_b n_b log s_b, so AICc differences do not depend on the flux unit;
  * ObservationData.from_magnitudes sorts by time and records the band scale.

Pure numpy/scipy, no optimizer, no JAX.
Run: PYTHONUTF8=1 python -m pytest tests/test_photometry.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mcarma.photometry import (AB_ZEROPOINT_UJY, SDSS_ASINH_B, flux_to_mag,  # noqa: E402
                               loglik_offset, mag_to_flux, normalize_bands,
                               rescale_sigma)
from mcarma.observation import ObservationData                 # noqa: E402
from mcarma.optimizer_utils import build_state_space           # noqa: E402
from mcarma.kalman import loglik                               # noqa: E402

K = np.log(10.0) / 2.5
NAMES = "ugriz"


def _mags(n=500, seed=0):
    rng = np.random.default_rng(seed)
    band = rng.integers(0, 5, n)
    mag = rng.uniform(17.0, 24.5, n)     # spans the asinh-vs-Pogson crossover in u and z
    err = rng.uniform(0.01, 0.3, n)
    return mag, err, band


def test_pogson_round_trip_and_zero_point():
    mag, _, _ = _mags()
    f = mag_to_flux(mag)
    assert np.allclose(flux_to_mag(f), mag, atol=1e-12, rtol=0)
    assert np.isclose(mag_to_flux(np.array([0.0]))[0], AB_ZEROPOINT_UJY)
    assert np.isclose(mag_to_flux(np.array([23.9]))[0], 1.0, rtol=1e-3)   # 23.9 AB = 1 uJy


def test_asinh_round_trip_and_zero_flux():
    mag, _, band = _mags()
    f = mag_to_flux(mag, system="sdss_asinh", band=band, band_names=NAMES)
    back = flux_to_mag(f, system="sdss_asinh", band=band, band_names=NAMES)
    assert np.allclose(back, mag, atol=1e-10, rtol=0)
    b = np.array([SDSS_ASINH_B[c] for c in NAMES])
    m0 = -np.log(b) / K
    f0 = mag_to_flux(m0, system="sdss_asinh", band=np.arange(5), band_names=NAMES)
    assert np.all(np.abs(f0) < 1e-6 * AB_ZEROPOINT_UJY * b.max() + 1e-9)


def test_asinh_matches_pogson_when_bright():
    """Bright sources: the two systems agree to well under 1e-4 relative."""
    band = np.arange(5)
    mag = np.full(5, 17.0)
    fa = mag_to_flux(mag, system="sdss_asinh", band=band, band_names=NAMES)
    fp = mag_to_flux(mag)
    assert np.all(np.abs(fa / fp - 1) < 1e-4)


@pytest.mark.parametrize("system", ["pogson", "sdss_asinh"])
def test_delta_method_derivative(system):
    mag, err, band = _mags(200, seed=1)
    kw = dict(system=system, band=band, band_names=NAMES)
    _, sf = mag_to_flux(mag, err, **kw)
    h = 1e-6
    num = np.abs(mag_to_flux(mag + h, **kw) - mag_to_flux(mag - h, **kw)) / (2 * h)
    assert np.allclose(sf, num * err, rtol=1e-6)
    # m_ref moves only the derivative, not the flux
    f1, sf1 = mag_to_flux(mag, err, m_ref=mag + 0.5, **kw)
    assert np.allclose(f1, mag_to_flux(mag, **kw))
    if system == "pogson":
        assert np.allclose(sf1, sf * 10 ** (-0.2), rtol=1e-12)


def test_asinh_needs_band_names():
    with pytest.raises(ValueError):
        mag_to_flux(np.array([20.0]), system="sdss_asinh")
    with pytest.raises(ValueError):
        mag_to_flux(np.array([20.0]), system="sdss_asinh", band=[0], band_names="y")
    with pytest.raises(ValueError):
        mag_to_flux(np.array([20.0]), system="vega")


def test_normalize_bands_and_rescale():
    rng = np.random.default_rng(2)
    band = np.repeat(np.arange(3), 40)
    y = np.array([50.0, 80.0, 120.0])[band] * (1 + 0.1 * rng.standard_normal(band.size))
    R = (0.02 * y) ** 2
    yn, Rn, s = normalize_bands(y, R, band)
    for b in range(3):
        assert np.isclose(yn[band == b].mean(), 1.0)
    assert np.allclose(Rn * s[band] ** 2, R)
    Sig = np.array([[1.0, 0.5, 0.2], [0.5, 2.0, 0.3], [0.2, 0.3, 1.5]])
    assert np.allclose(rescale_sigma(Sig, s), np.diag(s) @ Sig @ np.diag(s))
    with pytest.raises(ValueError):
        normalize_bands(-y, R, band)


@pytest.mark.parametrize("pq", [(1, 0), (2, 0), (2, 1)])
def test_loglik_shift_under_band_scaling(pq):
    """ll(S y, S^2 R, S Sigma S, S mu) = ll(y, R, Sigma, mu) - sum_b n_b log s_b."""
    p, q = pq
    d = 3
    rng = np.random.default_rng(3)
    n = 90
    t = np.sort(rng.uniform(0, 600, n))
    band = rng.integers(0, d, n)
    y = rng.standard_normal(n) * 0.1 + 1.0
    R = np.full(n, 0.02 ** 2)
    wn, zeta = 0.05, 0.6
    ar = [[(wn,)] if p == 1 else [(2 * zeta * wn, wn ** 2)] for _ in range(d)]
    ma = [[(8.0,)] if q == 1 else [] for _ in range(d)]
    Sig = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.6], [0.3, 0.6, 1.0]]) * 1e-3
    mu = np.ones((d, 1))

    def ll(yv, Rv, Sv, muv):
        F, G, H, V = build_state_space(ar, ma, Sv, d, p, q)
        obs = ObservationData(t, yv, band, Rv, d)
        return loglik(t, yv, F, G, H, V, obs.C_list, obs.R_list, muv, print_every=0)

    s = np.array([60.0, 85.0, 140.0])
    ll0 = ll(y, R, Sig, mu)
    ll1 = ll(y * s[band], R * s[band] ** 2, rescale_sigma(Sig, s), mu * s[:, None])
    assert np.isclose(ll1, ll0 - loglik_offset(band, s), rtol=0, atol=1e-6 * abs(ll0) + 1e-8)


def test_from_magnitudes_sorts_and_scales():
    mag, err, band = _mags(60, seed=4)
    t = np.random.default_rng(4).uniform(0, 100, 60)
    obs = ObservationData.from_magnitudes(t, mag, err, band, d=5,
                                          system="sdss_asinh", band_names=NAMES)
    assert np.all(np.diff(obs.t_obs) >= 0)
    assert obs.units == "normalized flux" and obs.flux_scale.shape == (5,)
    for b in range(5):
        assert np.isclose(np.mean(obs.y_obs[obs.band == b]), 1.0)
    raw = ObservationData.from_magnitudes(t, mag, err, band, d=5, normalize=False)
    assert raw.units == "uJy" and np.allclose(raw.flux_scale, 1.0)
