"""Checks for the reader-facing helpers: timescales() and coherence()."""
import numpy as np

from mcarma import coherence, mcarma_psd, timescales
from mcarma.optimizer_utils import build_state_space, pack_params_jones

V = np.array([[1.0, 0.9, 0.5],
              [0.9, 2.0, 0.8],
              [0.5, 0.8, 1.5]])


def _theta(ar, ma, d=3):
    return np.concatenate([pack_params_jones(ar, ma, V), np.zeros(d)])


def test_timescales_first_order():
    ar = [[(1 / 30.0,)], [(1 / 100.0,)], [(1 / 300.0,)]]
    out = timescales(_theta(ar, [[], [], []]), 3, 1, 0)
    np.testing.assert_allclose(out["tau_ar"][:, 0], [30, 100, 300], rtol=1e-10)
    assert out["ma_roots"].shape == (3, 0)


def test_timescales_second_order_with_ma_zero():
    # real roots -1/150 and -1/2: s^2 + (1/150 + 1/2) s + 1/300
    slow, fast = 1 / 150.0, 1 / 2.0
    ar = [[(slow + fast, slow * fast)]] * 3
    ma = [[(4.0,)], [(9.0,)], [(60.0,)]]
    out = timescales(_theta(ar, ma), 3, 2, 1)
    np.testing.assert_allclose(out["tau_ar"], [[150, 2]] * 3, rtol=1e-8)
    assert np.all(np.isinf(out["period_ar"]))
    # MA polynomial 1 + m s has its zero at -1/m, timescale m
    np.testing.assert_allclose(out["tau_ma"][:, 0], [4, 9, 60], rtol=1e-10)


def test_timescales_vanished_ma_term():
    # Real (2,1) fits can drive an MA coefficient to 0 (log-coefficient far
    # negative). np.roots then dropped or overflowed the zero; it must come
    # back at infinity with timescale 0, and a tiny one with timescale m.
    slow, fast = 1 / 150.0, 1 / 2.0
    ar = [[(slow + fast, slow * fast)]] * 3
    ma = [[(4.0,)], [(9.0,)], [(60.0,)]]
    th = _theta(ar, ma)
    i0 = 3 * 2                          # first MA entry follows d*p AR entries
    np.testing.assert_allclose(np.exp(th[i0:i0 + 3]), [4, 9, 60])  # log-stored
    th[i0] = -1e4                       # exp underflows to exactly 0
    th[i0 + 1] = np.log(1e-300)         # tiny but nonzero
    out = timescales(th, 3, 2, 1)
    assert out["tau_ma"][0, 0] == 0.0 and np.isinf(out["ma_roots"][0, 0].real)
    np.testing.assert_allclose(out["tau_ma"][1:, 0], [1e-300, 60], rtol=1e-10)
    np.testing.assert_allclose(out["tau_ar"], [[150, 2]] * 3, rtol=1e-8)


def test_timescales_complex_pair_period():
    zeta, wn = 0.15, 2 * np.pi / 143.0
    ar = [[(2 * zeta * wn, wn ** 2)]] * 3
    out = timescales(_theta(ar, [[], [], []]), 3, 2, 0)
    np.testing.assert_allclose(out["tau_ar"][:, 0], 1 / (zeta * wn), rtol=1e-8)
    np.testing.assert_allclose(out["period_ar"][:, 0],
                               2 * np.pi / (wn * np.sqrt(1 - zeta ** 2)), rtol=1e-8)


def test_coherence_matches_psd_and_is_flat_in_frequency():
    ar = [[(0.6, 0.01)], [(0.3, 0.02)], [(0.9, 0.005)]]
    ma = [[(4.0,)], [(9.0,)], [(60.0,)]]
    theta = _theta(ar, ma)
    from mcarma.optimizer_utils import unpack_params_jones
    a, m, Vu = unpack_params_jones(theta[:-3], 3, 2, 1)
    F, G, H, S = build_state_space(a, m, Vu, 3, 2, 1)
    freqs = np.logspace(-3, -0.5, 7)
    expected = coherence(S)
    # mcarma_psd keeps only the real part (the co-spectrum off the diagonal),
    # so build the complex spectral matrix here.
    for f in freqs:
        P = P0(F, G, H, S, f)
        g2 = np.abs(P) ** 2 / np.outer(np.diag(P).real, np.diag(P).real)
        np.testing.assert_allclose(g2, expected, rtol=1e-8)
    # and its diagonal is the marginal PSD
    Pm = mcarma_psd(F, G, H, S, freqs[:1])[0]
    np.testing.assert_allclose(np.diag(Pm), np.diag(P0(F, G, H, S, freqs[0])).real
                               / (2 * np.pi), rtol=1e-8)
    np.testing.assert_allclose(np.diag(expected), 1.0)


def P0(F, G, H, S, f):
    """Complex spectral matrix times 2 pi, at frequency f in cycles per unit time."""
    T = H @ np.linalg.inv(2j * np.pi * f * np.eye(F.shape[0]) - F) @ G
    return T @ S @ T.conj().T
