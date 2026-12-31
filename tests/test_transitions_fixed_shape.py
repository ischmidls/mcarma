"""Fixed-shape transition batch (speed option 1, 2026-12-14).

precompute_transitions_jax now sends every unique gap to _lyap_batch in one
zero-padded call of fixed length, then applies the long-gap shortcut. The rule
fixed before writing it: the likelihood equals the old code's to 1e-12
(relative) on random thetas, and one light curve compiles _lyap_batch once.

Run: PYTHONUTF8=1 python -m pytest tests/test_transitions_fixed_shape.py
"""
import os
import sys

import numpy as np
import jax.numpy as jnp
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mcarma.jax_transitions as JT  # noqa: E402
from mcarma.jax_transitions import _lyap_batch  # noqa: E402
from mcarma.penalized import neg_loglik  # noqa: E402
from mcarma.observation import ObservationData  # noqa: E402


def _old_precompute(t_obs, F, G, Sigma,
                                lambda_max_real, P_stationary):
    # Verbatim body of the pre-2026-12-14 version (commit 78db164b).
    n     = F.shape[0]
    n_obs = len(t_obs)
    eps   = 1e-10
    eye   = np.eye(n)
    zero_Q = np.zeros((n, n))

    dts = np.array([float(t_obs[k] - t_obs[k - 1]) for k in range(1, n_obs)])

    nonzero_mask = dts > 0.0
    unique_dts   = np.unique(np.round(dts[nonzero_mask], 4))

    # Large-dt shortcut: Phi → 0, Q → P_stationary
    if lambda_max_real < 0:
        large_mask   = np.exp(lambda_max_real * unique_dts) < eps
        small_unique = unique_dts[~large_mask]
    else:
        large_mask   = np.zeros(len(unique_dts), dtype=bool)
        small_unique = unique_dts

    results = {}

    # ── Batch expm over small unique dts ─────────────────────────────────────
    if len(small_unique) > 0:
        F_j  = jnp.array(F, dtype=jnp.float64)
        P0_j = jnp.array(P_stationary, dtype=jnp.float64)
        Phis_j, Qs_j = _lyap_batch(
            F_j, P0_j, jnp.array(small_unique, dtype=jnp.float64)
        )
        Phis_np = np.array(Phis_j)
        Qs_np   = np.array(Qs_j)

        for i, dt_key in enumerate(small_unique):
            Phi_i = Phis_np[i]
            Q_i   = Qs_np[i]

            # Overflow guard: fall back if expm produced non-finite output
            if not (np.isfinite(Phi_i).all() and np.isfinite(Q_i).all()):
                results[dt_key] = (np.zeros((n, n)), P_stationary.copy())
                continue

            Q_i = 0.5 * (Q_i + Q_i.T)   # symmetrise
            # Clamp tiny negative eigenvalues (mirror of project_pd intent)
            eigvals = np.linalg.eigvalsh(Q_i)
            if eigvals.min() < -1e-10:
                # Full projection only when needed — rare
                from mcarma.parametrization import project_pd
                Q_i = project_pd(Q_i)

            results[dt_key] = (Phi_i, Q_i)

    # ── Large-dt fallback ─────────────────────────────────────────────────────
    for dt_key in unique_dts[large_mask]:
        results[dt_key] = (np.zeros((n, n)), P_stationary.copy())

    # ── Build per-observation arrays ──────────────────────────────────────────
    Phi_arr = [None] * n_obs
    Q_arr   = [None] * n_obs
    for k in range(1, n_obs):
        dt = float(t_obs[k] - t_obs[k - 1])
        if dt == 0.0:
            Phi_arr[k] = eye
            Q_arr[k]   = zero_Q
        else:
            # Look up with np.round (not builtin round): the cache keys are built
            # with np.round(dts, 4) at the top, and np.round vs builtin round
            # disagree on tie values (e.g. 5.93125 -> 5.9312 vs 5.9313), which
            # otherwise raises KeyError for cadences landing on that boundary.
            Phi_arr[k], Q_arr[k] = results[np.round(dt, 4)]

    return Phi_arr, Q_arr

def _data(d, n=300, seed=0):
    rng = np.random.default_rng(seed)
    # Seasonal gaps plus same-time multi-band epochs, as in the real data.
    t = np.sort(np.concatenate([rng.uniform(0, 120, n // 2),
                                rng.uniform(400, 520, n - n // 2)]))
    t = np.round(t, 3)
    if d > 1:
        t[1::4] = t[0::4][:len(t[1::4])]
        t = np.sort(t)
    band = np.arange(n) % d
    y = rng.normal(0, 0.3, n)
    R = np.full(n, 0.02 ** 2)
    return ObservationData(t, y, band, R, d=d)


def _theta(d, p, q, rng):
    n_chol = d * (d + 1) // 2
    ar = rng.uniform(-5, 1, d * p)          # timescales from ~0.4 d to ~150 d
    ma = rng.uniform(-1, 3, d * q)
    chol = np.zeros(n_chol)
    rows, cols = np.tril_indices(d)
    chol[rows == cols] = rng.uniform(-8, -3, d)
    chol[rows != cols] = rng.normal(0, 0.01, int((rows != cols).sum()))
    mu = rng.normal(0, 0.1, d)
    return np.concatenate([ar, ma, chol, mu])


@pytest.mark.parametrize("d,p,q", [(1, 1, 0), (1, 2, 1), (3, 2, 0), (3, 2, 1)])
def test_same_likelihood_as_old_code(monkeypatch, d, p, q):
    data = _data(d)
    rng = np.random.default_rng(10 * d + p + q)
    thetas = [_theta(d, p, q, rng) for _ in range(25)]
    new = [neg_loglik(th, data, p, q) for th in thetas]
    monkeypatch.setattr(JT, "precompute_transitions_jax", _old_precompute)
    old = [neg_loglik(th, data, p, q) for th in thetas]
    new, old = np.array(new), np.array(old)
    assert np.isfinite(new).sum() >= 20
    rel = np.abs(new - old) / np.maximum(np.abs(old), 1.0)
    # 1e-12 until 2026-12-21. Since then p <= 2 takes the closed-form Phi
    # (jax_transitions.phi_companion) while _old_precompute still calls expm;
    # the two agree to ~2e-10 relative in Phi, ~2e-12 in the likelihood here.
    # tests/test_oracle_loglik.py checks both against the exact density.
    assert rel.max() <= 1e-10, rel.max()


def test_one_compile_per_light_curve():
    data = _data(1, n=400, seed=3)
    rng = np.random.default_rng(4)
    before = _lyap_batch._cache_size()
    for _ in range(30):
        neg_loglik(_theta(1, 2, 1, rng), data, 2, 1)
    assert _lyap_batch._cache_size() - before <= 1
