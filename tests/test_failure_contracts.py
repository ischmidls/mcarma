"""Every consumer of an objective value must report failure at the failure value (AUDIT.md Q2).

``neg_loglik`` and the JAX objectives return a finite 1e10 (``objective.FAILURE_VALUE``) where the
likelihood cannot be evaluated, and ``make_scipy_objective`` pairs it with a zero gradient. Read as
numbers, that zero gradient certified boundary points as stationary, a BFGS run started there
stopped at once with success=True, and a Hessian taken over it came back zero, so SE 0. Each test
here makes the objective fail (by monkeypatching it) and asserts the consumer says so: NaN, False,
or an exception, never a number that looks like a result.

Run: PYTHONUTF8=1 python -m pytest tests/test_failure_contracts.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mcarma.inference as I  # noqa: E402
import mcarma.jax_loglik as J  # noqa: E402
import mcarma.penalized as P  # noqa: E402
import mcarma.stage2 as S  # noqa: E402
from mcarma.objective import FAILURE_VALUE, is_failure_value, neg_loglik  # noqa: E402
from mcarma.observation import ObservationData  # noqa: E402

PK = dict(ar_band_lambda=0.0, ma_band_lambda=0.0)


def _data(d=2, n=60, seed=0):
    rng = np.random.default_rng(seed)
    t = np.sort(np.round(rng.uniform(0, 200, n), 4))
    band = rng.integers(0, d, n)
    return ObservationData(t, rng.normal(0, 0.3, n), band, np.full(n, 0.03 ** 2), d=d)


def _theta(d=2, p=1, q=0):
    rows, cols = np.tril_indices(d)
    chol = np.where(rows == cols, -4.0, 0.0)
    return np.concatenate([np.log(np.full(d * p, 1 / 50.0)), np.zeros(d * q), chol, np.zeros(d)])


def _always_fails(*args, **kwargs):
    return FAILURE_VALUE


def test_is_failure_value():
    assert is_failure_value(FAILURE_VALUE)
    assert is_failure_value(np.nan) and is_failure_value(np.inf)
    assert is_failure_value(None)
    assert not is_failure_value(123.4) and not is_failure_value(-5e8)


# ---- the stage-2 certificate ---------------------------------------------------------------

def test_grad_norm_is_nan_where_every_value_fails(monkeypatch):
    # The hole left by 38fa5529: all neighbours at 1e10, difference 0, "stationary".
    monkeypatch.setattr(S, "neg_loglik", _always_fails)
    assert np.isnan(S.plain_grad_norm(_theta(), _data(), 1, 0, use_jax=False))


def test_grad_norm_is_nan_where_one_neighbour_fails(monkeypatch):
    th0 = _theta()
    data = _data()

    def fails_off_center(th, *a, **k):
        th = np.asarray(th, float)
        if th[0] != th0[0]:
            return FAILURE_VALUE
        return float(neg_loglik(th, *a, **k))

    monkeypatch.setattr(S, "neg_loglik", fails_off_center)
    assert np.isnan(S.plain_grad_norm(th0, data, 1, 0, use_jax=False))


def test_grad_norm_does_not_read_the_jax_failure_return(monkeypatch):
    # JAX fails (1e10, zeros) and so does numpy: NaN, not 0.
    monkeypatch.setattr(J, "make_scipy_objective",
                        lambda data, p, q, **k: (lambda th, *a: (FAILURE_VALUE,
                                                                 np.zeros(len(th)))))
    monkeypatch.setattr(S, "neg_loglik", _always_fails)
    assert np.isnan(S.plain_grad_norm(_theta(), _data(), 1, 0, use_jax=True))


def test_plain_ll_is_nan_at_the_failure_value(monkeypatch):
    monkeypatch.setattr(S, "neg_loglik", _always_fails)
    assert np.isnan(S.plain_ll(_theta(), _data(), 1, 0))


def test_finish_mle_does_not_converge_where_everything_fails(monkeypatch):
    monkeypatch.setattr(S, "neg_loglik", _always_fails)
    monkeypatch.setattr(P, "neg_loglik", _always_fails)
    out = S.finish_mle(_data(), 1, 0, _theta(), use_jax_grad=False, maxiter=5,
                       attempts=("kalman_local", "nelder_mead"), nm_maxiter=20)
    assert out["converged"] is False
    assert all(not row.get("stationary", False) for row in out["trail"])


# ---- the optimizer wrapper -----------------------------------------------------------------

def test_fit_raises_when_every_restart_ends_at_the_failure_value(monkeypatch):
    # JAX objective that fails everywhere: BFGS stops at x0 with success=True and fun=1e10.
    # fit used to return that x0 as the estimate.
    monkeypatch.setattr(J, "make_scipy_objective",
                        lambda data, p, q, **k: (lambda th, *a: (FAILURE_VALUE,
                                                                 np.zeros(len(th)))))
    with pytest.raises(RuntimeError, match="restarts failed"):
        P.fit(_data(), 1, 0, warm_theta=_theta(), local_only=True, n_restarts=1,
              use_jax_grad=True, maxiter=5, **PK)


# ---- standard errors -----------------------------------------------------------------------

def test_cov_from_zero_hessian_is_nan_not_zero():
    cov, pd = I._cov_from_hessian(np.zeros((3, 3)))
    assert pd is False and np.isnan(np.diag(cov)).all()


def test_cov_from_nonfinite_hessian_is_nan():
    H = np.eye(3)
    H[0, 1] = H[1, 0] = np.nan
    cov, pd = I._cov_from_hessian(H)
    assert pd is False and np.isnan(cov).all()


def test_cov_from_pd_hessian_is_the_inverse():
    H = np.array([[2.0, 0.3], [0.3, 1.0]])
    cov, pd = I._cov_from_hessian(H)
    assert pd is True and np.allclose(cov, np.linalg.inv(H))


def test_cov_with_one_flat_direction_blanks_only_that_coordinate():
    cov, pd = I._cov_from_hessian(np.diag([2.0, 0.0, 4.0]))
    assert pd is False
    assert np.isnan(cov[1, 1]) and np.isclose(cov[0, 0], 0.5) and np.isclose(cov[2, 2], 0.25)


def test_fd_standard_errors_at_the_failure_value(monkeypatch):
    monkeypatch.setattr(I, "neg_loglik", _always_fails)
    cov, pd = I.mle_cov(_theta(), _data(), 1, 0)
    assert pd is False and np.isnan(cov).all()


def test_polished_cov_at_the_failure_value(monkeypatch):
    monkeypatch.setattr(I, "neg_loglik", _always_fails)
    x, cov, pd, gn, backend = I.polished_cov(_theta(), _data(), 1, 0, use_jax=False,
                                             hess_method="fd")
    assert pd is False and np.isnan(cov).all() and np.isnan(gn)
    assert backend.endswith("+failed")


def test_negative_variance_gives_nan_se_not_zero():
    cov = -np.eye(_theta().size)
    assert np.isnan(I.extract_alpha11(_theta(), cov)["log_se"])
