"""Model-order selection: parameter counts and AICc. Moved from mcarma.model_utils in 0.4.0."""

import numpy as np

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["compute_aicc", "count_params"]


# ---------------------------------------------------------------------------
# AICc and parameter count
# ---------------------------------------------------------------------------
def count_params(d: int, p: int, q: int) -> int:
    """
    Number of free parameters of a d-band MCARMA(p, q) model.

    ``d p + d q + d (d + 1) / 2 + d``: AR, MA, Cholesky of Sigma and means.

    Parameters
    ----------
    d : int
        Number of bands.
    p : int
        AR order.
    q : int
        MA order.

    Returns
    -------
    int
        Parameter count.
    """
    return d * p + d * q + d * (d + 1) // 2 + d


def compute_aicc(log_lik: float, k: int, n_obs: int) -> float:
    """
    Small-sample corrected AIC.

    ``AICc = -2 log_lik + 2 k + 2 k (k + 1) / (n_obs - k - 1)``.

    Parameters
    ----------
    log_lik : float
        Maximized log-likelihood (without any penalty).
    k : int
        Number of free parameters (``count_params``).
    n_obs : int
        Number of observations.

    Returns
    -------
    float
        AICc, or inf when ``n_obs - k - 1 <= 0``.
    """
    denom = n_obs - k - 1
    if denom <= 0:
        return np.inf
    return -2.0 * log_lik + 2.0 * k + 2.0 * k * (k + 1) / denom
