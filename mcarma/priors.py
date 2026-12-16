"""Canonical prior constructors shared by every MCARMA driver.

Every driver (real data, simulation study, LSST) builds the Sigma soft-box from
here. Separate inline copies once let a factor-of-2 floor bug live in one copy
while the others were fixed; this module is the single source of truth.

Only the pure Sigma soft-box lives here. The AR/MA-band and AR-damping penalties are
independent priors the caller merges into the same ``prior_kwargs`` dict; keeping them
out of ``sigma_softbox`` preserves the exact per-driver merge each currently performs
(and therefore byte-identical numbers -- see tests/test_priors_golden.py)."""
import numpy as np

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["sigma_softbox"]


def sigma_softbox(y, band, d, lam, ceiling_mult, onesided=True, floor_mult=1e-4):
    """
    Per-band soft-box prior on the driving variances, built from the data.

    A one-sided log-normal soft box on the Cholesky log-diagonal
    ``log L_bb^2``, where ``Sigma = L L^T``. For the first band ``L_11^2`` is
    ``Sigma_11``; for band b it is the variance of driver b given drivers
    1, ..., b-1. The floor center is ``2 log(floor_mult sd_b)`` and the
    ceiling center ``2 log(ceiling_mult sd_b)``, where ``sd_b`` is the sample
    standard deviation of band b in ``y`` (with the pooled scatter as a fallback
    for bands with fewer than 2 points). The penalty is flat between them.

    The floor only guards against ``Sigma -> 0``. The driving variance of a slow
    AR process is much smaller than the observed variance, so a high floor
    (the old ``floor_mult = 0.1``) penalizes slow truths.

    Parameters
    ----------
    y : ndarray of shape (n,)
        Centered observations.
    band : ndarray of int, shape (n,)
        Band index of each observation.
    d : int
        Number of bands.
    lam : float
        Strength of the box walls. 0 or less returns an empty dict.
    ceiling_mult : float
        Ceiling of each band's driving standard deviation, in units of ``sd_b``.
    onesided : bool, default True
        Penalize only outside the box. False gives a Gaussian prior centered on
        the floor.
    floor_mult : float, default 1e-4
        Floor of each band's driving standard deviation, in units of ``sd_b``.

    Returns
    -------
    dict
        The ``chol_ridge_lambda``, ``chol_ridge_center``, ``chol_ridge_onesided``
        and ``chol_ridge_center_hi`` keyword arguments of ``fit`` and
        ``build_objective`` (empty when ``lam <= 0``). Merge in the band and
        damping priors yourself.
    """
    if lam <= 0.0:
        return {}
    global_sd = float(np.std(y)) if y.size else 1.0
    center = np.empty(d)
    center_hi = np.empty(d)
    for b in range(d):
        yb = y[band == b]
        sd_b = float(np.std(yb)) if yb.size >= 2 else global_sd
        if not (sd_b > 0.0):
            sd_b = global_sd if global_sd > 0.0 else 1.0
        center[b] = 2.0 * np.log(floor_mult * sd_b)
        center_hi[b] = 2.0 * np.log(ceiling_mult * sd_b)
    pk = dict(chol_ridge_lambda=lam, chol_ridge_center=center,
              chol_ridge_onesided=onesided)
    if onesided and ceiling_mult > 0.0:
        pk["chol_ridge_center_hi"] = center_hi
    return pk
