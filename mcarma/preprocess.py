"""Lightweight preprocessing shared by the fit pipeline and the bootstrap.

Kept in the mcarma package (rather than the analysis layer) so that core
routines -- e.g. the parametric bootstrap -- can center simulated data the same
way the fit does.
"""
import numpy as np

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["center_bands"]


def center_bands(t: np.ndarray, y: np.ndarray, band: np.ndarray) -> np.ndarray:
    """
    Subtract each band's sample mean (no trend removal).

    Loops over the bands present in ``band`` (``np.unique``), so it works for
    any number of bands.

    Parameters
    ----------
    t : ndarray of shape (n,)
        Observation times (not used; kept for call compatibility).
    y : ndarray of shape (n,)
        Observed values.
    band : ndarray of int, shape (n,)
        Band index of each observation.

    Returns
    -------
    ndarray of shape (n,)
        ``y`` with each band's mean subtracted.
    """
    y_out = y.copy()
    for b in np.unique(band):
        mask = band == b
        if np.any(mask):
            y_out[mask] -= np.mean(y[mask])
    return y_out
