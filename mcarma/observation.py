"""The observation container every other module takes as its input.

`ObservationData` holds one multiband light curve in the scalar-observation
form the Kalman filter wants: each epoch carries a single measurement of a
single band, not a d-vector. Bands are therefore observed one at a time and may
be sampled on completely different grids, which is what real surveys give you.

Building it once precomputes the per-epoch band selector and noise matrices, so
the filter does not rebuild them on every likelihood evaluation.

    data = ObservationData(t_obs, y_obs, band, R, d=5)

The class docstring below documents the state layout and the attributes.
"""
import numpy as np

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["ObservationData"]


class ObservationData:
    """
    A multiband light curve, with the per-observation matrices the Kalman filter
    uses.

    Each observation is one band at one time. The state vector is lag-major,
    ``Z = [Z_0 (d), Z_1 (d), ..., Z_{p-1} (d)]``, so band b at lag 0 is state
    index b. The band selector ``C_k`` is a (1, d) row with a 1 at the band of
    observation k; ``kalman.loglik`` multiplies it by H.

    Parameters
    ----------
    t_obs : array_like of float, shape (n,)
        Observation times (e.g. MJD), sorted nondecreasing; a ValueError is
        raised otherwise. Equal times (several bands at one epoch) are fine.
    y_obs : array_like of float, shape (n,)
        Observed values (magnitudes or fluxes, not centered).
    band : array_like of int, shape (n,)
        Band index of each observation, in ``0, ..., d-1``.
    R : array_like of float, shape (n,)
        Measurement-noise variance of each observation (the squared error bar).
    d : int
        Number of bands.

    Attributes
    ----------
    t_obs : ndarray of shape (n,)
        Observation times.
    y_obs : ndarray of shape (n,)
        Observed values.
    band : ndarray of int, shape (n,)
        Band index of each observation.
    d : int
        Number of bands.
    n : int
        Number of observations.
    C_list : list of ndarray
        n band-selector rows, each shape (1, d).
    R_list : list of ndarray
        n measurement-noise variances, each shape (1, 1).
    """

    def __init__(self, t_obs, y_obs, band, R, d):
        # Parameters are documented in the class docstring.
        self.t_obs = np.asarray(t_obs, dtype=float)
        self.y_obs = np.asarray(y_obs, dtype=float)
        self.band  = np.asarray(band,  dtype=int)
        self.d     = d
        self.n     = len(t_obs)
        if np.any(np.diff(self.t_obs) < 0):
            raise ValueError(
                "t_obs must be sorted in time (nondecreasing); sort all four "
                "arrays with np.argsort(t_obs, kind='stable') first")

        self.R_list = [np.array([[r]]) for r in R]

        self.C_list = []
        for b_obs in band:
            C = np.zeros((1, d))
            C[0, b_obs] = 1.0
            self.C_list.append(C)
    @classmethod
    def from_magnitudes(cls, t_obs, mag, mag_err, band, d=None, *,
                        system="pogson", band_names=None, normalize=True,
                        m_ref=None):
        """Build the container from magnitudes, fitting in flux.

        Converts each magnitude and its error to a flux density with
        `mcarma.photometry.mag_to_flux` (delta-method errors) and, by default,
        divides each band by its mean flux. Observations are sorted by time.

        Parameters
        ----------
        t_obs : float ndarray of shape (n,)
            Observation times (any order).
        mag, mag_err : float ndarray of shape (n,)
            Magnitudes and their one-sigma errors.
        band : int ndarray of shape (n,)
            Band index of each observation, values in {0, ..., d-1}.
        d : int, optional
            Number of bands; defaults to ``max(band) + 1``.
        system : Literal["pogson", "sdss_asinh"]
            Magnitude system; SDSS photometry is ``"sdss_asinh"``.
        band_names : sequence of str, optional
            Filter name of each band index (e.g. ``"ugriz"``); needed for
            ``"sdss_asinh"``.
        normalize : bool
            Divide each band by its mean flux (recommended; see
            `mcarma.photometry.normalize_bands`). When False the data are in
            microjansky.
        m_ref : float ndarray of shape (n,), optional
            Magnitudes at which the flux-error derivative is evaluated.

        Returns
        -------
        ObservationData
            With two extra attributes: ``flux_scale``, the (d,) mean flux per
            band in microjansky (all ones when ``normalize`` is False), and
            ``units``, ``"normalized flux"`` or ``"uJy"``.
        """
        from .photometry import mag_to_flux, normalize_bands

        t = np.asarray(t_obs, dtype=float)
        band = np.asarray(band, dtype=int)
        order = np.argsort(t, kind="stable")
        t, band = t[order], band[order]
        mag = np.asarray(mag, dtype=float)[order]
        mag_err = np.asarray(mag_err, dtype=float)[order]
        if m_ref is not None:
            m_ref = np.asarray(m_ref, dtype=float)[order]
        if d is None:
            d = int(band.max()) + 1
        f, sf = mag_to_flux(mag, mag_err, system=system, band=band,
                            band_names=band_names, m_ref=m_ref)
        R = sf ** 2
        if normalize:
            f, R, scale = normalize_bands(f, R, band, d)
            units = "normalized flux"
        else:
            scale = np.ones(d)
            units = "uJy"
        obj = cls(t, f, band, R, d)
        obj.flux_scale = scale
        obj.units = units
        return obj
