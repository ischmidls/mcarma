"""Magnitudes to fluxes, and the per-band flux scale the fits run on.

MCARMA is a linear Gaussian model, so the scale the data are fitted on matters:
a process that is linear and Gaussian in flux is not linear in magnitude, and a
Gaussian magnitude error is not Gaussian in flux. This module converts survey
magnitudes and their errors to flux densities, and optionally divides each band
by its mean flux so the optimizer sees numbers of order one in every band.

Two magnitude systems are supported.

``"pogson"``
    The usual AB magnitude, ``m = -2.5 log10(f / f0)``, so
    ``f = f0 * 10**(-0.4 m)``. LSST reports these.
``"sdss_asinh"``
    The SDSS "asinh magnitude" (Lupton, Gunn & Szalay 1999),
    ``m = -(2.5 / ln 10) * [asinh((f / f0) / (2 b)) + ln b]``, with a softening
    parameter ``b`` per filter. It equals the Pogson magnitude for bright
    sources and stays finite as the flux goes to zero or below. SDSS photometry,
    including the Stripe 82 light curves of MacLeod et al. (2012), is reported
    in this system. The ``b`` values are the SDSS DR7 ones for u, g, r, i, z.

The flux zero point is ``f0 = 3631 Jy`` and fluxes are returned in microjansky.
The SDSS u and z magnitudes are known to be slightly off the AB scale; that is a
constant factor per band, and it is not applied here.

The flux error is the delta-method error (our step, not taken from the survey
documentation): ``sigma_f = |df/dm| * sigma_m``, with the derivative evaluated at
``m_ref`` when one is given and at ``m`` otherwise. For a Pogson magnitude this is
``sigma_f = 0.4 ln(10) f sigma_m``, about ``0.921 f sigma_m``.

Example
-------
    from mcarma.photometry import mag_to_flux, normalize_bands

    f, sf = mag_to_flux(mag, mag_err, system="sdss_asinh", band=band,
                        band_names="ugriz")
    y, R, scale = normalize_bands(f, sf**2, band, d=5)
    data = ObservationData(t, y, band, R, d=5)
"""
import numpy as np

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = [
    "AB_ZEROPOINT_UJY",
    "flux_to_mag",
    "loglik_offset",
    "mag_to_flux",
    "normalize_bands",
    "rescale_sigma",
    "SDSS_ASINH_B",
]

#: AB flux zero point, in microjansky (3631 Jy).
AB_ZEROPOINT_UJY = 3631.0e6

#: SDSS DR7 asinh softening parameters b, per filter.
SDSS_ASINH_B = {"u": 1.4e-10, "g": 0.9e-10, "r": 1.2e-10,
                "i": 1.8e-10, "z": 7.4e-10}

_K = np.log(10.0) / 2.5     # 0.921..., d ln f / d m for a Pogson magnitude


def _per_obs_b(band, band_names):
    """Softening parameter b at each observation, from its band index."""
    if band is None or band_names is None:
        raise ValueError("system='sdss_asinh' needs band and band_names "
                         "(e.g. band_names='ugriz') to pick b per filter")
    names = list(band_names)
    unknown = [nm for nm in names if nm not in SDSS_ASINH_B]
    if unknown:
        raise ValueError(f"no SDSS asinh softening parameter for band(s) {unknown}; "
                         f"known: {sorted(SDSS_ASINH_B)}")
    b_of = np.array([SDSS_ASINH_B[nm] for nm in names])
    return b_of[np.asarray(band, dtype=int)]


def mag_to_flux(mag, mag_err=None, *, system="pogson", band=None,
                band_names=None, m_ref=None, zeropoint=AB_ZEROPOINT_UJY):
    """Convert magnitudes and magnitude errors to flux densities.

    Parameters
    ----------
    mag : array_like of shape (n,)
        Magnitudes.
    mag_err : array_like of shape (n,), optional
        One-sigma magnitude errors. If omitted, only the flux is returned.
    system : Literal["pogson", "sdss_asinh"]
        Magnitude system of ``mag`` (see the module docstring).
    band : array_like of int, shape (n,), optional
        Band index of each magnitude. Required for ``"sdss_asinh"``.
    band_names : sequence of str, optional
        Filter name of each band index, e.g. ``"ugriz"`` or ``["g", "r", "i"]``
        after dropping u. Required for ``"sdss_asinh"``.
    m_ref : array_like of shape (n,), optional
        Magnitudes at which the derivative ``df/dm`` is evaluated for the error.
        Defaults to ``mag``. Pass a noise-free model magnitude when you have one
        (for example a simulated truth), so the error does not depend on the
        noise draw.
    zeropoint : float
        Flux of a zero-magnitude source, in the output unit. The default is the
        AB zero point in microjansky.

    Returns
    -------
    flux : ndarray of shape (n,)
        Flux density in the unit of ``zeropoint`` (microjansky by default).
    flux_err : ndarray of shape (n,)
        Delta-method flux error ``|df/dm| * mag_err``. Only returned when
        ``mag_err`` is given.
    """
    m = np.asarray(mag, dtype=float)
    mr = m if m_ref is None else np.asarray(m_ref, dtype=float)
    if system == "pogson":
        flux = zeropoint * 10.0 ** (-0.4 * m)
        dfdm = _K * zeropoint * 10.0 ** (-0.4 * mr)
    elif system == "sdss_asinh":
        b = _per_obs_b(band, band_names)
        flux = zeropoint * 2.0 * b * np.sinh(-_K * m - np.log(b))
        dfdm = zeropoint * 2.0 * b * _K * np.cosh(-_K * mr - np.log(b))
    else:
        raise ValueError(f"unknown magnitude system {system!r}; "
                         "use 'pogson' or 'sdss_asinh'")
    if mag_err is None:
        return flux
    return flux, dfdm * np.asarray(mag_err, dtype=float)


def flux_to_mag(flux, *, system="pogson", band=None, band_names=None,
                zeropoint=AB_ZEROPOINT_UJY):
    """
    Convert flux to magnitude, the inverse of ``mag_to_flux`` (no errors).

    Pogson magnitudes are NaN for flux at or below 0; asinh magnitudes are
    defined for any flux.

    Parameters
    ----------
    flux : array_like of shape (n,)
        Fluxes, in the unit of ``zeropoint``.
    system : Literal["pogson", "sdss_asinh"], default "pogson"
        Magnitude system to return.
    band : array_like of int, shape (n,), optional
        Band index of each flux. Required for ``"sdss_asinh"``.
    band_names : sequence of str, optional
        Filter name of each band index, e.g. ``"ugriz"``. Required for
        ``"sdss_asinh"``.
    zeropoint : float
        Flux of a zero-magnitude source. The default is the AB zero point in
        microjansky.

    Returns
    -------
    ndarray of shape (n,)
        Magnitudes.
    """
    x = np.asarray(flux, dtype=float) / zeropoint
    if system == "pogson":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x > 0, -2.5 * np.log10(np.where(x > 0, x, 1.0)), np.nan)
    if system == "sdss_asinh":
        b = _per_obs_b(band, band_names)
        return -(np.arcsinh(x / (2.0 * b)) + np.log(b)) / _K
    raise ValueError(f"unknown magnitude system {system!r}")


def normalize_bands(y, R, band, d=None):
    """Divide each band by its mean, so every band is fitted near 1.

    Parameters
    ----------
    y : array_like of shape (n,)
        Fluxes (or any positive-mean series).
    R : array_like of shape (n,)
        Measurement-error VARIANCES of ``y``.
    band : array_like of int, shape (n,)
        Band index of each observation.
    d : int, optional
        Number of bands; defaults to ``max(band) + 1``.

    Returns
    -------
    y_norm : ndarray of shape (n,)
        ``y / scale[band]``.
    R_norm : ndarray of shape (n,)
        ``R / scale[band]**2``.
    scale : ndarray of shape (d,)
        Mean of ``y`` in each band (NaN for a band with no observations).

    Notes
    -----
    MCARMA's AR and MA polynomials are per band, so dividing band ``b`` by a
    constant ``s_b`` maps one MCARMA model to another with the same AR and MA
    parameters: only the driving covariance and the means change, as
    ``Sigma -> S^-1 Sigma S^-1`` and ``mu -> S^-1 mu`` with ``S = diag(scale)``.
    The log-likelihood shifts by the constant ``sum_b n_b log s_b``. Timescales,
    PSD shapes, coherence and AICc differences between orders are therefore the
    same on either scale. Use `rescale_sigma` to put a fitted covariance back in
    flux units.
    """
    y = np.asarray(y, dtype=float)
    R = np.asarray(R, dtype=float)
    band = np.asarray(band, dtype=int)
    if d is None:
        d = int(band.max()) + 1
    scale = np.full(d, np.nan)
    for b in range(d):
        mask = band == b
        if mask.any():
            scale[b] = float(np.mean(y[mask]))
    if np.any(scale[np.unique(band)] <= 0):
        raise ValueError("a band has non-positive mean flux; cannot normalize")
    s = scale[band]
    return y / s, R / s ** 2, scale


def rescale_sigma(Sigma, scale):
    """
    Driving covariance fitted on normalized data, back in flux units.

    ``Sigma_flux = S Sigma S`` with ``S = diag(scale)``.

    Parameters
    ----------
    Sigma : ndarray of shape (d, d)
        Driving covariance fitted on the normalized data.
    scale : array_like of shape (d,)
        Per-band divisor, the third output of ``normalize_bands``.

    Returns
    -------
    ndarray of shape (d, d)
        Driving covariance in flux units.
    """
    s = np.asarray(scale, dtype=float)
    return np.asarray(Sigma, dtype=float) * np.outer(s, s)


def loglik_offset(band, scale):
    """
    Constant that converts a normalized-scale log-likelihood to flux units.

    ``loglik_flux = loglik_normalized - loglik_offset(band, scale)``, with
    ``loglik_offset = sum_b n_b log(scale_b)``, where ``n_b`` is the number of
    observations in band b.

    Parameters
    ----------
    band : array_like of int, shape (n,)
        Band index of each observation.
    scale : array_like of shape (d,)
        Per-band divisor, the third output of ``normalize_bands``.

    Returns
    -------
    float
        The offset.
    """
    band = np.asarray(band, dtype=int)
    return float(np.sum(np.log(np.asarray(scale, dtype=float)[band])))
