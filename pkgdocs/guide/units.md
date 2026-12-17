# Magnitudes or flux

MCARMA is a linear Gaussian model: the process is a linear stochastic
differential equation and the measurement errors are Gaussian. A process that
is linear in flux is not linear in magnitude, and a Gaussian error in
magnitude is not Gaussian in flux. So the scale you fit on is a modeling
choice. The physical picture (a variable source adding to a mean flux) points
to flux.

## Converting

```python
from mcarma import ObservationData

data = ObservationData.from_magnitudes(
    t, mag, mag_err, band,
    system="sdss_asinh",       # or "pogson"
    band_names="ugriz",        # the filter of each band index
    normalize=True)            # divide each band by its mean flux
```

Two magnitude systems are supported:

`"pogson"`
:   The usual AB magnitude, \(m = -2.5\log_{10}(f/f_0)\). LSST and most
    modern surveys report these.

`"sdss_asinh"`
:   The SDSS asinh magnitude (Lupton, Gunn and Szalay 1999),
    \(m = -\frac{2.5}{\ln 10}\left[\operatorname{asinh}\!\left(\frac{f/f_0}{2b}\right) + \ln b\right]\),
    with a softening parameter \(b\) per filter (SDSS DR7: u 1.4, g 0.9,
    r 1.2, i 1.8, z 7.4, all \(\times 10^{-10}\)). It matches the Pogson
    magnitude for bright sources and stays finite near zero flux. SDSS
    photometry, including the Stripe 82 light curves, is in this system.

Here \(f\) is the flux density and \(f_0 = 3631\) Jy is the AB zero point.
Fluxes come out in microjansky.

The flux error is the delta-method error, \(\sigma_f = |df/dm|\,\sigma_m\).
For a Pogson magnitude that is \(\sigma_f = 0.921\, f\, \sigma_m\). This is our
choice, and it is accurate when \(\sigma_m\) is small. If the magnitude error
is Gaussian, the flux error is lognormal, with skewness about 0.28 at
\(\sigma_m = 0.1\) mag (our calculation). If you know the noise-free magnitude
(for example in a simulation), pass it as `m_ref` so the error does not depend
on the noise draw.

The lower-level functions are in [`mcarma.photometry`](../api/data.md):
`mag_to_flux`, `flux_to_mag`, `normalize_bands`, `rescale_sigma` and
`loglik_offset`.

## Why normalize

Fluxes differ by large factors between bands and between surveys. Dividing
each band \(b\) by its mean flux \(s_b\) puts every band near 1, which keeps the
optimizer's starting scale the same for every object. It does not change the
answer. Dividing band \(b\) by a constant maps one MCARMA model to another with
the same AR and MA coefficients:

- the driver covariance becomes \(S^{-1}\Sigma S^{-1}\) with \(S = \operatorname{diag}(s_1,\dots,s_d)\),
- the means become \(S^{-1}\mu\),
- the log-likelihood shifts by the constant \(\sum_b n_b \log s_b\), where
  \(n_b\) is the number of points in band \(b\).

So the timescales, the shape of each spectrum, the coherence, and AICc
differences between orders are the same in microjansky and in normalized flux.
`data.flux_scale` holds \(s_b\); to report the driver covariance in microjansky
use

```python
from mcarma.photometry import rescale_sigma
Sigma_uJy = rescale_sigma(res["Sigma"], data.flux_scale)
```

`fit(..., standardize=True)` does a similar thing inside the fit: it divides
each centered band by its standard deviation, fits, and maps the estimate back
to the units of `data` (`res["scale"]` holds the divisors). Stage 2 maximizes
the ordinary likelihood, whose optimum does not depend on these units, but
stage 1's diagonal loading adds the same amount to every band's variance and so
does depend on them. Standardizing makes stage 1 behave the same whatever the
units. It is off by default, which is how the papers' fits ran.

## What does change between magnitudes and flux

Only the nonlinearity of \(m \mapsto f\). For a source whose flux varies by a
few percent, \(\Delta m \approx -1.086\,\Delta f/f\), so magnitude and
normalized flux are nearly a rescaling of each other and the fits should
agree. Large-amplitude variability or faint, noisy points are where the two
can differ.

The quasar in [Getting started](../getting-started.md) varies by tens of
percent (its g flux runs from about 0.6 to 1.35 times the mean). Fitted in
each unit, both select MCARMA(2, 0). The slowest AR timescale per band
agrees to within 15% between units for (1, 0), and for (2, 1) except in z.
For the selected (2, 0) fit it differs by a factor of 2 to 4 in g, r, i
and z.

![Slowest AR timescale per band, fitted in flux and in magnitudes, for each order](../img/units-timescales.png)
