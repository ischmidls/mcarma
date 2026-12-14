# Getting started

This page fits one SDSS Stripe 82 quasar in all five bands, picks the model
order, and reads off its timescales, spectrum and cross-band coherence. The
light curve ships with the repository as `examples/data/1000679`; download it
from GitHub or clone the repository. The whole page runs in a few minutes on a
laptop.

## 1. Load the light curve

Each row of a Stripe 82 file holds an epoch's `(MJD, mag, err)` for u, g, r,
i and z (15 columns), then RA and Dec. Missing points are marked with a
magnitude of -99.99. mcarma wants one row per scalar measurement, so we
flatten the file into four arrays: time, magnitude, error and band index.

```python
import numpy as np

raw = np.loadtxt("examples/data/1000679")
t, mag, err, band = [], [], [], []
for row in raw:
    for b in range(5):
        tb, mb, eb = row[3 * b: 3 * b + 3]
        if mb < 0 or eb <= 0:          # -99.99 sentinel or bad error
            continue
        t.append(tb); mag.append(mb); err.append(eb); band.append(b)
t, mag, err, band = map(np.asarray, (t, mag, err, band))
```

The example scripts do the same with stricter cuts in
`examples/stripe82.py:load_stripe82`.

## 2. Build the data container, in flux

SDSS reports asinh magnitudes ("luptitudes", Lupton, Gunn and Szalay 1999),
so we convert with the SDSS softening parameters and fit in flux. Each band is
divided by its mean flux, which puts all five bands near 1.

```python
from mcarma import ObservationData

data = ObservationData.from_magnitudes(
    t, mag, err, band, system="sdss_asinh", band_names="ugriz")
data.units          # 'normalized flux'
data.flux_scale     # mean flux of each band, microjansky
```

To fit in magnitudes instead, build the container directly with the
measurement variance:

```python
data_mag = ObservationData(t, mag, band, err**2, d=5)
```

[Magnitudes or flux](guide/units.md) explains what changes between the two:
the timescales and the order choice do not depend on a per-band rescaling,
only on the nonlinearity of the conversion.

## 3. Fit the three standard orders

```python
from mcarma import fit_orders

out = fit_orders(data)            # (1,0), (2,0) and (2,1)
out["aicc"]                       # {(1, 0): ..., (2, 0): ..., (2, 1): ...}
out["delta_aicc"]                 # AICc minus the smallest AICc
out["best"]                       # e.g. (2, 0)
out["all_converged"]
```

`fit_orders` calls [`fit`](api/fitting.md) once per order. Each call runs the
two-stage estimator: a penalized search for a good starting point, then the
ordinary maximum-likelihood fit from there. Check `all_converged` before you
trust the comparison: an order whose second stage did not converge reports the
likelihood at its starting point, so its AICc is only an upper bound. See
[Choosing the order](guide/orders.md).

## 4. Read the fit

```python
from mcarma import timescales, coherence

p, q = out["best"]
res = out["fits"][(p, q)]

ts = timescales(res["theta"], data.d, p, q)
ts["tau_ar"]        # (5, p) AR decay timescales in days, slowest first
ts["period_ar"]     # quasi-periods in days (inf for real roots)
ts["tau_ma"]        # (5, q) MA timescales in days

coherence(res["Sigma"])   # (5, 5) squared coherence between bands
```

Times are in days because the input times were MJD. In this model the
coherence between two bands is the same at every frequency, so one number
per pair describes it; see [Spectra, coherence, timescales](guide/spectra.md).

## 5. The power spectrum

```python
from mcarma import mcarma_psd

freqs = np.logspace(-3.5, -0.7, 400)        # cycles per day
psd = mcarma_psd(res["F"], res["G"], res["H"], res["Sigma"], freqs)
psd[:, 2, 2]                                # the r band's spectrum
```

The diagonal `psd[:, b, b]` is band `b`'s power spectrum, in the units of the
data squared per (cycle/day). For normalized flux that is the fractional
variance per unit frequency.

## Next

- `examples/sdss_stripe82_demo.py` runs the same steps in magnitudes and draws
  the light curve and the selected model's spectra.
- [Uncertainty](guide/uncertainty.md) adds standard errors.
- [Running many fits](guide/cluster.md) covers batches of objects.
