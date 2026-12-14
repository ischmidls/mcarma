# Your data

The `mcarma` package works on a list of scalar measurements. Each one has
four numbers:

| array | shape | meaning |
| --- | --- | --- |
| `t_obs` | (n,) | observation time, in any unit (the papers use days, MJD) |
| `y_obs` | (n,) | the measurement: a magnitude, a flux, or a normalized flux |
| `band` | (n,) int | which band it was taken in, an integer from 0 to d-1 |
| `R` | (n,) | the measurement-error **variance** (error squared) |

A light curve in five bands with 60 epochs each is 300 rows, not a 60 by 5
table. Bands do not have to be observed at the same times, and a band can
have more points than another. Two measurements at the same time (in
different bands) are allowed.

## Building the container

```python
from mcarma import ObservationData

data = ObservationData(t_obs=t, y_obs=y, band=band, R=err**2, d=5)
```

Sort the rows by time first; the constructor raises a `ValueError` if the
times decrease anywhere.
`ObservationData.from_magnitudes` sorts for you and converts to flux on the way
([Magnitudes or flux](units.md)).

`data.n` is the number of measurements, `data.d` the number of bands.

## What `fit` does to your values

`fit` subtracts each band's mean before fitting and adds it back at the end,
so pass the raw values: magnitudes, microjansky or normalized flux. The fitted
band means come back in `res["mu"]` on the scale of `y_obs`.

## Cleaning

The package does not filter anything. Before fitting, drop:

- survey sentinel values (SDSS uses -99.99 for a missing magnitude),
- points with zero, negative or sentinel errors,
- points you would not trust for other reasons (flagged photometry).

The example loader `examples/stripe82.py:load_stripe82` shows the cuts the
papers used for Stripe 82.

## Trends

A known linear trend in time can be put inside the likelihood with
`fit(..., slopes=s)`, where `s` has one slope per band in data units per time
unit. The slopes are held fixed, not estimated with the other parameters, so
estimate them beforehand if you need them.
