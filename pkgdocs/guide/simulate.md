# Simulating light curves

`simulate` draws a light curve from an MCARMA model at the times, bands and
measurement errors of an existing `ObservationData`. The `y_obs` of the
template is ignored.

```python
from mcarma import simulate

sim = simulate(res["theta"], data, p, q, seed=1)
sim.data            # an ObservationData with simulated y_obs
sim.theta_true      # the parameters used
```

The state moves between observation times by its exact transition (the
matrix exponential of \(F\) and the matching noise covariance), so the draw is
exact at any spacing. The first state is drawn from the stationary
distribution (`initial_state="stationary"`). Each simulated value adds a
Gaussian measurement error with the template's variance \(R_k\).

![The g band of the Getting-started quasar, measured (top) and simulated from its MCARMA(2, 0) fit at the same times (bottom)](../img/simulate-draw.png)

The figure shows the g band of the quasar from
[Getting started](../getting-started.md) next to one draw from its fit, with
seed 1. The draw shares the times and error bars, not the path.

## A design of your own

To simulate at times you choose, build a template with any `y_obs`:

```python
import numpy as np
from mcarma import ObservationData

t = np.sort(np.random.default_rng(0).uniform(0, 3000, 400))
band = np.tile([0, 1, 2, 3], 100)
R = np.full(400, 0.01**2)
template = ObservationData(t, np.zeros(400), band, R, d=4)
sim = simulate(theta, template, p=2, q=0, seed=2)
```

`theta` has the layout described in [The estimator](estimator.md#the-parameter-vector).
The easiest way to get a valid one is from a fit. To build one from AR and MA
factors and a covariance, use `mcarma.parametrization.pack_params_jones` and
append the means.

## Fit-recover checks

Simulating from a fit and refitting is the quickest way to see whether a
cadence can resolve a model: fit the simulated light curve with `fit_orders`
and compare the selected order and the timescales with the truth.
