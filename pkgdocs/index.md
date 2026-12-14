# mcarma

mcarma fits multivariate continuous-time ARMA (MCARMA) models to light curves
observed in several bands at irregular times. Each band has its own
autoregressive and moving-average dynamics, and the bands are linked through
correlated random drivers. From one fit you get each band's variability
timescales, its power spectrum, and how strongly the bands vary together.

It handles what real survey data look like:

- irregular sampling and seasonal gaps,
- a different measurement error on every point,
- bands that are not observed at the same times.

```python
from mcarma import ObservationData, fit_orders, timescales

data = ObservationData.from_magnitudes(t, mag, mag_err, band,
                                       system="sdss_asinh", band_names="ugriz")
out = fit_orders(data)                 # fits (1,0), (2,0) and (2,1)
p, q = out["best"]                     # the order with the lowest AICc
res = out["fits"][(p, q)]
timescales(res["theta"], data.d, p, q)["tau_ar"]   # days, one row per band
```

## Where to go next

- [Install](install.md) the package.
- [Getting started](getting-started.md) fits one Stripe 82 quasar from start
  to finish in about five minutes.
- The [user guide](guide/data.md) explains each step: preparing data,
  magnitudes versus flux, what the estimator does, choosing the order,
  spectra and coherence, uncertainty, simulation and reconstruction.
- The [FAQ](faq.md) answers the questions people ask first.
- The [API reference](api/index.md) lists every function and argument.

## The model in one line

For \(d\) bands, a latent state \(Z(t)\) follows the linear stochastic
differential equation

\[
dZ(t) = F\,Z(t)\,dt + G\,dB(t), \qquad \operatorname{Cov}\{dB(t)\} = \Sigma\,dt,
\]

and the \(k\)-th observation, taken in band \(b_k\) at time \(t_k\), is

\[
Y_k = \mu_{b_k} + (H Z(t_k))_{b_k} + \varepsilon_k, \qquad \varepsilon_k \sim N(0, R_k).
\]

\(F\) holds the autoregressive (AR) coefficients of every band, \(H\) the
moving-average (MA) coefficients, \(\Sigma\) (a \(d\times d\) covariance) the
variances and correlations of the bands' random drivers, \(\mu\) the band
means, and \(R_k\) the known measurement variance of observation \(k\). The
[estimator page](guide/estimator.md) defines each piece.

mcarma builds on single-band CARMA (Kelly et al. 2014) and the multiband damped
random walk (Hu et al. 2020). See [Citing](citing.md).
