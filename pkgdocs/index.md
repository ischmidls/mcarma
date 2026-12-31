# mcarma

![mcarma logo](img/logo.png){ width="120" align=right }

The `mcarma` package fits multivariate continuous-time ARMA (MCARMA) models
to light curves observed in several bands at irregular times. Each band has its own
autoregressive and moving-average dynamics, and the bands are linked through
correlated random drivers. From one fit you get each band's variability
timescales, its power spectrum, and how strongly the bands vary together.

The data can have

- irregular sampling and seasonal gaps,
- a different measurement error on every point,
- bands that are not observed at the same times.

<figure markdown="span">
  ![Reconstruction of a Stripe 82 quasar's g band](img/smoothing-reconstruction.png){ width="760" }
  <figcaption>The g band of a Stripe 82 quasar in flux (black points, with
  errors) and its reconstruction from an MCARMA(2, 0) fit to all five bands
  (orange: posterior mean and 1 sd). In the seasonal gaps the mean moves back
  toward the band's mean and the band widens. From
  <a href="guide/smoothing/">Reconstructing a light curve</a>.</figcaption>
</figure>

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
  to finish.
- The [user guide](guide/data.md) explains each step: preparing data,
  magnitudes versus flux, what the estimator does, choosing the order,
  spectra and coherence, uncertainty, simulation and reconstruction.
- The [FAQ](faq.md) covers magnitudes versus flux, convergence, coherence,
  standard errors and running on a cluster.
- The [API reference](api/index.md) lists every function and argument.

## The model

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

The package builds on single-band CARMA (Kelly et al. 2014) and the
multiband damped random walk (Hu and Tak 2020).

!!! note "Citing"
    If you use `mcarma` in published work, please cite the two papers on the
    [Citing](citing.md) page, which also has BibTeX entries.
