# The estimator

## The model

Each band \(b\) is a continuous-time ARMA process of order \((p, q)\) driven by
its own random input. The inputs of different bands are correlated, which is
what links the bands. In state-space form, with a latent state \(Z(t)\) of
dimension \(dp\),

\[
dZ(t) = F\,Z(t)\,dt + G\,dB(t), \qquad \operatorname{Cov}\{dB(t)\} = \Sigma\,dt,
\]
\[
Y_k = \mu_{b_k} + (H Z(t_k))_{b_k} + \varepsilon_k, \qquad \varepsilon_k \sim N(0, R_k).
\]

| symbol | size | what it is | fitted? |
| --- | --- | --- | --- |
| \(Y_k\) | scalar | the \(k\)-th measurement, in band \(b_k\) at time \(t_k\) | data |
| \(R_k\) | scalar | its measurement-error variance | known |
| \(F\) | \(dp \times dp\) | the AR coefficients of every band, in companion form | yes |
| \(H\) | \(d \times dp\) | the MA coefficients of every band | yes |
| \(G\) | \(dp \times d\) | fixed: feeds the drivers into the state | no |
| \(\Sigma\) | \(d \times d\) | covariance of the drivers \(B(t)\), a \(d\)-dimensional Brownian motion | yes |
| \(\mu\) | \(d\) | band means | yes |

Both papers write the driver covariance as \(V = D_\sigma R D_\sigma\), with
\(D_\sigma\) the diagonal of per-band SDs and \(R\) the correlation matrix; the
code and these pages call it `Sigma` (\(\Sigma\)). The \(R_k\) in the table
above is a measurement-error variance, a different quantity from the papers' \(R\).

Band \(b\)'s AR polynomial is \(a_b(s) = s^p + \alpha_{b,1}s^{p-1} + \dots + \alpha_{b,p}\)
and its MA polynomial is \(m_b(s) = 1 + \beta_{b,1}s + \dots + \beta_{b,q}s^q\).
The AR and MA coefficient matrices are diagonal across bands, so the bands
interact only through \(\Sigma\).

MCARMA(1,0) is the multivariate damped random walk. Each band then has one
timescale \(\tau_b = 1/\alpha_{b,1}\).

## The parameter vector

`res["theta"]` stacks, in order,

```
[ AR factors (d*p) | MA factors (d*q) | Cholesky of Sigma (d(d+1)/2) | mu (d) ]
```

The AR and MA polynomials are stored as products of linear and quadratic
factors (the Jones parameterization), with each factor coefficient on the log
scale, so every root has a negative real part and the process is stationary.
The Cholesky block stores the log of each squared diagonal entry. You rarely
need to read `theta` directly: [`timescales`](../api/reporting.md) turns it
into roots and timescales, and `res["Sigma"]`, `res["mu"]`, `res["F"]`,
`res["H"]` are returned ready to use. The number of fitted parameters is
\(k = dp + dq + d(d+1)/2 + d\).

## The likelihood

The log-likelihood is computed exactly by the Kalman filter's
prediction-error decomposition. Across a gap \(\Delta t\) between two
observations the state moves by \(\Phi = e^{F\Delta t}\) and picks up the
process-noise covariance

\[
Q(\Delta t) = \int_0^{\Delta t} e^{Fs} G\Sigma G^\top e^{F^\top s}\,ds
= P_0 - \Phi P_0 \Phi^\top,
\]

where \(P_0\) is the stationary covariance of the state, the solution of
\(FP_0 + P_0F^\top + G\Sigma G^\top = 0\). So irregular sampling needs no
binning or interpolation. The gradient comes from JAX automatic
differentiation (`use_jax_grad=True`, the default).

## Two stages

`mcarma.fit` maximizes the ordinary likelihood, but a direct search often stops
at a poor point: a band's driver variance collapses toward zero, or an AR or MA
root runs to a timescale the data cannot resolve. So the fit runs in two
stages.

**Stage 1** maximizes a penalized likelihood. It starts from independent
single-band fits and tries `n_restarts` starting points. Each penalty is zero
inside a range and equals \(\tfrac{\lambda}{2}x^2\) outside it, where \(x\)
is the distance to the range on the log scale and \(\lambda\) is the weight
given below. The penalties are:

- a soft box on the driver variances. With \(\Sigma = LL^\top\) (Cholesky),
  the range for each \(L_{bb}^2\) is \((10^{-4} s_b)^2\) to
  \((10 s_b)^2\), where \(s_b\) is band \(b\)'s sample standard deviation
  (weight 10). \(L_{11}^2\) is \(\Sigma_{11}\); for a later band
  \(L_{bb}^2\) is the variance of its driver given the drivers of the bands
  before it.
- a prior on the modulus of each AR and MA root (one over its timescale),
  with range \(0.7\,\Delta t\) to \(0.2\,T\) for the timescale
  (weight 1000). Here \(T\) is the total time span and \(\Delta t\) is the
  largest of the bands' median spacings between observations, one value for
  all bands.
- a penalty on each AR root \(r\) whose decay time
  \(1/|\operatorname{Re} r|\) is longer than \(0.2\,T\) (weight 1000).
- diagonal loading: \(\Sigma\) is replaced by
  \(\Sigma + 0.05\,(\operatorname{tr}\Sigma/d)\,I\) inside the likelihood.

**Stage 2** starts at the stage-1 point and maximizes the ordinary likelihood
with no penalty and no loading. It tries a sequence of optimizers and accepts
the first point that is (a) at least as good as the start and (b) stationary:
the gradient's largest entry is at most \(10^{-4}\max(1, |\ell|)\), where
\(\ell\) is the log-likelihood.

Everything `fit` reports comes from stage 2: `theta`, `Sigma`, `loglik`,
`aicc`. The penalties only decide where stage 2 starts.

`res["converged"]` is True when stage 2 met both conditions. When no attempt
did, `fit` returns the best point it reached (the stage-1 point or an
attempt's end point, whichever has the higher ordinary likelihood) and sets
`converged` to False. `res["trail"]` lists every stage-2 attempt with its
log-likelihood and gradient norm.

## Settings you might change

| argument | default | effect |
| --- | --- | --- |
| `seed` | 0 | seeds both stages; change it to check that a fit is reproducible |
| `n_restarts` | 6 | stage-1 starting points for the joint fit |
| `n_restarts_perband` | 4 | starting points for each single-band warm-start fit |
| `maxiter` | 1000 | iteration cap per optimizer call |
| `use_jax_grad` | True | analytic gradient; False uses finite differences (slow) |
| `warm` | True | start stage 1 from single-band fits |
| `slopes` | None | fixed per-band linear trends, see [Your data](data.md) |

The stage-1 penalty weights are fixed in `mcarma.estimate` and are the ones the
papers used. To set penalties yourself, call
[`fit_penalized`](../api/advanced.md) and then `mcarma.stage2.finish_mle` on its
result.

!!! warning "`fit_penalized` defaults"
    Called with its defaults, `fit_penalized` applies an old, near-hard
    constraint on the AR and MA timescales, kept so older runs reproduce. Pass
    `ar_band_lambda=0.0, ma_band_lambda=0.0` to turn it off.
