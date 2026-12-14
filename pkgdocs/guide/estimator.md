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
prediction-error decomposition. Between two observation times the state moves
by the matrix exponential of \(F\) over the gap, with the exact process-noise
covariance for that gap (Van Loan's method), so irregular sampling needs no
binning or interpolation. The gradient comes from JAX automatic
differentiation (`use_jax_grad=True`, the default).

## Two stages

`mcarma.fit` maximizes the ordinary likelihood, but a direct search often stops
at a poor point: a band's driver variance collapses toward zero, or an AR or MA
root runs to a timescale the data cannot resolve. So the fit runs in two
stages.

**Stage 1** maximizes a penalized likelihood. It starts from independent
single-band fits and tries `n_restarts` starting points. The penalties are:

- a soft box on each band's driver variance \(\Sigma_{bb}\), from
  \((10^{-4} s_b)^2\) to \((10 s_b)^2\) where \(s_b\) is the band's sample
  standard deviation,
- a prior on each AR and MA root that is flat for timescales between
  \(0.3\,\Delta t_b\) and \(0.2\,T\) (median spacing \(\Delta t_b\) of band
  \(b\), total span \(T\)) and quadratic in log frequency outside,
- a floor on the damping of each AR root,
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
did, `fit` returns the stage-1 point rescored on the ordinary likelihood and
sets `converged` to False. `res["trail"]` lists every stage-2 attempt with its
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
[`fit_penalized`](../api/fitting.md) and then `mcarma.stage2.finish_mle` on its
result.

!!! warning "`fit_penalized` defaults"
    Called with its defaults, `fit_penalized` applies an old, near-hard
    constraint on the AR and MA timescales, kept so older runs reproduce. Pass
    `ar_band_lambda=0.0, ma_band_lambda=0.0` to turn it off.
