# API reference

Every public function, with its arguments, is generated from the docstrings.

| page | modules |
| --- | --- |
| [Fitting](fitting.md) | `mcarma.estimate` (`fit`, `fit_orders`), `mcarma.fit` (`fit_penalized`), `mcarma.stage2`, `mcarma.model_utils` |
| [Data and photometry](data.md) | `mcarma.observation`, `mcarma.photometry`, `mcarma.preprocess` |
| [Spectra and reporting](reporting.md) | `mcarma.simulate.mcarma_psd`, `mcarma.reporting`, `mcarma.gic` |
| [Uncertainty](uncertainty.md) | `mcarma.inference`, `mcarma.bootstrap` |
| [Simulation and smoothing](simulation.md) | `mcarma.simulate`, `mcarma.smoother`, `mcarma.rts` |
| [Likelihood internals](internals.md) | `mcarma.kalman`, `mcarma.statespace`, `mcarma.parameters`, `mcarma.optimizer_utils`, `mcarma.priors`, `mcarma.jax_loglik` |

The names exported by `import mcarma` are `ObservationData`, `fit`,
`fit_orders`, `fit_penalized`, `compute_aicc`, `simulate`, `mcarma_psd`,
`sigma_to_var_corr`, `coherence` and `timescales`.
