# API reference

Every public function, with its arguments, is generated from the docstrings.

| page | modules |
| --- | --- |
| [Fitting](fitting.md) | `mcarma.estimate` (`fit`, `fit_orders`), `mcarma.selection` (`compute_aicc`, `count_params`) |
| [Data and photometry](data.md) | `mcarma.observation`, `mcarma.photometry`, `mcarma.preprocess` |
| [Spectra and reporting](reporting.md) | `mcarma.simulate.mcarma_psd`, `mcarma.reporting`, `mcarma.gic` |
| [Uncertainty](uncertainty.md) | `mcarma.inference`, `mcarma.bootstrap` |
| [Simulation and smoothing](simulation.md) | `mcarma.simulate`, `mcarma.smoother`, `mcarma.plotting` |
| [Advanced](advanced.md) | stage 1 (`mcarma.penalized`, `fit_penalized`, `mcarma.options`, `mcarma.objective`), `mcarma.stage2`, warm starts (`mcarma.initial`), `mcarma.kalman`, `mcarma.statespace`, `mcarma.parameters`, `mcarma.parametrization`, `mcarma.priors`, `mcarma.jax_loglik` |

The names exported by `import mcarma` are `ObservationData`, `fit`,
`fit_orders`, `fit_penalized`, `compute_aicc`, `simulate`, `mcarma_psd`,
`sigma_to_var_corr`, `coherence` and `timescales`.

The public API is what these pages document. Each module's `__all__` lists the
same names, and a test keeps the two in step. Any other function in a module is
internal and can change in a minor release.
