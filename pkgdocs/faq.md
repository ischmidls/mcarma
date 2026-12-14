# FAQ

## Should I fit magnitudes or flux?

Flux, if you can. The model is linear and Gaussian, and variability adds in
flux. For sources that vary by a few percent the two give nearly the same
timescales and order, because a small change in magnitude is a rescaled
change in flux. See [Magnitudes or flux](guide/units.md).

## Do I need to subtract the mean or scale my data?

No. `fit` subtracts each band's mean and adds it back. Rescaling a band by a
constant does not change the timescales, the coherence or the AICc
comparison, so the units are your choice. `from_magnitudes` divides each band by
its mean flux by default.

## My bands are not observed at the same times. Is that a problem?

No. Each measurement is one row with its own time and band. The Kalman filter
updates the state with whatever band was measured at that time.

## How many points do I need?

There is no fixed number. Each band's timescales must be well inside the range
the data can see: longer than the typical spacing between points in that band
and a good deal shorter than the total span. Telling the orders apart takes
more data than estimating the slow timescale. Simulate from your fit on your
own cadence ([Simulating](guide/simulate.md)) to check.

## `converged` is False. What now?

No stage-2 attempt reached a point where the gradient is near zero, so `fit`
returned the best point it reached, which is not a maximum of the likelihood. Try another `seed`,
more `n_restarts`, or a lower order. Look at `res["trail"]` to see what each
stage-2 attempt reached. Do not compare its AICc as if it were a maximum.

## Why is the coherence the same at every frequency?

Each band's AR and MA coefficients act on that band alone, so the bands are
linked only through the correlation of their random drivers. The transfer
functions cancel in the coherence and leave \(\rho^2\), the squared driver
correlation. See [Spectra, coherence, timescales](guide/spectra.md#coherence).

## The off-diagonal of `mcarma_psd` gives a different coherence.

`mcarma_psd` returns the real part of the spectral matrix. Its off-diagonal
is the co-spectrum, which leaves out the imaginary (phase) part. Use
`coherence(res["Sigma"])`.

## What time unit are the timescales in?

The unit of `t_obs`. With MJD, days. `mcarma_psd` frequencies are cycles per
that unit.

## `import mcarma` works but `fit` fails on a login node.

`fit` imports JAX for the analytic gradient, and JAX starts a thread pool,
which some login nodes refuse. Run the fit in a job. `import mcarma` alone does
not import JAX.

## What is the difference between `fit` and `fit_penalized`?

`fit` is the two-stage estimator used in the papers: a penalized search for a
starting point, then the ordinary maximum-likelihood fit. `fit_penalized` is
the single-stage penalized optimizer, for setting penalties by hand. Its
defaults are not the papers' estimator. See [The estimator](guide/estimator.md).

## How do I get standard errors?

`mcarma.inference.standard_errors(res["theta"], data, p, q, use_jax=True)`
for a `fit` result. See [Uncertainty](guide/uncertainty.md).

## Can I fit one band?

Yes, with `d=1`. Then MCARMA(p,q) is the single-band CARMA model of Kelly et
al. (2014), and (1,0) is the damped random walk. `examples/one_band_psd.py`
does this.

## How do I cite `mcarma`?

See [Citing](citing.md).
