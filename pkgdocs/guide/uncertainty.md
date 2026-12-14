# Uncertainty

The package has three ways to get standard errors for a fit. All three are for
the ordinary likelihood at the stage-2 point.

## From the curvature (fast)

```python
from mcarma.inference import standard_errors

se = standard_errors(res["theta"], data, p, q, use_jax=True)
cov = se["cov"]                     # covariance of theta
sd = np.sqrt(np.diag(cov))
se["pd"]                            # was the Hessian positive definite?
```

This polishes `theta` to a stationary point of the ordinary likelihood, takes
the Hessian there (exactly, with JAX, when `use_jax=True`) and inverts it. The
result is the usual inverse observed information.

By default the Hessian is of the ordinary likelihood, the one `fit`
maximizes in stage 2. For a
single-stage `fit_penalized` fit, pass the penalty arguments that fit used as
`prior_kwargs` (`{}` for its defaults). For a fit with trends, pass the same
`slopes=` you gave `fit`; they are not read from `res`.

The covariance is for `theta`, which stores the AR and MA factors and the
Cholesky diagonal on the log scale. For the driver variances and correlations,
`mcarma.reporting.propagate_sigma_se` applies the delta method to the
Cholesky block.

When `se["pd"]` is False the Hessian has a negative or zero eigenvalue, and
`cov` is computed with a pseudo-inverse. This happens most often when a
driver variance sits near zero. The standard errors of the coordinates in
that direction are then unreliable.

## Parametric bootstrap

```python
from mcarma.bootstrap import parametric_bootstrap_se

bs = parametric_bootstrap_se(res["theta"], data, p, q, n_boot=50)
bs["theta_se"]        # standard deviation of the refits, per parameter
bs["theta_bc"]        # bias-corrected estimate, 2 * theta - mean of refits
```

This simulates `n_boot` light curves from the fitted model at the same times,
bands and measurement errors, refits each, and reports the spread of the
refits. It costs `n_boot` fits. The bias-corrected estimate is useful for the
MA coefficient, whose maximum-likelihood estimate is biased toward zero in
short series (Cox and Snell 1968; Cordeiro and Klein 1994).

## Subsampling

```python
from mcarma.bootstrap import subsampling_se
sub = subsampling_se(res["theta"], data, p, q, n_sub=40)
```

This refits on `n_sub` random subsets of \(m = n^{2/3}\) measurements, drawn
without replacement within each band, and rescales the spread of the refits
by \(\sqrt{m/n}\) (Politis, Romano and Wolf 1999). It does not assume the model
is right.

!!! note "Refits in both functions"
    By default both functions refit each replicate with `fit`, the same
    two-stage estimator, with one stage-1 restart. Passing a dict as `prior`
    refits with the single-stage `fit_penalized` under those penalty arguments
    instead, which is how the paper's real-data bootstrap ran. They default to
    `maxiter=300`, and they return None when fewer than two refits succeed.

!!! warning "Changed in 0.3.0"
    Before 0.3.0, leaving out `prior_kwargs` (in `standard_errors`) or `prior`
    (in the bootstrap functions) meant `fit_penalized`'s default objective,
    which includes the old timescale constraint. Pass `{}` to get that
    behavior back.
