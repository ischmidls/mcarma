# Advanced: the estimator step by step

You do not need these to fit a model: `mcarma.fit` calls them in order. They are
documented for anyone who wants to run the stages separately, change the
penalties, or extend the package.

## Stage 1: the penalized search

`mcarma.fit_penalized` is `mcarma.penalized.fit`. Before 0.3.0 the module was
called `mcarma.fit`; that name still imports, with a warning, until 1.0.

::: mcarma.estimate.stage1_priors

::: mcarma.penalized.fit
    options:
      heading: fit_penalized

Since 0.4.0 the penalty and search keywords can also be passed grouped, as
`priors=` and `options=`. The plain keywords still work, and both styles give the
same fit.

::: mcarma.options.Priors

::: mcarma.options.OptimizerOptions

::: mcarma.objective.neg_loglik

## Stage 2: the ordinary likelihood

::: mcarma.stage2.finish_mle

::: mcarma.stage2.plain_ll

::: mcarma.stage2.plain_grad_norm

## Warm starts

::: mcarma.initial.build_perband_warm_theta

::: mcarma.initial.build_higher_order_warm_theta

## Kalman filter

::: mcarma.kalman.loglik

## State space

::: mcarma.statespace.transition_and_noise

::: mcarma.statespace.stationary_cov

::: mcarma.parametrization.unpack_params_jones

::: mcarma.parametrization.pack_params_jones

::: mcarma.parametrization.build_state_space

::: mcarma.parameters.expand_jones_to_coeffs

## Penalties

::: mcarma.priors.sigma_softbox

## JAX objective

::: mcarma.jax_loglik.build_objective

::: mcarma.jax_loglik.make_scipy_objective

::: mcarma.jax_loglik.make_scipy_hessian_hvp
