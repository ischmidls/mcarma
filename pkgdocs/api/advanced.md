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

::: mcarma.penalized.neg_loglik

## Stage 2: the ordinary likelihood

::: mcarma.stage2.finish_mle

::: mcarma.stage2.plain_ll

::: mcarma.stage2.plain_grad_norm

## Warm starts

::: mcarma.model_utils.build_perband_warm_theta

::: mcarma.model_utils.build_higher_order_warm_theta

## Kalman filter

::: mcarma.kalman.loglik

## State space

::: mcarma.statespace.transition_and_noise

::: mcarma.statespace.stationary_cov

::: mcarma.optimizer_utils.unpack_params_jones

::: mcarma.optimizer_utils.pack_params_jones

::: mcarma.optimizer_utils.build_state_space

::: mcarma.parameters.expand_jones_to_coeffs

## Penalties

::: mcarma.priors.sigma_softbox

## JAX objective

::: mcarma.jax_loglik.build_objective

::: mcarma.jax_loglik.make_scipy_objective

::: mcarma.jax_loglik.make_scipy_hessian_hvp
