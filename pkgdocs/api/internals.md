# Likelihood internals

You do not need these to fit a model. They are documented for anyone extending
the package.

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
