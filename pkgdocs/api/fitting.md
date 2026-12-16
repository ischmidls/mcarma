# Fitting

`fit` is the two-stage estimator the papers report, and `fit_orders` runs it
for the three standard orders and selects one by AICc. The pieces it is built
from (the stage-1 optimizer, stage 2, the warm starts) are on the
[Advanced](advanced.md) page.

::: mcarma.estimate.fit

::: mcarma.estimate.fit_orders

## Model selection

::: mcarma.model_utils.compute_aicc

::: mcarma.model_utils.count_params
