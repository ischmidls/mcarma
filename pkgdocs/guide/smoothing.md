# Reconstructing a light curve

For a fitted model, the Rauch-Tung-Striebel (RTS) smoother gives the
posterior mean and standard deviation of each band at any time, using every
measurement in every band. A gap in one band is filled in part from the other
bands, more so the higher their coherence with it.

```python
import numpy as np
from mcarma.rts import reconstruct_band     # imports JAX

R = np.array([r[0, 0] for r in data.R_list])
grid = np.linspace(data.t_obs.min(), data.t_obs.max(), 2000)

rec = reconstruct_band(data.t_obs, data.y_obs, data.band, R,
                       res["F"], res["G"], res["H"], res["Sigma"],
                       ref_band=2, t_eval=grid, mu=res["mu"])
rec["yhat"]       # posterior mean of band 2 on the grid
rec["std"]        # posterior standard deviation
rec["t_obs"], rec["y_obs"]   # band 2's own measurements, for plotting
```

Pass `mu=res["mu"]` when `y_obs` is not centered, which is the usual case.
The grid can extend past the data, which gives a forecast whose standard
deviation grows toward the band's stationary standard deviation.

`mcarma.smoother.smooth` is the general function underneath. It returns the
smoothed mean and standard deviation at every observation time, the smoothed
residuals `y_obs - yhat_smooth` for model checking, and the smoothed mean and
standard deviation at any evaluation times and bands you pass. `mcarma.rts.plot_order_panels` and
`plot_order_grid` draw reconstruction figures (they need the `plots` extra).

These modules import JAX at load time. See [Install](../install.md#jax-and-clusters).
