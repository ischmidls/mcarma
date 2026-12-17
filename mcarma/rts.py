"""Old name of the reconstruction and figure helpers, kept so 0.3.0 code still runs.

In 0.4.0 `reconstruct_band` moved to `mcarma.smoother` and the plot helpers to
`mcarma.plotting` (which no longer needs JAX). Importing a name from here still
works and gives a FutureWarning. This module will be removed in 1.0.
"""
import importlib as _importlib
import warnings as _warnings

_MOVED = {"reconstruct_band": "smoother", "plot_order_panels": "plotting",
          "plot_order_grid": "plotting", "_BAND_COLOR": "plotting",
          "_MEAN_COLOR": "plotting", "_OBS_MFC": "plotting",
          "_DEFAULT_SIZES": "plotting", "_sizes": "plotting", "smooth": "smoother"}


def __getattr__(name):
    if name not in _MOVED:
        raise AttributeError(name)
    new = "mcarma." + _MOVED[name]
    _warnings.warn("mcarma.rts was split in 0.4.0; import %s from %s." % (name, new),
                   FutureWarning, stacklevel=2)
    return getattr(_importlib.import_module(new), name)
