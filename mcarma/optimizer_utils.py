"""Old name kept so code written for 0.3.0 still runs; removed in 1.0.

In 0.4.0 mcarma.optimizer_utils was renamed `mcarma.parametrization` (theta
packing and unpacking, state-space construction). Importing a name from here still
works and gives a FutureWarning.
"""
import importlib as _importlib
import warnings as _warnings

_MOVED = {'unpack_params_jones': 'parametrization', 'pack_params_jones': 'parametrization', 'build_state_space': 'parametrization', 'project_pd': 'parametrization', '_ar_roots_from_factor': 'parametrization', '_ma_roots_from_factor': 'parametrization', 'min_polezero_dist_band': 'parametrization'}


def __getattr__(name):
    if name.startswith("__") or name not in _MOVED:
        raise AttributeError(name)
    new = "mcarma." + _MOVED[name]
    _warnings.warn("mcarma.optimizer_utils was reorganized in 0.4.0; import %s from %s." % (name, new),
                   FutureWarning, stacklevel=2)
    return getattr(_importlib.import_module(new), name)
