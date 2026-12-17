"""Old name kept so code written for 0.3.0 still runs; removed in 1.0.

In 0.4.0 mcarma.model_utils was split by job: AICc and parameter counts to
`mcarma.selection`, the warm starts to `mcarma.initial`, the Hessian checks and
diagnostic plots to `mcarma.diagnostics`. Importing a name from here still works
and gives a FutureWarning.
"""
import importlib as _importlib
import warnings as _warnings

_MOVED = {'count_params': 'selection', 'compute_aicc': 'selection', 'build_perband_warm_theta': 'initial', 'build_higher_order_warm_theta': 'initial', '_neg_loglik_wrapper': 'diagnostics', '_hessian_from_bfgs_inv': 'diagnostics', '_hessian_from_numdifftools': 'diagnostics', '_hessian_from_manual_fd': 'diagnostics', 'compute_hessian_eigenvalues': 'diagnostics', 'check_hessian_pd': 'diagnostics', 'kalman_innovations': 'diagnostics', 'make_diagnostic_plots': 'diagnostics'}


def __getattr__(name):
    if name.startswith("__") or name not in _MOVED:
        raise AttributeError(name)
    new = "mcarma." + _MOVED[name]
    _warnings.warn("mcarma.model_utils was reorganized in 0.4.0; import %s from %s." % (name, new),
                   FutureWarning, stacklevel=2)
    return getattr(_importlib.import_module(new), name)
