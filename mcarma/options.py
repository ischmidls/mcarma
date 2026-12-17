"""Grouped settings for the stage-1 optimizer `mcarma.fit_penalized`.

`fit_penalized` takes about forty keyword arguments. Most of them are either a
penalty (a prior term added to the negative log-likelihood) or a setting of the
search (restarts, local optimizer, swarm). `Priors` and `OptimizerOptions` group
them, so a setting can be built once and passed to many fits:

    from mcarma import fit_penalized, Priors, OptimizerOptions
    pri = Priors(chol_ridge_lambda=1.0, ar_band_lambda=0.0, ma_band_lambda=0.0)
    opt = OptimizerOptions(n_restarts=8, use_jax_grad=True)
    res = fit_penalized(data, 2, 1, priors=pri, options=opt)

Each field has the same name, meaning and default as the keyword of
`fit_penalized` (see its docstring), and passing the dataclass is the same as
passing those keywords: the two call styles give identical fits
(tests/test_options.py). The plain keywords keep working. Added in 0.4.0.
"""

from dataclasses import dataclass, fields
from typing import Any, Callable, Optional

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["OptimizerOptions", "Priors"]


@dataclass(frozen=True)
class Priors:
    """Penalty terms of the stage-1 objective; the fields are the penalty
    keywords of `fit_penalized`, with the same defaults.

    With both band lambdas None the band prior is the legacy near-hard hinge
    (scale 1e8); `mcarma.fit` passes explicit values, see
    `mcarma.estimate.stage1_priors`.
    """

    chol_ridge_lambda: float = 0.0
    chol_ridge_center: Any = 0.0
    chol_ridge_onesided: bool = False
    chol_ridge_center_hi: Any = None
    ar_band_lambda: Optional[float] = None
    ma_band_lambda: Optional[float] = None
    ar_damping_lambda: Optional[float] = None
    pole_zero_lambda: Optional[float] = None
    ar_pool_lambda: Optional[float] = None
    ma_pool_lambda: Optional[float] = None
    corr_ridge_lambda: float = 0.0
    diag_load_lambda: float = 0.0


@dataclass(frozen=True)
class OptimizerOptions:
    """Search settings of `fit_penalized`; the fields are its search keywords,
    with the same defaults."""

    n_restarts: int = 20
    method: str = "BFGS"
    maxiter: int = 1000
    use_jax_grad: bool = False
    jax_gtol: float = 1e-5
    fd_value: str = "numpy"
    precondition: Optional[str] = None
    local_only: bool = False
    random_start_damping: str = "under"
    overdamped_reset: bool = False
    ma_above_ar: bool = False
    use_dual_annealing: bool = False
    no_local_search: bool = False
    final_polish: bool = False
    pso_polish: bool = False
    pso_particles: int = 40
    pso_iters: int = 200
    pso_w: float = 0.72
    pso_c1: float = 1.49
    pso_c2: float = 1.49
    pso_topology: str = "global"
    restart_score: Optional[Callable] = None
    restart_cond_max: Optional[float] = None
    restart_grad: Optional[Callable] = None
    restart_gtol_rel: float = 1e-4


def _is_default(value, default):
    """True when `value` is the keyword's default (identity first, so arrays
    and callables never reach an elementwise ==)."""
    if value is default:
        return True
    if isinstance(value, (bool, int, float, str)) and isinstance(default, (bool, int, float, str)):
        return type(value) is type(default) and value == default
    return False


def merge_into_kwargs(explicit, priors=None, options=None):
    """Return the keyword arguments of one `fit_penalized` call with the fields
    of `priors` and `options` filled in.

    `explicit` maps each grouped keyword to the value the caller passed (its
    default if they passed none). A field replaces a keyword left at its
    default; a keyword set both ways to different values raises TypeError.
    """
    out = {}
    for group, cls in ((priors, Priors), (options, OptimizerOptions)):
        if group is None:
            continue
        if not isinstance(group, cls):
            raise TypeError(f"expected {cls.__name__}, got {type(group).__name__}")
        for f in fields(cls):
            name, value, default = f.name, getattr(group, f.name), f.default
            kw = explicit[name]
            if _is_default(kw, default) or kw is value:
                out[name] = value
            elif _is_default(value, default):
                out[name] = kw
            else:
                raise TypeError(f"{name} given both as a keyword and in {cls.__name__}")
    return out
