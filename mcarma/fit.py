"""Old name of `mcarma.penalized`, kept so code written for 0.2.0 still runs.

Until 0.3.0 the single-stage penalized optimizer lived in a module called
``mcarma.fit``, the same name as the function ``mcarma.fit`` (the two-stage
estimator), so ``mcarma.fit`` meant one thing or the other depending on how it
was imported. The module is now `mcarma.penalized`. Importing a name from here
still works and gives a FutureWarning. The function ``mcarma.fit`` is unchanged.
This module will be removed in 1.0.
"""
import warnings as _warnings

from . import penalized as _penalized


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    value = getattr(_penalized, name)
    _warnings.warn(
        "the module mcarma.fit was renamed mcarma.penalized in 0.3.0; import "
        "%s from mcarma.penalized. The function mcarma.fit is unchanged." % name,
        FutureWarning, stacklevel=2)
    return value
