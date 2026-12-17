"""The public API is what the docs site documents, and each module's __all__ says the same.

Read with ast, not imported, so the JAX modules are checked without JAX. Also checks
that the old module name mcarma.fit still imports, with a warning, and that it does
not replace the function mcarma.fit.
"""
import ast
import glob
import os
import re
import warnings

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "mcarma")
SHIM_OR_INIT = {"__init__", "fit", "rts", "model_utils", "optimizer_utils"}


def _documented():
    doc = {}
    for p in glob.glob(os.path.join(ROOT, "pkgdocs", "api", "*.md")):
        text = open(p, encoding="utf-8").read()
        for m in re.finditer(r"^::: (mcarma\.[\w.]+)\n((?:    .*\n)*)", text, re.M):
            parts = m.group(1).split(".")
            if len(parts) == 2:     # a whole module with an explicit members list
                names = re.findall(r"^        - (\w+)$", m.group(2), re.M)
                doc.setdefault(parts[1], set()).update(names)
            else:
                doc.setdefault(parts[1], set()).add(parts[2])
    return doc


def _module_names(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    defined, all_ = set(), None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    defined.add(t.id)
                    if t.id == "__all__":
                        all_ = set(ast.literal_eval(node.value))
    return defined, all_


MODULES = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(PKG, "*.py"))
                 if os.path.basename(p)[:-3] not in SHIM_OR_INIT)


@pytest.mark.skipif(not os.path.isdir(os.path.join(ROOT, "pkgdocs")),
                    reason="needs the docs source")
@pytest.mark.parametrize("mod", MODULES)
def test_all_matches_docs(mod):
    defined, all_ = _module_names(os.path.join(PKG, mod + ".py"))
    assert all_ is not None, "mcarma/%s.py has no __all__" % mod
    assert all_ <= defined, "__all__ names not defined: %s" % (all_ - defined)
    documented = _documented().get(mod, set())
    assert all_ == documented, (
        "mcarma.%s: in __all__ but not documented %s; documented but not in __all__ %s"
        % (mod, sorted(all_ - documented), sorted(documented - all_)))


def test_old_module_name_warns_and_keeps_function():
    import mcarma
    from mcarma import estimate, penalized
    with pytest.warns(FutureWarning, match="mcarma.penalized"):
        from mcarma.fit import neg_loglik
    assert neg_loglik is penalized.neg_loglik
    import mcarma.fit  # noqa: F401  (already loaded: must not rebind the name)
    assert mcarma.fit is estimate.fit
    assert mcarma.fit_penalized is penalized.fit
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        import mcarma.penalized  # noqa: F401  (the new name warns about nothing)


def test_rts_shim_warns_and_points_to_new_homes():
    import importlib
    rts = importlib.import_module("mcarma.rts")
    from mcarma import plotting
    with pytest.warns(FutureWarning):
        assert rts.plot_order_panels is plotting.plot_order_panels
    with pytest.warns(FutureWarning):
        assert rts._BAND_COLOR == plotting._BAND_COLOR
    with pytest.raises(AttributeError):
        rts.not_a_name


@pytest.mark.parametrize("old, name, new", [
    ("model_utils", "compute_aicc", "selection"),
    ("model_utils", "build_perband_warm_theta", "initial"),
    ("model_utils", "_hessian_from_manual_fd", "diagnostics"),
    ("optimizer_utils", "unpack_params_jones", "parametrization"),
    ("optimizer_utils", "project_pd", "parametrization"),
])
def test_split_module_shims_warn_and_point_to_new_homes(old, name, new):
    import importlib
    shim = importlib.import_module("mcarma." + old)
    target = importlib.import_module("mcarma." + new)
    with pytest.warns(FutureWarning, match=new):
        assert getattr(shim, name) is getattr(target, name)
    with pytest.raises(AttributeError):
        shim.not_a_name
