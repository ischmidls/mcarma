# Install

```bash
pip install mcarma
```

This installs numpy, scipy and jax. Python 3.10 or newer is required.

Optional extras:

| extra | adds | needed for |
| --- | --- | --- |
| `plots` | matplotlib | the example figures and `mcarma.rts` plotting helpers |
| `numdiff` | numdifftools | the finite-difference Hessian fallback |
| `analysis` | pandas, statsmodels | the analysis scripts in the research repository |
| `docs` | mkdocs-material, mkdocstrings | building this site |
| `dev` | pytest, build, twine | running the tests and the packaging check |

```bash
pip install "mcarma[plots]"
```

## From source

```bash
git clone https://github.com/ischmidls/mcarma
cd mcarma
pip install -e ".[dev,plots]"
pytest
```

## JAX and clusters

`import mcarma` does not import JAX. Four submodules do, when you import them:

- `mcarma.jax_loglik`, the analytic gradient and Hessian,
- `mcarma.jax_transitions`,
- `mcarma.smoother`, the Rauch-Tung-Striebel smoother,
- `mcarma.rts`, light-curve reconstruction built on the smoother.

`fit(..., use_jax_grad=True)` (the default) imports `mcarma.jax_loglik` inside
the call. On a shared cluster, run fits inside a job, not on a login node:
JAX starts a thread pool at import, which login nodes often refuse. See
[Running many fits](guide/cluster.md).

To build the documentation locally:

```bash
pip install -e ".[docs]"
mkdocs serve
```
