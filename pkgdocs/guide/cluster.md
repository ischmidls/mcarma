# Running many fits

Fits are slow. In our Stripe 82 analysis we fitted the three standard orders
to each five-band quasar with 400 or more measurements, on two cores of a
cluster node. Over 92 quasars the median took 52 minutes, half took between 34
and 71 minutes, and the slowest took 3.7 hours. The quasar in
[Getting started](../getting-started.md) took 11 minutes. Most of the time
goes to the optimizer's restarts and the stage-2 attempts, not to the number
of measurements. For a catalog, run one object (or one object and order) per
task of a job array.

## A SLURM array

```python
# fit_one.py
import sys, json, logging
import numpy as np
from mcarma import ObservationData, fit_orders, timescales

logging.basicConfig(level=logging.INFO, format="%(message)s")

paths = open("objects.txt").read().split()
path = paths[int(sys.argv[1])]
t, mag, err, band = np.loadtxt(path, unpack=True)
data = ObservationData.from_magnitudes(t, mag, err, band.astype(int))

out = fit_orders(data, seed=int(sys.argv[1]))
p, q = out["best"]
res = out["fits"][(p, q)]
json.dump({"object": path, "best": [p, q],
           "aicc": {f"{k[0]},{k[1]}": v for k, v in out["aicc"].items()},
           "converged": out["all_converged"],
           "tau_ar": timescales(res["theta"], data.d, p, q)["tau_ar"].tolist()},
          open(f"out/{sys.argv[1]}.json", "w"))
```

```bash
#!/bin/bash
#SBATCH --array=0-999
#SBATCH --cpus-per-task=2
#SBATCH --time=08:00:00
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python fit_one.py "$SLURM_ARRAY_TASK_ID"
```

Notes:

- Pin the BLAS thread count to the CPUs you asked for. Several tasks on one
  node each starting a thread per core slows all of them down.
- Run the import of `mcarma.jax_loglik` (which `fit` does by default) inside the
  job. JAX starts a thread pool at import, which login nodes often refuse.
- Write one small output file per task and merge them afterwards, so a failed
  task loses only its own object.

## Logging

The package logs progress through Python's `logging` module and attaches no
handler, so it prints nothing until you configure one. The `basicConfig` line
above sends the progress lines to the job's output file. Use
`level=logging.WARNING` to see only problems.

## Reproducibility

Record the package version (`mcarma.__version__`) and the seed with every
result. Two runs with the same seed and data can still return slightly
different multiband fits on different machines or thread counts: floating-point
differences can send the optimizer to a different one of several near-equal
optima. When a result matters, refit with two or three seeds and keep the
largest log-likelihood.
