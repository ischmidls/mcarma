# Citing

If you use `mcarma`, please cite the software release you used and the two
papers that describe the method. The repository's `CITATION.cff` lists all
three, and GitHub's "Cite this repository" button formats them.

## Papers

- Schmidlkofer, I., Hu, Z., Yu, W., and Tak, H. (2026), Beyond the Damped
  Random Walk: Multiband AGN Variability from SDSS to Rubin LSST, submitted
  to ApJ, [arXiv:2610.14618](https://arxiv.org/abs/2610.14618).
- Schmidlkofer, I., Hu, Z., Shi, L., Yu, W., and Tak, H. (2026), Multivariate
  Continuous-Time Autoregressive Moving Average Processes for Astronomical
  Multiband Time Series, [arXiv:2609.28419](https://arxiv.org/abs/2609.28419).

The first paper applies the package to Stripe 82 quasars and simulated Rubin LSST
light curves. The second covers the estimator, its computation and when the
model parameters are identifiable.

```bibtex
@misc{schmidlkofer2026beyond,
  author        = {Schmidlkofer, Izak and Hu, Zhirui and Yu, Weixiang and Tak, Hyungsuk},
  title         = {Beyond the Damped Random Walk: Multiband {AGN} Variability
                   from {SDSS} to {Rubin LSST}},
  year          = {2026},
  eprint        = {2610.14618},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.GA},
  note          = {Submitted to ApJ}
}

@misc{schmidlkofer2026mcarma,
  author        = {Schmidlkofer, Izak and Hu, Zhirui and Shi, Lishan and Yu, Weixiang and Tak, Hyungsuk},
  title         = {Multivariate Continuous-Time Autoregressive Moving Average
                   Processes for Astronomical Multiband Time Series},
  year          = {2026},
  eprint        = {2609.28419},
  archivePrefix = {arXiv},
  primaryClass  = {stat.AP}
}
```

## Software

Releases from 0.3.0 on are archived on Zenodo, and each release has its own
DOI. Cite the version you ran, which `mcarma.__version__` reports, with the DOI
of that version's Zenodo record and the entry in `CITATION.cff`. The DOI
[10.5281/zenodo.25300339](https://doi.org/10.5281/zenodo.25300339) covers all
versions and resolves to the latest; version 0.3.0, the one the ApJ paper cites,
is [10.5281/zenodo.25300340](https://doi.org/10.5281/zenodo.25300340).

## Earlier work

The package builds on

- Kelly, B. C., Becker, A. C., Sobolewska, M., Siemiginowska, A., and Uttley, P.
  (2014), Flexible and scalable methods for quantifying stochastic variability
  in the era of massive time-domain astronomical data sets, ApJ 788, 33.
- Hu, Z. and Tak, H. (2020), Modeling stochastic variability in multiband time
  series data, AJ 160, 265.

The package is released under the Apache License 2.0.
