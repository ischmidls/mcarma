# Citing

If you use mcarma, please cite the software release you used and the two
papers that describe the method. The repository's `CITATION.cff` lists all
three, and GitHub's "Cite this repository" button formats them.

## Papers

- Schmidlkofer, I., Hu, Z., Yu, W., and Tak, H. (2026), Beyond the Damped
  Random Walk: Multiband AGN Variability from SDSS to Rubin LSST, submitted
  to ApJ, [arXiv:2610.14618](https://arxiv.org/abs/2610.14618).
- Schmidlkofer, I., Hu, Z., Shi, L., Yu, W., and Tak, H. (2026), Multivariate
  Continuous-Time Autoregressive Moving Average Processes for Astronomical
  Multiband Time Series, [arXiv:2609.28419](https://arxiv.org/abs/2609.28419).

The first paper applies mcarma to Stripe 82 quasars and simulated Rubin LSST
light curves. The second covers the estimator, its computation and when the
model parameters are identifiable.

## Software

A Zenodo DOI will be added with the next release. Until then, cite the
version you ran, which `mcarma.__version__` reports, using the entry in
`CITATION.cff`.

## Earlier work

mcarma builds on

- Kelly, B. C., Becker, A. C., Sobolewska, M., Siemiginowska, A., and Uttley, P.
  (2014), Flexible and scalable methods for quantifying stochastic variability
  in the era of massive time-domain astronomical data sets, ApJ 788, 33.
- Hu, Z. and Tak, H. (2020), Modeling stochastic variability in multiband time
  series data, AJ 160, 265.

mcarma is released under the Apache License 2.0.
