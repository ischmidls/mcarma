# Choosing the order

The papers compare three orders:

| order | what it allows |
| --- | --- |
| (1,0) | one timescale per band: the multivariate damped random walk |
| (2,0) | two AR timescales per band, or a damped oscillation |
| (2,1) | (2,0) plus an MA term, which changes the high-frequency slope of the spectrum |

```python
from mcarma import fit_orders

out = fit_orders(data)                       # the three orders above
out = fit_orders(data, orders=[(1, 0), (2, 0)], n_restarts=10)
```

Keyword arguments after `orders` go to every `fit` call.

## AICc

Each fit reports the small-sample corrected Akaike criterion

\[
\mathrm{AICc} = -2\ell + 2k + \frac{2k(k+1)}{n-k-1},
\]

where \(\ell\) is the maximized ordinary log-likelihood, \(k\) the number of
fitted parameters (see [The estimator](estimator.md)) and \(n\) the number of
measurements. The order with the smallest AICc is `out["best"]`, and
`out["delta_aicc"]` gives each order's distance from it. If \(n \le k+1\) the
AICc is infinite.

`compute_aicc(loglik, k, n)` computes the same number for a likelihood you
computed yourself.

![The r-band power spectrum of the Getting started quasar under each order](../img/orders-psd.png)

The figure shows the r-band spectrum of the quasar in
[Getting started](../getting-started.md) under each of the three fits. At
high frequency (2,0) falls as \(f^{-4}\), while (1,0) and (2,1) fall as
\(f^{-2}\); the (2,1) fit also has a peak near 300 days. AICc selects (2,0).

## Before you trust a comparison

- **Convergence.** If an order's stage 2 did not converge, its log-likelihood
  is a lower bound and its AICc an upper bound. A higher order that "loses"
  without converging may still be the better model. Check
  `out["all_converged"]`, or `out["fits"][order]["converged"]` for one order.
- **Nesting.** (1,0) is a limiting case of (2,0) (one AR root sent to a
  short timescale), and (2,0) is the limit of (2,1) as its MA coefficient goes
  to zero. So a higher order's log-likelihood should not fall far below a
  lower order's. If it does, the higher order's search missed its maximum:
  refit it with another `seed` or more `n_restarts`.
- **Small differences.** A difference of a few AICc units between two orders
  is weak evidence for either.
