# Spectra, coherence, timescales

## Timescales

```python
from mcarma import timescales

ts = timescales(res["theta"], data.d, p, q)
```

| key | shape | meaning |
| --- | --- | --- |
| `ar_roots` | (d, p) complex | roots of each band's AR polynomial, slowest first |
| `tau_ar` | (d, p) | decay timescale \(1/\lvert\operatorname{Re} r\rvert\) of each AR root |
| `period_ar` | (d, p) | oscillation period \(2\pi/\lvert\operatorname{Im} r\rvert\); `inf` for a real root |
| `ma_roots` | (d, q) complex | zeros of each band's MA polynomial |
| `tau_ma` | (d, q) | \(1/\lvert\operatorname{Re} z\rvert\) for each MA zero |

Timescales are in the time unit of `t_obs`. `tau_ar[:, 0]` is each band's
slowest timescale. For MCARMA(1,0) it is the damped-random-walk timescale. For
MCARMA(p,1) the MA polynomial is \(1 + \beta s\), its zero is at \(-1/\beta\),
and `tau_ma[:, 0]` equals \(\beta\).

A complex pair of AR roots means the band's covariance oscillates while it
decays: a damped oscillation with decay time `tau_ar` and period `period_ar`.
The two roots of the pair have the same `tau_ar` and `period_ar`.

## The power spectrum

```python
import numpy as np
from mcarma import mcarma_psd

freqs = np.logspace(-3.5, -0.7, 400)     # cycles per time unit
P = mcarma_psd(res["F"], res["G"], res["H"], res["Sigma"], freqs)   # (400, d, d)
```

The model's spectral matrix at angular frequency \(\omega = 2\pi f\) is

\[
P(\omega) = \frac{1}{2\pi}\, T(\omega)\,\Sigma\,T(\omega)^{*}, \qquad
T(\omega) = H\,(i\omega I - F)^{-1} G .
\]

`mcarma_psd` takes ordinary frequencies \(f\) (cycles per day for times in
days), not angular ones, and returns the **real part** of \(P\). The diagonal
`P[:, b, b]` is band \(b\)'s power spectrum. An off-diagonal entry is the real
part of the cross-spectrum (the co-spectrum); for the coherence, use the
function below rather than these entries.

A useful frequency range runs from about one over the light curve's span to
one over its typical spacing. Outside it the spectrum is set by the model's
form, not by data.

## Coherence

```python
from mcarma import coherence, sigma_to_var_corr

gamma2 = coherence(res["Sigma"])         # (d, d), ones on the diagonal
var, corr = sigma_to_var_corr(res["Sigma"])
```

The squared coherence of bands \(j\) and \(l\) is
\(\gamma^2_{jl}(\omega) = |P_{jl}(\omega)|^2 / \{P_{jj}(\omega)P_{ll}(\omega)\}\).
Because the AR and MA matrices are diagonal across bands, band \(j\)'s
transfer function \(h_j(\omega)\) factors out of the cross-spectrum:
\(P_{jl}(\omega) = h_j(\omega)\,\overline{h_l(\omega)}\,\Sigma_{jl}/(2\pi)\). So
the coherence does not depend on frequency and equals \(\rho_{jl}^2\), the
squared correlation of the two bands' drivers. `coherence` returns that
matrix; `sigma_to_var_corr` returns the driver variances and correlations
themselves.

Two bands with coherence near 1 vary together at every timescale, though
each with its own timescales and amplitude. Coherence near 0 means the
bands vary independently.

A fit can put \(\Sigma\) on the boundary of rank one, with every coherence
equal to 1. The quasar in [Getting started](../getting-started.md) does: its
selected MCARMA(2, 0) fit in flux has \(1 - \gamma^2_{jl} < 10^{-13}\) for
every pair of bands, so one driver is shared by all five bands. The usual
Hessian-based standard errors do not apply at that boundary.
