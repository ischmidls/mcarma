"""The estimator the papers report, as one call.

`mcarma.fit` is this module's `fit`. It runs the two stages the papers describe:

1. Stage 1 maximizes a penalized likelihood. The penalties are a soft box on
   each band's driving variance, observable-band priors on the AR and MA roots,
   a floor on the AR decay rate, and diagonal loading of the driving
   covariance. They only serve to find a good starting point.
2. Stage 2 starts from the stage-1 point and maximizes the ordinary likelihood,
   with no penalty and no loading (`mcarma.stage2.finish_mle`).

The reported parameters, log-likelihood and AICc all come from stage 2.

The single-stage optimizer is still available as `mcarma.fit_penalized`, which
is `mcarma.penalized.fit`. Called with its defaults it is NOT the paper's estimator:
with both `ar_band_lambda` and `ma_band_lambda` left as None it applies a
legacy near-hard hinge on the AR/MA timescales, kept so that runs made before
the soft priors existed still reproduce. Pass both as 0.0 to turn every band
penalty off.
"""
import numpy as np

from .penalized import fit as fit_penalized
from .selection import compute_aicc, count_params
from .initial import build_perband_warm_theta
from .parametrization import build_state_space, unpack_params_jones
from .observation import ObservationData
from .preprocess import center_bands
from .priors import sigma_softbox
from .stage2 import finish_mle, PLAIN_PK

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["fit", "fit_orders", "stage1_priors"]

# The stage-1 settings the real-data and simulation runs were submitted with.
SIGMA_LAMBDA = 10.0
SIGMA_CEILING_MULT = 10.0
SIGMA_FLOOR_MULT = 1e-4
AR_BAND_LAMBDA = 1e3
MA_BAND_LAMBDA = 1e3
AR_DAMPING_LAMBDA = 1e3
DIAG_LOAD_LAMBDA = 0.05


def stage1_priors(y, band, d):
    """
    Stage-1 penalty keyword arguments for one data set.

    The driving-variance soft box is built from each band's scatter: floor at
    ``(1e-4 sd_b)^2``, ceiling at ``(10 sd_b)^2``. The band and damping
    weights are fixed; diagonal loading is set separately.

    Parameters
    ----------
    y : ndarray of shape (n,)
        Centered observations.
    band : ndarray of int, shape (n,)
        Band index of each observation.
    d : int
        Number of bands.

    Returns
    -------
    dict
        Keyword arguments for ``mcarma.penalized.fit``.
    """
    kw = sigma_softbox(y, band, d, SIGMA_LAMBDA, SIGMA_CEILING_MULT,
                       onesided=True, floor_mult=SIGMA_FLOOR_MULT)
    kw["ar_band_lambda"] = AR_BAND_LAMBDA
    kw["ma_band_lambda"] = MA_BAND_LAMBDA
    kw["ar_damping_lambda"] = AR_DAMPING_LAMBDA
    return kw


def band_scale_jacobian(scale, d, p, q):
    """Diagonal of d(theta_original)/d(theta_scaled) for per-band scales.

    Dividing band b by ``scale[b]`` leaves the AR and MA entries of ``theta``
    alone. In the Cholesky block, row i's off-diagonal entries scale by
    ``scale[i]`` and the stored log L_ii^2 shifts by ``2 log scale[i]`` (slope
    1); the means scale by ``scale[b]``.

    Parameters
    ----------
    scale : ndarray of shape (d,)
        Positive factor each band was divided by before fitting.
    d : int
        Number of bands.
    p, q : int
        AR and MA orders, which fix where each block of ``theta`` starts.

    Returns
    -------
    ndarray of shape (len(theta),)
        The vector J with ``cov_original = J[:, None] * cov_scaled * J[None, :]``.
    """
    s = np.asarray(scale, float)
    rows, cols = np.tril_indices(d)
    chol = np.where(rows == cols, 1.0, s[rows])
    return np.concatenate([np.ones(d * p + d * q), chol, s])


def unscale_theta(theta, scale, d, p, q):
    """Map a ``theta`` fitted to ``y / scale[band]`` back to the units of ``y``.

    ``Sigma -> S Sigma S`` and ``mu -> S mu`` with ``S = diag(scale)``; AR and
    MA entries are unchanged (see `mcarma.photometry.normalize_bands` for why).

    Parameters
    ----------
    theta : array_like of shape (d*p + d*q + d*(d+1)/2 + d,)
        Parameter vector fitted to the scaled data: AR log-coefficients, MA
        log-coefficients, the lower triangle of the Cholesky factor of Sigma
        (log L_ii^2 on the diagonal), then the band means.
    scale : ndarray of shape (d,)
        Positive factor each band was divided by.
    d : int
        Number of bands.
    p, q : int
        AR and MA orders.

    Returns
    -------
    ndarray
        A copy of ``theta`` in the units of ``y``.
    """
    th = np.array(theta, float)
    s = np.asarray(scale, float)
    off = d * p + d * q
    rows, cols = np.tril_indices(d)
    for k, (i, j) in enumerate(zip(rows, cols)):
        if i == j:
            th[off + k] += 2.0 * np.log(s[i])
        else:
            th[off + k] *= s[i]
    th[-d:] *= s
    return th


def fit(data, p, q=0, *, seed=0, n_restarts=6, n_restarts_perband=4,
        use_jax_grad=True, maxiter=1000, warm=True, slopes=None,
        standardize=False, warm_jax_grad=False):
    """Fit MCARMA(p, q) with the two-stage estimator the papers report.

    Parameters
    ----------
    data : ObservationData
        Raw magnitudes are fine. Each band is centered before fitting, as in
        the papers, and the fitted means are shifted back, so ``mu`` and the
        mean entries of ``theta`` are on the scale of ``data.y_obs``.
    p, q : int
        AR and MA orders.
    seed : int
        Seeds the per-band warm start and both stages.
    n_restarts, n_restarts_perband : int
        Stage-1 restarts for the joint fit and for each per-band warm-start fit.
    use_jax_grad : bool
        Use the JAX analytic gradient where the order supports it.
    maxiter : int
        Iteration limit of each local optimization in both stages.
    warm : bool
        Start stage 1 from independent per-band fits.
    slopes : ndarray (d,) or None
        Known per-band linear trends, modeled inside the likelihood.
    standardize : bool
        Fit each centered band divided by its standard deviation, then map the
        estimate back (`unscale_theta`). Stage 2 is the ordinary likelihood,
        which only shifts by a constant under this rescaling, so its optimum
        is the same in either unit; stage 1's diagonal loading is not, and
        standardizing keeps the optimizer's conditioning the same whether the
        data are magnitudes or fluxes. Off by default, as in the papers.
    warm_jax_grad : bool, default False
        Run the per-band warm-start fits with the JAX gradient and the soft
        band prior instead of finite differences under the legacy hinge
        (see `build_perband_warm_theta`). Faster; off by default so results
        match the papers.

    Returns
    -------
    dict
        ``theta``, ``F``, ``G``, ``H``, ``Sigma``, ``mu``: the stage-2 estimate.
        ``loglik``: the ordinary log-likelihood there. ``loglik_pure`` is the
        same number, under the key the single-stage result uses. ``k`` and
        ``aicc``. ``converged``: stage 2 rose above its start and ended
        stationary on the ordinary likelihood; when no attempt managed that,
        the point with the highest ordinary likelihood among the stage-1
        point and the attempts' end points is returned and this is False.
        ``grad_norm``, ``attempt`` and ``trail`` describe the
        stage-2 search, ``hess_inv`` is the inverse Hessian from the winning
        attempt when it has one, ``loglik_stage1`` is the ordinary
        log-likelihood at the stage-1 point and ``stage1`` its full result
        (fitted to the centered data, so its means are near zero; with
        ``standardize`` it is also on the standardized scale). ``scale`` is
        the per-band divisor used (all ones without ``standardize``).
    """
    d = data.d
    t = np.asarray(data.t_obs, float)
    band = np.asarray(data.band, int)
    R = np.asarray(data.R_list, float).reshape(-1)
    y = center_bands(t, np.asarray(data.y_obs, float), band)
    offset = np.zeros(d)
    for b in np.unique(band):
        offset[b] = float(np.mean(np.asarray(data.y_obs, float)[band == b]))
    scale = np.ones(d)
    if standardize:
        for b in np.unique(band):
            sd = float(np.std(y[band == b]))
            if np.isfinite(sd) and sd > 0:
                scale[b] = sd
        y = y / scale[band]
        R = R / scale[band] ** 2
        if slopes is not None:
            slopes = np.asarray(slopes, float) / scale
    cdata = ObservationData(t, y, band, R, d)

    rng = np.random.default_rng(seed)
    warm_theta = None
    if warm:
        warm_theta = build_perband_warm_theta(
            t, y, band, R, d=d, p=p, q=q, n_restarts=n_restarts_perband,
            seed=int(rng.integers(1 << 31)), slopes=slopes,
            use_jax_grad=warm_jax_grad)

    stage1 = fit_penalized(cdata, p, q, n_restarts=n_restarts,
                           warm_theta=warm_theta,
                           seed=int(rng.integers(1 << 31)),
                           use_jax_grad=use_jax_grad, maxiter=maxiter,
                           slopes=slopes, diag_load_lambda=DIAG_LOAD_LAMBDA,
                           **stage1_priors(y, band, d))

    fin = finish_mle(cdata, p, q, np.asarray(stage1["theta"], float),
                     seed=int(rng.integers(1 << 31)), maxiter=maxiter,
                     use_jax_grad=use_jax_grad, precondition="curvature",
                     slopes=slopes, fit_kwargs=dict(PLAIN_PK))

    # Rebuild the state space from the reported theta rather than reading it
    # off a rung's result, so it is always the unloaded model at that theta,
    # including when the stage-1 point is what comes back.
    theta = unscale_theta(np.asarray(fin["theta"], float), scale, d, p, q)
    ar, ma, V = unpack_params_jones(theta[:-d], d, p, q)
    F, G, H, Sigma = build_state_space(ar, ma, V, d, p, q)
    theta[-d:] += offset
    # log-likelihood of y = s z: ll_y = ll_z - sum_b n_b log s_b
    shift = float(np.sum(np.log(scale[band])))
    ll = float(fin["ll"]) - shift
    k = count_params(d, p, q)
    res_fin = fin.get("fit_result") or {}
    hess_inv = res_fin.get("hess_inv")
    if hess_inv is not None and standardize:
        try:
            J = band_scale_jacobian(scale, d, p, q)
            hess_inv = J[:, None] * np.asarray(hess_inv, float) * J[None, :]
        except Exception:
            hess_inv = None
    return {
        "theta": theta,
        "F": F, "G": G, "H": H, "Sigma": Sigma,
        "mu": theta[-d:].reshape(d, 1),
        "loglik": ll,
        "loglik_pure": ll,
        "k": k,
        "aicc": float(compute_aicc(ll, k, data.n)),
        "converged": bool(fin["converged"]),
        "grad_norm": float(fin["grad_norm"]),
        "attempt": str(fin["attempt"]),
        "trail": fin["trail"],
        "hess_inv": hess_inv,
        "loglik_stage1": float(fin["ll_start"]) - shift,
        "stage1": stage1,
        "slopes": None if slopes is None else np.asarray(slopes, float) * scale,
        "scale": scale,
    }


DEFAULT_ORDERS = ((1, 0), (2, 0), (2, 1))


def fit_orders(data, orders=DEFAULT_ORDERS, **fit_kwargs):
    """Fit several orders with `fit` and pick one by AICc.

    Parameters
    ----------
    data : ObservationData
        The light curve, as for `fit`.
    orders : sequence of (p, q)
        The candidate orders. The default is the three the papers compare:
        MCARMA(1,0) (the multivariate damped random walk), (2,0) and (2,1).
    **fit_kwargs
        Passed to `fit` for every order (``seed``, ``n_restarts``, ...).

    Returns
    -------
    dict
        ``fits``: ``{(p, q): result}``, each result as `fit` returns it.
        ``aicc``: ``{(p, q): AICc}``. ``best``: the order with the smallest
        AICc. ``delta_aicc``: ``{(p, q): AICc - min AICc}``.
        ``all_converged``: whether stage 2 converged at every order.

    Notes
    -----
    An order whose stage 2 did not converge reports a log-likelihood that
    is a lower bound on its maximum, so its AICc is an upper bound. Check
    ``fits[order]["converged"]`` before reading a close comparison.
    """
    fits = {}
    for p, q in orders:
        fits[(int(p), int(q))] = fit(data, int(p), int(q), **fit_kwargs)
    aicc = {k: r["aicc"] for k, r in fits.items()}
    best = min(aicc, key=aicc.get)
    return {
        "fits": fits,
        "aicc": aicc,
        "best": best,
        "delta_aicc": {k: v - aicc[best] for k, v in aicc.items()},
        "all_converged": all(r["converged"] for r in fits.values()),
    }
