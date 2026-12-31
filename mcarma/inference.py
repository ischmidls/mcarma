"""Standard errors from the curvature of the fitted objective.

`standard_errors` is the one entry point. By default it polishes the estimate
to a stationary point of the ordinary likelihood and inverts the Hessian there
(the inverse observed information). Pass ``prior_kwargs`` to differentiate a
penalized objective instead, e.g. for a single-stage `mcarma.fit_penalized`
fit; the penalties are regularizers, not a prior, and the result is not a
posterior covariance.

The BFGS ``hess_inv`` an optimizer returns is a descent preconditioner at its
stopping point, not the curvature at an optimum, and it makes standard errors
too small. It is available as ``source="hess_inv"`` for comparison only.

Changed in 0.3.0: ``prior_kwargs=None`` means the ordinary likelihood. Before,
it meant ``neg_loglik``'s default objective, which includes the legacy band
hinge; pass ``{}`` for that. ``slopes`` is now accepted throughout.
"""
import warnings

import numpy as np

from mcarma.penalized import neg_loglik
from mcarma.objective import FAILURE_VALUE, is_failure_value
from mcarma.reporting import chol_jacobian, chol_theta_to_sigma
from mcarma.stage2 import PLAIN_PK

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["mle_cov", "polished_cov", "standard_errors"]


def _resolve_prior(prior_kwargs):
    """The penalty keywords an SE call differentiates.

    ``None`` means the ordinary likelihood (``PLAIN_PK``), which is the
    objective `mcarma.fit` reports at. Before 0.3.0, ``None`` meant
    ``neg_loglik``'s own defaults, i.e. the legacy band hinge; pass ``{}`` to
    get that objective now.
    """
    return dict(PLAIN_PK) if prior_kwargs is None else dict(prior_kwargs)


def _split_slopes(pk, slopes):
    """Take ``slopes`` out of a penalty dict, so it cannot be passed twice to
    ``neg_loglik`` (a TypeError before 2026-12-21). The explicit argument wins."""
    from_pk = pk.pop("slopes", None)
    return from_pk if slopes is None else slopes


# ===========================================================================
# Hessian primitives
# ===========================================================================
def approx_hessian(func, x0, args=(), epsilon=None):
    """Single-step central finite-difference Hessian of a scalar ``func``.

    Parameters
    ----------
    func : callable
        ``func(x, *args)`` returns a float.
    x0 : array_like of shape (n,)
        Point at which the Hessian is taken.
    args : tuple
        Extra positional arguments passed to ``func``.
    epsilon : float or None
        Relative step; coordinate i moves by ``epsilon * max(|x0_i|, 1)``.
        None uses ``eps**(1/3)`` (about 6e-6).

    Returns
    -------
    ndarray of shape (n, n)
        Symmetrized Hessian estimate.
    """
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    if epsilon is None:
        epsilon = np.power(np.finfo(float).eps, 1.0 / 3.0)
    H = np.zeros((n, n))
    f0 = func(x0, *args)
    for i in range(n):
        hi = epsilon * max(abs(x0[i]), 1.0)
        xip = x0.copy(); xip[i] += hi
        xim = x0.copy(); xim[i] -= hi
        H[i, i] = (func(xip, *args) - 2.0 * f0 + func(xim, *args)) / hi ** 2
        for j in range(i + 1, n):
            hj = epsilon * max(abs(x0[j]), 1.0)
            xpp = x0.copy(); xpp[i] += hi; xpp[j] += hj
            xpm = x0.copy(); xpm[i] += hi; xpm[j] -= hj
            xmp = x0.copy(); xmp[i] -= hi; xmp[j] += hj
            xmm = x0.copy(); xmm[i] -= hi; xmm[j] -= hj
            H[i, j] = (func(xpp, *args) - func(xpm, *args)
                       - func(xmp, *args) + func(xmm, *args)) / (4.0 * hi * hj)
            H[j, i] = H[i, j]
    return 0.5 * (H + H.T)


def mle_cov(theta_fit, data, p, q, prior_kwargs=None, use_jax=False,
            slopes=None):
    """
    Covariance from a finite-difference Hessian of the objective at ``theta_fit``.

    The Hessian must be of the objective the fit optimized. Falls back to
    ``pinv`` when the Hessian is not positive definite.

    Parameters
    ----------
    theta_fit : ndarray
        Fitted parameter vector ``[AR | MA | Cholesky | mu]``.
    data : ObservationData
        The light curve that was fitted.
    p : int
        AR order.
    q : int
        MA order.
    prior_kwargs : dict, optional
        Penalty keyword arguments of the objective to differentiate. None
        means the ordinary likelihood, which is right for ``mcarma.fit``. For a
        single-stage penalized fit, pass the penalties it used.
    use_jax : bool, default False
        Accepted for call-site symmetry; the Hessian here is always finite
        differences (``polished_cov`` has the JAX path).
    slopes : ndarray of shape (d,), optional
        The fit's per-band trend slopes, if it had any.

    Returns
    -------
    cov : ndarray of shape (n_theta, n_theta)
        Inverse Hessian.
    pd : bool
        Whether the Hessian was positive definite.
    """
    pk = _resolve_prior(prior_kwargs)
    slopes = _split_slopes(pk, slopes)
    pen = lambda th: neg_loglik(th, data, p, q, slopes=slopes, **pk)
    n = np.asarray(theta_fit).size
    if is_failure_value(pen(theta_fit)):
        # The FD Hessian of a constant failure value is zero.
        return np.full((n, n), np.nan), False
    return _cov_from_hessian(approx_hessian(pen, theta_fit))


def _cov_from_hessian(H):
    """Covariance and PD flag from a Hessian of the negative log-likelihood.

    Returns ``(cov, pd)``. A Hessian with a non-finite entry gives an all-NaN
    covariance. Where H is not PD the pseudo-inverse is used as before, but a
    coordinate whose pseudo-inverse variance is not positive gets NaN in its
    row and column: pinv gives variance 0 along a direction of zero curvature,
    where the variance is unbounded, and an all-zero Hessian (taken over the
    objective's failure value) used to come back as SE 0 everywhere.
    """
    H = np.asarray(H, float)
    n = H.shape[0]
    if not np.isfinite(H).all():
        return np.full((n, n), np.nan), False
    H = 0.5 * (H + H.T)
    evals = np.linalg.eigvalsh(H)
    if np.all(evals > 0):
        try:
            return np.linalg.inv(H), True
        except np.linalg.LinAlgError:
            pass
    cov = np.linalg.pinv(H)
    bad = ~(np.diag(cov) > 0)
    cov[bad, :] = np.nan
    cov[:, bad] = np.nan
    return cov, False


def _se(var):
    """sqrt of a variance; NaN for a negative or NaN one (was clipped to 0)."""
    var = float(var)
    return float(np.sqrt(var)) if var >= 0 else float("nan")


def _fd_grad_norm(fn, x, eps=1e-5):
    """L2 norm of a central finite-difference gradient (polish stop test)."""
    g = np.empty_like(x, dtype=float)
    for i in range(x.size):
        xp = x.copy(); xp[i] += eps
        xm = x.copy(); xm[i] -= eps
        g[i] = (fn(xp) - fn(xm)) / (2.0 * eps)
    return float(np.linalg.norm(g))


def _jax_se_objs(data, p, q, pk, slopes=None):
    """(value_and_grad, hessian) JAX callables for the SE path, or (None, None).

    Only when jax_loglik can represent the (p,q)+prior config (any p >= 1 with
    q < p since 0.4.1; no pooling/pole-zero) AND a soft band prior is active (the legacy hinge
    is not mirrored). Used by polished_cov / mle_cov to replace the FD re-polish
    + FD Hessian -- exact, ~80x faster, identical SEs (validated _diag_jaxhess)."""
    try:
        from mcarma import jax_loglik
    except Exception:
        return None, None
    if not jax_loglik.supports(p, q, pk.get("ar_pool_lambda"),
                               pk.get("ma_pool_lambda"), pk.get("pole_zero_lambda")):
        return None, None
    if pk.get("ar_band_lambda") is None and pk.get("ma_band_lambda") is None:
        return None, None
    keys = ("chol_ridge_lambda", "chol_ridge_center", "ar_band_lambda",
            "ma_band_lambda", "chol_ridge_onesided", "chol_ridge_center_hi",
            "ar_damping_lambda",
            # Mirrored in jax_loglik.build_objective. Dropping them would return
            # the value/grad/Hessian of a DIFFERENT objective than the fit used
            # (unridged, unloaded) with nothing raised to say so.
            "corr_ridge_lambda", "diag_load_lambda")
    pj = {k: pk[k] for k in keys if k in pk}
    try:
        # Memory-safe HVP-loop analytic Hessian (not the vectorized jacfwd-jacrev,
        # which OOMs materializing all n_theta tangents through the Kalman scan).
        return (jax_loglik.make_scipy_objective(data, p, q, slopes=slopes, **pj),
                jax_loglik.make_scipy_hessian_hvp(data, p, q, slopes=slopes, **pj))
    except Exception:
        return None, None


def polished_cov(theta_fit, data, p, q, prior_kwargs=None,
                 gtol=1e-2, max_rounds=8, hess_method="rich", use_jax=False,
                 slopes=None):
    """
    Polish ``theta_fit`` to a stationary point, then invert the Hessian there.

    The fit's BFGS ``hess_inv`` is a preconditioner at the point where the
    optimizer stopped, not the curvature at the optimum, and gives standard
    errors that are too small. This function instead

    1. polishes ``theta_fit`` to the optimum of the same objective the fit
       used, alternating L-BFGS-B and BFGS until the gradient is small, and
    2. computes the Hessian at that optimum and inverts it (``pinv`` if it is
       not positive definite).

    With ``use_jax`` the polish uses the JAX gradient and the Hessian is exact
    (Hessian-vector products), about 80 times faster than finite differences
    with the same SEs. It falls back to finite differences when the order or
    penalty is not supported.

    Parameters
    ----------
    theta_fit : ndarray
        Fitted parameter vector ``[AR | MA | Cholesky | mu]``.
    data : ObservationData
        The light curve that was fitted.
    p : int
        AR order.
    q : int
        MA order.
    prior_kwargs : dict, optional
        Penalty keyword arguments of the objective to differentiate. None
        means the ordinary likelihood, which is right for ``mcarma.fit``. For a
        single-stage penalized fit, pass the penalties it used.
    gtol : float, default 1e-2
        Gradient sup-norm at which polishing stops.
    max_rounds : int, default 8
        Maximum polish rounds.
    hess_method : Literal["rich", "fd"], default "rich"
        Finite-difference Hessian when JAX is not used: ``"rich"`` is
        numdifftools' Richardson extrapolation (central differences if
        numdifftools is missing); anything else is one-step central
        differences.
    use_jax : bool, default False
        Use the JAX gradient and Hessian where supported.
    slopes : ndarray of shape (d,), optional
        The fit's per-band trend slopes, if it had any.

    Returns
    -------
    theta_map : ndarray
        The polished optimum, the point estimate the SEs belong to.
    cov : ndarray of shape (n_theta, n_theta)
        Inverse Hessian at ``theta_map``.
    pd : bool
        Whether the full Hessian was positive definite.
    grad_norm : float
        Gradient sup-norm at ``theta_map``.
    backend : str
        Which polish and Hessian were used.

    Notes
    -----
    ``pd`` tests the full Hessian. When a coordinate sits on the Sigma
    soft-box floor or a band edge, the optimum is constrained and a direction
    the penalty blocks can have negative curvature at a maximum. On the 134
    Stripe 82 fits the full Hessian is positive definite at 13 of the 89
    converged objects, and the Hessian restricted to the unconstrained
    coordinates at all 89. So ``pd=False`` alone does not mean a bad fit; the
    SEs of coordinates on a wall are the ones to distrust.
    """
    import scipy.optimize as so
    pk = _resolve_prior(prior_kwargs)
    slopes = _split_slopes(pk, slopes)
    pen = lambda th: float(neg_loglik(th, data, p, q, slopes=slopes, **pk))

    jax_vg, jax_hess = (_jax_se_objs(data, p, q, pk, slopes=slopes)
                        if use_jax else (None, None))

    if jax_vg is not None:
        # JAX path: re-polish with the analytic value+grad (jac=True), and take
        # the Hessian from the memory-safe HVP-loop analytic Hessian (jax_hess) --
        # exact curvature of the penalized objective in O(n_theta) forward-over-
        # reverse passes, replacing the O(n_theta^2) single-step FD approx_hessian
        # (~660s -> seconds, no step-size error). Falls back to FD only if the
        # HVP Hessian could not be built.
        fun = jax_vg                      # returns (value, grad) -> jac=True
        grad_norm = lambda x: float(np.linalg.norm(jax_vg(x)[1]))
        if jax_hess is not None:
            hess_at = jax_hess
            backend = "jax_repolish+jax_hvp_hess"
        else:
            hess_at = lambda x: approx_hessian(pen, x)
            backend = "jax_repolish+fd_approx_hess"
    else:
        # FD fallback. Single-step central-FD Hessian (approx_hessian) by
        # default; numdifftools Richardson with hess_method="rich".
        fun = None
        grad_norm = lambda x: _fd_grad_norm(pen, x)
        if hess_method == "rich":
            try:
                import numdifftools as nd
                hess_at = lambda x: np.asarray(nd.Hessian(pen, method="central",
                                                          step=None)(x))
                backend = "fd_repolish+fd_richardson_hess"
            except Exception:
                hess_at = lambda x: approx_hessian(pen, x)
                backend = "fd_repolish+fd_approx_hess"
        else:
            hess_at = lambda x: approx_hessian(pen, x)
            backend = "fd_repolish+fd_approx_hess"

    x = np.array(theta_fit, dtype=float)
    f_prev = pen(x)
    if is_failure_value(f_prev):
        # No likelihood at the start: the JAX gradient there is the failure
        # return's zeros (gn = 0 passed as converged) and the Hessian is zero
        # (SE 0). Report the failure instead.
        n = x.size
        return x, np.full((n, n), np.nan), False, float("nan"), backend + "+failed"
    gn = grad_norm(x)
    for r in range(max_rounds):
        meth = "BFGS" if (r % 2) else "L-BFGS-B"
        opt = (dict(maxiter=400) if meth == "BFGS"
               else dict(maxiter=400, ftol=1e-15, gtol=1e-12, eps=1e-6, maxls=50))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if fun is not None:
                res = so.minimize(fun, x, jac=True, method=meth, options=opt)
            else:
                res = so.minimize(pen, x, method=meth, options=opt)
        # The optimizer's res.fun is the JAX value under use_jax. JAX and numpy
        # disagree near the boundary (AUDIT.md Q1), and a polished point where the
        # numpy objective has no value, or a worse one, was accepted on the JAX
        # value alone (SE pass, REVISION-FLUX.md item E). Every round is scored on
        # the numpy objective and kept only if it does not make it worse.
        f_new = pen(res.x) if np.all(np.isfinite(res.x)) else FAILURE_VALUE
        if is_failure_value(res.fun) or is_failure_value(f_new) \
                or f_new > f_prev + 1e-8 * max(1.0, abs(f_prev)):
            # Keep the last good point rather than step onto a failed one.
            break
        gn = grad_norm(res.x)
        improved = f_prev - f_new
        x = res.x
        f_prev = f_new
        if gn < gtol or (improved < 1e-7 and r >= 1):
            break

    cov, pd = _cov_from_hessian(hess_at(x))
    return x, cov, pd, gn, backend


# ===========================================================================
# Reported-parameter extraction  (alpha_{1,1}, b_{1,1}, rho_{12} with SEs)
# ===========================================================================
def extract_alpha11(theta, cov):
    """alpha_{1,1} = first AR polynomial coeff of band 1 = exp(theta[0]).

    theta stores log a_{i,j} (Jones form); for a single AR factor of order <=2
    the first polynomial coeff equals the first factor coeff. Delta-method SE
    se(alpha) = alpha * se(log a). Log-scale value/SE returned for reference.

    ``theta`` is the packed parameter vector and ``cov`` its covariance matrix,
    of shape (n_theta, n_theta); only ``cov[0, 0]`` is used."""
    log_a = float(theta[0])
    se_log = _se(cov[0, 0])
    raw = float(np.exp(log_a))
    se_raw = float(raw * se_log)   # delta method: d(exp x)/dx = exp x
    return {"log": log_a, "log_se": se_log, "raw": raw, "raw_se": se_raw}


def extract_b11(theta, cov, p, q, d):
    """b_{1,1} = first MA factor coeff of band 1 (q>=1 only). Band-1 MA log-coeff
    is theta[p*d]; raw = exp(theta[p*d]); delta-method SE = raw * se(log b).
    Returns nan fields when q < 1.

    ``theta`` is the packed parameter vector, ``cov`` its covariance matrix of
    shape (n_theta, n_theta), and ``p, q, d`` the AR order, MA order and number
    of bands."""
    if q < 1:
        return {"log": np.nan, "log_se": np.nan, "raw": np.nan, "raw_se": np.nan}
    idx = p * d
    log_b = float(theta[idx])
    se_log = _se(cov[idx, idx])
    raw = float(np.exp(log_b))
    se_raw = float(raw * se_log)
    return {"log": log_b, "log_se": se_log, "raw": raw, "raw_se": se_raw}


def extract_rho12(theta, cov, p, q, d, diag_load_lambda=0.0):
    """rho_{12} = corr(Sigma)[0,1] with delta-method SE propagated through the
    Cholesky block of theta. Returns {"value", "se"}.

    theta : ndarray of shape (n_theta,)
        Packed parameter vector.
    cov : ndarray of shape (n_theta, n_theta)
        Covariance of ``theta``; only the Cholesky block is used.
    p, q, d : int
        AR order, MA order and number of bands (they locate the Cholesky block).

    diag_load_lambda : float, default 0.0
        When diagonal loading is active the likelihood is evaluated at the LOADED
        covariance (penalized.py neg_loglik / jax_loglik._state_space),

            Sigma_eff = Sigma + lam * (tr Sigma / d) * I,

        so the correlation implied by the raw theta Cholesky block is NOT the one
        the fit optimized. Reading the raw scale reverses the sign of the
        coherence-bias conclusion, because the estimator raises the unloaded
        correlation to offset the identity it knows will be added. Pass the
        active lambda and this returns the loaded-scale correlation. Default 0.0
        reproduces the unloaded value and SE exactly.
    """
    chol_start = p * d + q * d
    n_chol = d * (d + 1) // 2
    theta_chol = theta[chol_start:chol_start + n_chol]
    cov_chol = cov[chol_start:chol_start + n_chol,
                   chol_start:chol_start + n_chol]

    J = chol_jacobian(theta_chol, d)
    cov_sig = J @ cov_chol @ J.T            # cov of vech(Sigma), tril order
    _, Sigma = chol_theta_to_sigma(theta_chol, d)

    # tril(d) order: index of (i,j) is i*(i+1)//2 + j, so diag (i,i) -> i*(i+3)//2.
    lam = float(diag_load_lambda or 0.0)
    a, c, b = Sigma[0, 0], Sigma[1, 0], Sigma[1, 1]
    # Loading shifts BOTH variances by the same s = lam*tr(Sigma)/d and leaves the
    # covariance c untouched, so it can only shrink |rho| toward zero.
    s = lam * float(np.trace(Sigma)) / d if lam > 0.0 else 0.0
    A, B = a + s, b + s
    denom = np.sqrt(max(A * B, 1e-300))
    rho = c / denom

    # d(rho)/d(vech Sigma). s depends on EVERY diagonal entry, so with loading on
    # the gradient reaches past the (0,0),(1,0),(1,1) corner: dA/dSigma_ii =
    # lam/d + [i==0], dB/dSigma_ii = lam/d + [i==1].
    g = np.zeros(n_chol)
    g[1] = 1.0 / denom                                    # d/dc
    dA, dB = -rho / (2.0 * A), -rho / (2.0 * B)
    for i in range(d):
        g[i * (i + 3) // 2] = dA * (lam / d + (1.0 if i == 0 else 0.0)) \
                            + dB * (lam / d + (1.0 if i == 1 else 0.0))
    var = float(g @ cov_sig @ g)
    return {"value": float(rho), "se": _se(var)}


# ===========================================================================
# The one shared SE call
# ===========================================================================
def standard_errors(theta, data, p, q, *, result=None, prior_kwargs=None,
                    source="auto", use_jax=False, hess_method="rich",
                    slopes=None):
    """
    Parameter covariance and standard errors of a fit.

    Parameters
    ----------
    theta : ndarray
        Fitted parameter vector ``[AR | MA | Cholesky | mu]``.
    data : ObservationData
        The light curve that was fitted.
    p : int
        AR order.
    q : int
        MA order.
    result : dict, optional
        The fit's result dict; needed only for ``source="hess_inv"``.
    prior_kwargs : dict, optional
        Penalty keyword arguments of the objective to differentiate. None (the
        default) means the ordinary likelihood, which is right for
        ``mcarma.fit``. For a single-stage ``mcarma.fit_penalized`` fit, pass the
        same penalties (``{}`` for its defaults).
    source : Literal["auto", "polish", "hess_inv", "exact"], default "auto"
        ``"auto"`` and ``"polish"``: polish to the optimum, then an exact (JAX)
        or finite-difference Hessian (``polished_cov``). ``"hess_inv"``: the
        fit's BFGS inverse Hessian, symmetrized (falls through to ``"exact"``
        if missing). ``"exact"``: finite-difference Hessian at ``theta``
        (``mle_cov``).
    use_jax : bool, default False
        Use the JAX gradient and Hessian where supported.
    hess_method : Literal["rich", "fd"], default "rich"
        Finite-difference method when JAX is not used (see ``polished_cov``).
    slopes : ndarray of shape (d,), optional
        The fit's per-band trend slopes, if it had any (not read from
        ``result``).

    Returns
    -------
    dict
        ``theta_se``: the point the SEs belong to (the polished optimum on the
        polish paths, else ``theta``); ``cov``; ``pd``; ``se_backend``;
        ``grad_norm_map``: gradient norm at the polished point (None off the
        polish path).
    """
    pk = prior_kwargs
    extra = {} if slopes is None else {"slopes": slopes}
    theta_se = np.asarray(theta)
    cov, pd, gn, se_backend = None, False, None, None
    src = "polish" if source == "auto" else source
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if src == "polish":
            theta_se, cov, pd, gn, se_backend = polished_cov(
                theta, data, p, q, pk, use_jax=use_jax, hess_method=hess_method,
                **extra)
        elif src == "hess_inv":
            hi = (result or {}).get("hess_inv")
            if hi is not None:
                cov = np.asarray(hi, dtype=float)
                cov = 0.5 * (cov + cov.T)
                pd = bool(np.all(np.linalg.eigvalsh(cov) > 0))
                se_backend = "bfgs_hess_inv"
        if cov is None:    # "exact", or hess_inv unavailable (e.g. L-BFGS-B)
            cov, pd = mle_cov(theta_se, data, p, q, pk, use_jax=use_jax, **extra)
            se_backend = "fd_approx_mle_cov"
    return dict(theta_se=np.asarray(theta_se), cov=cov, pd=bool(pd),
                se_backend=se_backend, grad_norm_map=gn)
