"""Map fitted parameters back to the quantities a reader wants to see.

The optimizer works in an unconstrained vector `theta` whose covariance block
is a log-Cholesky packing: off-diagonal entries of L are stored directly, while
each diagonal entry is stored as `log(L_ii**2)`, i.e. the log variance. Nothing
outside the optimizer wants to read that. These helpers undo the packing and
carry standard errors across with it:

  * `chol_theta_to_sigma`  -- packed theta block   -> (L, Sigma)
  * `sigma_to_var_corr`    -- Sigma                -> (variances, correlations)
  * `coherence`            -- Sigma                -> squared coherence per band pair
  * `timescales`           -- theta                -> AR roots, MA zeros, timescales
  * `chol_jacobian`        -- d Sigma / d theta, for the delta method
  * `propagate_sigma_se`   -- cov(theta) block     -> SEs on Sigma entries

The log-variance convention is the one place this package has been bitten
before: a factor of 2 between `theta_ii` and `2*log L_ii` made the Sigma soft
box bind about 100x too high and collapsed multivariate coverage. Anything that
reads or writes the Cholesky block should go through this module rather than
re-deriving the packing.
"""

import numpy as np

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = [
    "chol_theta_to_sigma",
    "coherence",
    "propagate_sigma_se",
    "sigma_to_var_corr",
    "timescales",
]


def chol_theta_to_sigma(theta_chol, d):
    """
    Rebuild the Cholesky factor and Sigma from the packed Cholesky block of theta.

    Parameters
    ----------
    theta_chol : array_like of shape (d (d + 1) / 2,)
        The Cholesky block of theta, in ``np.tril_indices(d)`` order. Diagonal
        entries are stored as ``log L_ii^2``; off-diagonal entries are stored raw.
    d : int
        Number of bands.

    Returns
    -------
    L : ndarray of shape (d, d)
        Lower-triangular Cholesky factor with positive diagonal.
    Sigma : ndarray of shape (d, d)
        Driving covariance ``L @ L.T``.
    """
    L = np.zeros((d, d))
    rows, cols = np.tril_indices(d)
    n_chol = d * (d + 1) // 2
    for k in range(n_chol):
        i, j = int(rows[k]), int(cols[k])
        L[i, j] = np.exp(0.5 * theta_chol[k]) if i == j else theta_chol[k]
    Sigma = L @ L.T
    return L, Sigma


def sigma_to_var_corr(Sigma):
    """Split a driving covariance into variances and correlations.

    Parameters
    ----------
    Sigma : ndarray of shape (d, d)
        Covariance of the Wiener drivers, e.g. ``fit(...)["Sigma"]``.

    Returns
    -------
    var : ndarray of shape (d,)
        Driving variance of each band, the diagonal of ``Sigma``.
    corr : ndarray of shape (d, d)
        Driving correlations ``rho_jl = Sigma_jl / sqrt(Sigma_jj Sigma_ll)``.
    """
    var  = np.diag(Sigma)
    std  = np.sqrt(var)
    corr = Sigma / np.outer(std, std)
    return var, corr


def coherence(Sigma):
    """Squared coherence between every pair of bands.

    The AR and MA coefficient matrices are diagonal, so band ``j``'s transfer
    function ``h_j(omega)`` multiplies the cross-spectrum as
    ``P_jl(omega) = h_j(omega) conj(h_l(omega)) Sigma_jl``. The squared
    coherence ``|P_jl|^2 / (P_jj P_ll)`` therefore does not depend on
    frequency and equals the squared driving correlation ``rho_jl^2``.

    Parameters
    ----------
    Sigma : ndarray of shape (d, d)
        Covariance of the Wiener drivers.

    Returns
    -------
    ndarray of shape (d, d)
        ``gamma^2_jl``, with ones on the diagonal.
    """
    return sigma_to_var_corr(np.asarray(Sigma, float))[1] ** 2


def timescales(theta, d, p, q):
    """AR roots, MA zeros and their timescales for each band.

    Band ``b``'s AR polynomial is ``a_b(s) = s^p + ... `` and its MA
    polynomial is ``b_b(s) = 1 + m_1 s + ... + m_q s^q``. A root ``r`` of
    either has decay timescale ``1/|Re r|`` in the time unit of the data
    (days for the light curves in the papers); a complex AR pair also has
    an oscillation period ``2 pi / |Im r|``. For MCARMA(p, 1) the MA zero is
    at ``-1/m_1``, so its timescale is ``m_1`` itself.

    Parameters
    ----------
    theta : ndarray
        A fitted parameter vector, ``fit(...)["theta"]``. Any trailing
        ``mu`` block is ignored.
    d, p, q : int
        Number of bands and the model order.

    Returns
    -------
    dict
        ``ar_roots`` (d, p) complex, sorted slow first; ``tau_ar`` (d, p),
        ``1/|Re|`` of each AR root, so ``tau_ar[:, 0]`` is each band's slow
        timescale; ``period_ar`` (d, p), ``2 pi/|Im|`` (inf for a real root);
        ``ma_roots`` (d, q) complex and ``tau_ma`` (d, q), the same for the MA
        zeros (empty when ``q == 0``).
    """
    from .parametrization import unpack_params_jones, ma_polynomial
    from .parameters import expand_jones_to_coeffs

    n_carma = d * p + d * q + d * (d + 1) // 2
    ar, ma, _ = unpack_params_jones(np.asarray(theta, float)[:n_carma], d, p, q)
    ar_roots = np.zeros((d, p), complex)
    ma_roots = np.zeros((d, q), complex)
    for b in range(d):
        r = np.roots(expand_jones_to_coeffs(ar[b], p)).astype(complex)
        ar_roots[b] = r[np.argsort(np.abs(r.real), kind="stable")]
        if q:
            # The MA polynomial m(s) = 1 + m_1 s + ... + m_q s^q (ma_polynomial,
            # as in build_state_space). Its zeros are the reciprocals of the
            # roots of the reversed polynomial [1, m_1, ..., m_q], which
            # always has q finite roots. A fitted MA coefficient can
            # underflow to 0 (the MA term vanished); the zero is then at
            # infinity and its timescale is 0. (Before 0.4.1 this used the
            # monic product, which is right only for q <= 1.)
            c = ma_polynomial(ma[b], q)[::-1]
            w = np.roots(c).astype(complex)
            with np.errstate(divide="ignore", invalid="ignore"):
                z = np.where(w == 0, complex(-np.inf, 0.0), 1.0 / w)
            ma_roots[b] = z[np.argsort(np.abs(z.real), kind="stable")]
    with np.errstate(divide="ignore"):
        return {
            "ar_roots": ar_roots,
            "tau_ar": 1.0 / np.abs(ar_roots.real),
            "period_ar": 2 * np.pi / np.abs(ar_roots.imag),
            "ma_roots": ma_roots,
            "tau_ma": 1.0 / np.abs(ma_roots.real),
        }


def chol_jacobian(theta_chol, d):
    """
    Jacobian J of shape (n_chol, n_chol) where
        J[a, k] = d(Sigma_ij) / d(theta_k)
    with (i,j) and (k -> mn) both indexed by tril_indices(d).

    Uses the log-variance convention: theta_k = log(L_mm^2) for diagonal entries.
    d(Sigma_ij)/d(L_mn) = L_jn * 1_{i=m} + L_in * 1_{j=m}  (lower-tri only)
    d(Sigma_ij)/d(theta_k) = d(Sigma_ij)/d(L_mm) * 0.5 * L_mm

    ``theta_chol`` is the Cholesky block of theta, of length
    ``n_chol = d(d+1)/2`` in ``tril_indices(d)`` order, and ``d`` the number of
    bands.
    """
    L, Sigma = chol_theta_to_sigma(theta_chol, d)
    rows, cols = np.tril_indices(d)
    n_chol = len(rows)

    J = np.zeros((n_chol, n_chol))
    for a in range(n_chol):
        i, j = int(rows[a]), int(cols[a])   # Sigma entry (i,j), i>=j
        for k in range(n_chol):
            m, n = int(rows[k]), int(cols[k])   # theta entry -> L[m,n]
            # d(Sigma_ij)/d(L_mn):
            # Sigma_ij = sum_r L_ir L_jr  (r <= min(i,j))
            # nonzero iff (m==i and n<=i) or (m==j and n<=j)
            dS = 0.0
            if m == i and n <= i:
                dS += L[j, n]
            if m == j and n <= j:
                dS += L[i, n]
            # chain rule for log-variance diagonal
            if m == n:   # diagonal entry: theta = log(L_mm^2)
                dS *= 0.5 * L[m, m]
            J[a, k] = dS
    return J


def propagate_sigma_se(theta_chol, cov_theta_chol, d):
    """
    Delta-method standard errors for the entries of Sigma.

    Maps the covariance of the packed Cholesky block of theta to Sigma with the
    Jacobian of ``theta_chol -> vech(Sigma)`` (``chol_jacobian``).

    Parameters
    ----------
    theta_chol : array_like of shape (d (d + 1) / 2,)
        The Cholesky block of the fitted theta (see ``chol_theta_to_sigma``).
    cov_theta_chol : ndarray of shape (d (d + 1) / 2, d (d + 1) / 2)
        Covariance of ``theta_chol``, usually the matching block of the inverse
        Hessian from ``standard_errors``.
    d : int
        Number of bands.

    Returns
    -------
    Sigma : ndarray of shape (d, d)
        Driving covariance at ``theta_chol``.
    se_sigma : ndarray of shape (d, d)
        Symmetric matrix of standard errors, one per entry of Sigma.
    var_sigma : ndarray of shape (d,)
        Driving variance of each band, the diagonal of Sigma.
    se_var : ndarray of shape (d,)
        Standard error of each entry of ``var_sigma``.
    corr : ndarray of shape (d, d)
        Correlation matrix of the drivers, from ``sigma_to_var_corr``.
    """
    J = chol_jacobian(theta_chol, d)
    cov_sigma_vec = J @ cov_theta_chol @ J.T   # (n_chol, n_chol)

    _, Sigma = chol_theta_to_sigma(theta_chol, d)
    rows, cols = np.tril_indices(d)

    se_sigma = np.zeros((d, d))
    for a in range(len(rows)):
        i, j = int(rows[a]), int(cols[a])
        se_sigma[i, j] = np.sqrt(max(cov_sigma_vec[a, a], 0.0))
        se_sigma[j, i] = se_sigma[i, j]

    var_sigma, corr = sigma_to_var_corr(Sigma)
    # SE of variances = SE of diagonal Sigma entries
    diag_idx = [k for k, (i, j) in enumerate(zip(rows, cols)) if i == j]
    se_var = np.array([se_sigma[int(rows[k]), int(rows[k])] for k in diag_idx])

    return Sigma, se_sigma, var_sigma, se_var, corr