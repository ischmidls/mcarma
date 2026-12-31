"""Fit diagnostics: Hessian eigenvalues and positive definiteness, Kalman
innovations, and the innovation and ACF plots of the SDSS pipeline. Moved from
mcarma.model_utils in 0.4.0.
"""

import logging
from typing import Optional, List, Dict, Any

import numpy as np

from mcarma.observation import ObservationData
from mcarma.kalman import loglik

# Internal module: nothing here is on the docs site (tests/test_public_api.py).
__all__ = []

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hessian analysis: positive definiteness & eigenvalues
# ---------------------------------------------------------------------------
def _neg_loglik_wrapper(data: ObservationData):
    """Return a callable that computes the negative log‑likelihood for a theta."""
    def neg_ll(theta: np.ndarray) -> float:
        try:
            return -loglik(data, theta)
        except Exception:
            return np.inf
    return neg_ll


def _hessian_from_bfgs_inv(result: Dict) -> Optional[np.ndarray]:
    """Tier 1: Invert the stored BFGS inverse Hessian."""
    hess_inv = result.get("hess_inv")
    if hess_inv is not None and isinstance(hess_inv, np.ndarray):
        try:
            return np.linalg.inv(hess_inv)
        except Exception:
            pass
    return None


def _hessian_from_numdifftools(neg_ll, theta: np.ndarray) -> Optional[np.ndarray]:
    """Tier 2: Richardson‑extrapolated Hessian via numdifftools."""
    try:
        import numdifftools as nd
        hess_fn = nd.Hessian(neg_ll, method="central", step_ratio=2.0)
        H = hess_fn(theta)
        if np.all(np.isfinite(H)):
            return H
    except Exception:
        pass
    return None


def _hessian_from_manual_fd(neg_ll, theta: np.ndarray, eps: float = 1e-4) -> Optional[np.ndarray]:
    """Tier 3: Central finite differences with adaptive step."""
    n = len(theta)
    h = np.where(np.abs(theta) > 1.0, eps * np.abs(theta), eps)
    try:
        H = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                ei = np.zeros(n); ei[i] = h[i]
                ej = np.zeros(n); ej[j] = h[j]
                fpp = neg_ll(theta + ei + ej)
                fpm = neg_ll(theta + ei - ej)
                fmp = neg_ll(theta - ei + ej)
                fmm = neg_ll(theta - ei - ej)
                if not np.all(np.isfinite([fpp, fpm, fmp, fmm])):
                    return None
                H[i, j] = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j])
                H[j, i] = H[i, j]
        return H
    except Exception:
        return None


def compute_hessian_eigenvalues(
    data: ObservationData,
    result: Dict[str, Any],
    verbose: bool = False
) -> Optional[np.ndarray]:
    """
    Compute eigenvalues of the Hessian of the negative log‑likelihood at MLE.

    Uses the same three‑tier strategy as check_hessian_pd.
    Returns sorted eigenvalues (ascending) or None if all tiers fail.

    Parameters
    ----------
    data : ObservationData
        The light curve the model was fitted to.
    result : dict
        Fit result with ``theta`` (and, for tier 1, the BFGS inverse Hessian).
    verbose : bool
        Log which tier succeeded.
    """
    theta = result.get("theta")
    if theta is None:
        return None

    neg_ll = _neg_loglik_wrapper(data)

    # Tier 1
    H = _hessian_from_bfgs_inv(result)
    if H is not None:
        if verbose:
            _log.info("    [eigenvals] Tier 1 (BFGS inverse) succeeded.")
        return np.linalg.eigvalsh(0.5 * (H + H.T))

    # Tier 2
    H = _hessian_from_numdifftools(neg_ll, theta)
    if H is not None:
        if verbose:
            _log.info("    [eigenvals] Tier 2 (numdifftools) succeeded.")
        return np.linalg.eigvalsh(0.5 * (H + H.T))

    # Tier 3
    H = _hessian_from_manual_fd(neg_ll, theta)
    if H is not None:
        if verbose:
            _log.info("    [eigenvals] Tier 3 (manual FD) succeeded.")
        return np.linalg.eigvalsh(0.5 * (H + H.T))

    if verbose:
        _log.warning("    [eigenvals] All Hessian tiers failed.")
    return None


def check_hessian_pd(data: ObservationData, result: Dict[str, Any]) -> Optional[bool]:
    """
    Assess positive‑definiteness of the Hessian at the MLE using three tiers.

    Parameters
    ----------
    data : ObservationData
        The light curve the model was fitted to.
    result : dict
        Fit result, passed to `compute_hessian_eigenvalues`.

    Returns
    -------
    True  : Hessian is numerically positive definite
    False : at least one non‑positive eigenvalue
    None  : Hessian could not be computed
    """
    eigvals = compute_hessian_eigenvalues(data, result, verbose=False)
    if eigvals is None:
        return None
    return bool(np.all(eigvals > 0.0))


# ---------------------------------------------------------------------------
# Diagnostic plots (if matplotlib is available)
# ---------------------------------------------------------------------------
def kalman_innovations(data: ObservationData, result: Dict) -> np.ndarray:
    """Compute standardised Kalman innovations for the fitted model.

    Parameters
    ----------
    data : ObservationData
        The light curve the model was fitted to.
    result : dict
        Fit result with the state-space matrices ``F``, ``G``, ``H``, the
        driving covariance ``Sigma`` and the band means ``mu``.

    Returns
    -------
    ndarray of shape (n,)
        Innovation divided by its predicted standard deviation, per observation.
    """
    from mcarma.statespace import (stationary_cov, transition_and_noise,
                                   balance_state_space, stationary_init,
                                   floor_pd_relative)
    from scipy.linalg import expm

    F, G, H_mat = result["F"], result["G"], result["H"]
    Sigma = result["Sigma"]
    mu = result["mu"]
    state_dim = F.shape[0]
    n = data.n
    p_order = state_dim // Sigma.shape[0]
    if p_order >= 3:     # balanced coordinates, as kalman.loglik (0.4.1)
        F, G, H_mat, _ = balance_state_space(F, G, H_mat, Sigma.shape[0])

    C_eff = np.array([data.C_list[k] @ H_mat for k in range(n)])[:, 0, :]
    mu_sc = np.array([(data.C_list[k] @ mu)[0, 0] for k in range(n)])
    R_sc = np.array([data.R_list[k][0, 0] for k in range(n)])

    x = np.zeros(state_dim)
    P = (stationary_init(F, G, Sigma, p_order) if p_order >= 3
         else stationary_cov(F, G, Sigma))
    P0 = P
    innovations = np.zeros(n)
    S_vals = np.zeros(n)

    for k in range(n):
        if k > 0:
            dt = data.t_obs[k] - data.t_obs[k - 1]
            if p_order >= 3:
                Phi = expm(F * dt)
                Qd = floor_pd_relative(P0 - Phi @ P0 @ Phi.T)
            else:
                Phi, Qd = transition_and_noise(F, G, Sigma, dt)
            x = Phi @ x
            P = Phi @ P @ Phi.T + Qd
            P = 0.5 * (P + P.T)
        c = C_eff[k]
        Pc = P @ c
        S = float(c @ Pc) + R_sc[k]
        v = data.y_obs[k] - (mu_sc[k] + c @ x)
        K = Pc / max(S, 1e-30)
        x = x + K * v
        IKC = np.eye(state_dim) - np.outer(K, c)
        P = IKC @ P @ IKC.T + R_sc[k] * np.outer(K, K)
        P = 0.5 * (P + P.T)
        innovations[k] = v
        S_vals[k] = S

    return innovations / np.sqrt(np.maximum(S_vals, 1e-30))


def make_diagnostic_plots(
    data: ObservationData,
    result: Dict,
    p: int, q: int,
    out_prefix: str,
    y_raw: Optional[np.ndarray] = None,
    trend_info: Optional[List[Dict]] = None
) -> None:
    """Save light curve + innovation scatter plot and ACF plot.

    Parameters
    ----------
    data : ObservationData
        The light curve the model was fitted to.
    result : dict
        Fit result, as for `kalman_innovations`.
    p, q : int
        AR and MA orders (used in titles).
    out_prefix : str
        Path prefix; writes ``{out_prefix}_innovations.png`` and
        ``{out_prefix}_acf.png``.
    y_raw : ndarray of shape (n,) or None
        Observations before detrending; with ``trend_info`` the plot overlays
        the fitted trend.
    trend_info : list of dict or None
        Per-band trend description read by ``eval_trend``.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from statsmodels.tsa.stattools import acf as sm_acf
    except ImportError as e:
        _log.warning(f"    [warn] Cannot produce plots ({e})")
        return

    try:
        std_innov = kalman_innovations(data, result)
    except Exception as e:
        _log.warning(f"    [warn] Innovation computation failed: {e}")
        return

    band = data.band
    t_obs = data.t_obs
    y_det = data.y_obs
    cmap = plt.cm.tab10
    from fits.process_quasars.data_utils import BAND_LABELS, eval_trend  # avoid circular import

    has_trend = (y_raw is not None) and (trend_info is not None)
    n_rows = 3 if has_trend else 2
    fig_height = 3.5 * n_rows

    fig, axes = plt.subplots(n_rows, 1, figsize=(12, fig_height),
                             sharex=True, constrained_layout=True)
    if n_rows == 1:
        axes = [axes]

    row_idx = 0
    if has_trend:
        ax = axes[row_idx]; row_idx += 1
        for b in range(len(BAND_LABELS)):
            mask = band == b
            if not np.any(mask):
                continue
            color = cmap(b / len(BAND_LABELS))
            t_b = t_obs[mask]
            y_b = y_raw[mask]
            ax.scatter(t_b, y_b, s=4, alpha=0.5, color=color,
                       label=BAND_LABELS[b])
            t_fine = np.linspace(t_b.min(), t_b.max(), 400)
            tr_fine = eval_trend(t_fine, trend_info[b])
            ax.plot(t_fine, tr_fine, color=color, lw=1.2, alpha=0.85, linestyle="--")
        ax.invert_yaxis()
        ax.set_ylabel("Magnitude (raw)")
        ax.set_title(f"Raw light curve + polynomial trend — MCARMA({p},{q})")
        ax.legend(fontsize=8, ncol=len(BAND_LABELS), loc="upper right")
        ax.grid(True, alpha=0.25)

    ax = axes[row_idx]; row_idx += 1
    for b in range(len(BAND_LABELS)):
        mask = band == b
        if not np.any(mask):
            continue
        ax.scatter(t_obs[mask], y_det[mask], s=4, alpha=0.5,
                   color=cmap(b / len(BAND_LABELS)), label=BAND_LABELS[b])
    ax.axhline(0.0, color="k", lw=0.7, linestyle="--")
    ax.set_ylabel("Magnitude (centered)")
    ax.set_title("Mean-centered observations")
    ax.legend(fontsize=8, ncol=len(BAND_LABELS), loc="upper right")
    ax.grid(True, alpha=0.25)

    ax = axes[row_idx]; row_idx += 1
    for b in range(len(BAND_LABELS)):
        mask = band == b
        if not np.any(mask):
            continue
        ax.scatter(t_obs[mask], std_innov[mask], s=5, alpha=0.6,
                   color=cmap(b / len(BAND_LABELS)), label=BAND_LABELS[b])
    ax.axhline(0.0, color="k", lw=0.8, linestyle="--")
    ax.axhline(2.0, color="grey", lw=0.6, linestyle=":")
    ax.axhline(-2.0, color="grey", lw=0.6, linestyle=":")
    ax.set_xlabel("MJD")
    ax.set_ylabel(r"$v_k / \sqrt{S_k}$")
    ax.set_title("Standardised Kalman innovations")
    ax.legend(fontsize=8, ncol=len(BAND_LABELS), loc="upper right")
    ax.grid(True, alpha=0.25)

    fig.savefig(f"{out_prefix}_innovations.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ACF plot
    n_lags = 30
    fig2, axes2 = plt.subplots(1, len(BAND_LABELS), figsize=(16, 3), sharey=True)
    for b in range(len(BAND_LABELS)):
        ax = axes2[b]
        mask = band == b
        resid_b = std_innov[mask]
        if len(resid_b) < n_lags + 2:
            ax.set_title(f"{BAND_LABELS[b]}\n(too few obs)")
            continue
        try:
            acf_vals, ci = sm_acf(resid_b, nlags=n_lags, alpha=0.05, fft=True)
            lags = np.arange(len(acf_vals))
            ax.bar(lags, acf_vals, color=cmap(b / len(BAND_LABELS)), alpha=0.7)
            ax.fill_between(lags, ci[:, 0] - acf_vals, ci[:, 1] - acf_vals,
                            alpha=0.2, color=cmap(b / len(BAND_LABELS)))
            ax.axhline(0, color="k", lw=0.8)
        except Exception as exc:
            ax.set_title(f"{BAND_LABELS[b]}\nACF failed: {exc}")
            continue
        ax.set_title(BAND_LABELS[b])
        ax.set_ylim(-1, 1)
        ax.set_xlabel("Lag")
        ax.grid(True, alpha=0.2)
    axes2[0].set_ylabel("ACF")
    plt.suptitle(f"Innovations ACF — MCARMA({p},{q})", fontsize=11)
    plt.tight_layout()
    fig2.savefig(f"{out_prefix}_acf.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log.info(f"    Saved {out_prefix}_innovations.png and {out_prefix}_acf.png")
