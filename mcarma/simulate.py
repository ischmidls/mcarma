"""
mcarma/simulate.py
==================
Exact discrete-time simulation and power spectral density computation for MCARMA processes.

It shares unpack_params_jones / build_state_space / statespace with the
likelihood, so simulate and fit use the same conventions by construction.

Returns
-------
simulate() now returns a SimResult dataclass that bundles the simulated
ObservationData together with the true parameter vector (theta_true), p, and q.
This makes true parameters available to any downstream script without
reconstruction.  The ObservationData is accessible via SimResult.data.

Usage
-----
    from mcarma.simulate import simulate, SimResult, mcarma_psd

    sim = simulate(theta, data, p, q)
    sim.data        # ObservationData with simulated y_obs
    sim.theta_true  # exact theta vector used to generate the data
    sim.p, sim.q    # model orders
"""

import numpy as np
from scipy.linalg import expm
from dataclasses import dataclass
from .parametrization import unpack_params_jones, build_state_space
from .statespace import (stationary_cov, transition_and_noise,
                         balance_state_space, stationary_init, floor_pd_relative)
from .observation import ObservationData

# The public API: the names the docs site documents (tests/test_public_api.py).
__all__ = ["mcarma_psd", "SimResult", "simulate"]


@dataclass
class SimResult:
    """
    Container returned by ``simulate``.

    Attributes
    ----------
    data : ObservationData
        Simulated observations. ``t_obs``, ``band`` and ``R`` are those of the
        input template; ``y_obs`` holds the draws.
    theta_true : ndarray
        The parameter vector ``[AR | MA | Cholesky | mu]`` that generated the
        data, stored so the truth needs no reconstruction (the sign of a
        Cholesky factor is not unique).
    p : int
        AR order used for generation.
    q : int
        MA order used for generation.
    """
    data:        ObservationData
    theta_true:  np.ndarray
    p:           int
    q:           int


def simulate(theta, data, p, q, initial_state="stationary", seed=None):
    """
    Simulate an MCARMA(p, q) light curve at the times and bands of ``data``.

    Uses exact discrete-time transitions, so irregular times are handled
    exactly.

    Model:

        dZ(t) = F Z(t) dt + G dB(t),   Cov(dB) = Sigma dt
        Y_k   = C_k (mu + H Z_k) + eps_k,   eps_k ~ N(0, R_k)

    Parameters
    ----------
    theta : ndarray
        Parameter vector ``[AR | MA | Cholesky | mu]``, as ``fit`` returns it.
    data : ObservationData
        Template that supplies the times, bands, measurement variances and d.
        Its ``y_obs`` is ignored.
    p : int
        AR order.
    q : int
        MA order.
    initial_state : Literal["stationary", "zero"] or ndarray, default "stationary"
        Starting state: a draw from the stationary distribution, the zero
        vector, or a given state vector of length d p.
    seed : int or numpy.random.Generator, optional
        Seed for every random draw (initial state, process noise, measurement
        noise). The same seed gives the same light curve; None draws a new one.

    Returns
    -------
    SimResult
        The simulated data, the generating theta and the orders.

    Notes
    -----
    Before 2026-08-24 the process noise came from numpy's global stream, so the
    seed did not fix the trajectory. Data generated before that date cannot be
    reproduced from its recorded seed.
    """
    d = data.d
    n = data.n

    # --- Unpack parameters ---
    mu_vec      = theta[-d:].reshape(d, 1)
    theta_carma = theta[:-d]
    ar_factors, ma_factors, Sigma = unpack_params_jones(theta_carma, d, p, q)
    F, G, H, Sigma = build_state_space(ar_factors, ma_factors, Sigma, d, p, q)

    state_dim = F.shape[0]

    rng = np.random.default_rng(seed)

    # --- Initialise state ---
    # initial_state: "stationary" (default) draws x ~ N(0, P0);
    #                "zero" sets x = 0 (so initial observation equals mu plus obs noise)
    # p >= 3: simulate in balanced coordinates Z' = D Z (as kalman.loglik);
    # the observations H Z = H' Z' are the same process. p <= 2 is unchanged.
    balanced = p >= 3
    if balanced:
        F, G, H, D_bal = balance_state_space(F, G, H, d)
        P0 = stationary_init(F, G, Sigma, p)
    else:
        P0 = stationary_cov(F, G, Sigma)
    if initial_state == "stationary":
        x = rng.multivariate_normal(np.zeros(state_dim), P0)
    elif initial_state == "zero":
        x = np.zeros(state_dim)
    else:
        # allow user to pass an explicit initial state vector
        try:
            x = np.asarray(initial_state, dtype=float).reshape(state_dim)
        except Exception:
            raise ValueError("initial_state must be 'stationary', 'zero', or a state vector of length state_dim")
        if balanced:
            x = D_bal * x

    # --- Simulate state trajectory ---
    t_obs = data.t_obs
    y_sim = np.zeros(n)

    for k in range(n):
        if k > 0:
            dt       = t_obs[k] - t_obs[k - 1]
            if balanced:
                Phi = expm(F * dt)
                Qd  = floor_pd_relative(P0 - Phi @ P0 @ Phi.T)
            else:
                Phi, Qd  = transition_and_noise(F, G, Sigma, dt)
            noise    = rng.multivariate_normal(np.zeros(state_dim), Qd)
            x        = Phi @ x + noise

        Ck     = data.C_list[k]
        Rk     = data.R_list[k][0, 0]
        mu_k   = (Ck @ mu_vec)[0, 0]
        y_hat  = mu_k + (Ck @ H @ x.reshape(-1, 1))[0, 0]
        y_sim[k] = y_hat + rng.normal(scale=np.sqrt(Rk))

    R_flat = np.array([data.R_list[k][0, 0] for k in range(n)])
    sim_data = ObservationData(
        t_obs = data.t_obs,
        y_obs = y_sim,
        band  = data.band,
        R     = R_flat,
        d     = d,
    )

    return SimResult(
        data       = sim_data,
        theta_true = theta.copy(),
        p          = p,
        q          = q,
    )


# ---------------------------------------------------------------------------
# Pole-zero distance helpers (Euclidean distance in complex plane)
# ---------------------------------------------------------------------------

def _factors_to_roots(band_factors):
    """
    Convert a list of Jones factor tuples for one band to complex roots.

    Jones factor conventions (matching parametrization.unpack_params_jones):
      Linear  : (a,)       → root at -a  (real)
      Quadratic: (a1, a2) → roots at -a1/2 ± i*sqrt(a2 - (a1/2)^2)
    """
    roots = []
    for f in band_factors:
        if len(f) == 1:
            roots.append(complex(-f[0], 0.0))
        else:
            a1, a2 = f[0], f[1]
            re_root = -a1 / 2.0
            disc    = a2 - (a1 / 2.0) ** 2
            im_root = np.sqrt(max(disc, 0.0))
            roots.append(complex(re_root,  im_root))
            roots.append(complex(re_root, -im_root))
    return roots



# ---------------------------------------------------------------------------
# PSD
# ---------------------------------------------------------------------------

def mcarma_psd(F, G, H, Sigma, freqs):
    """
    Matrix-valued power spectral density of an MCARMA(p, q) process.

    Evaluates the state-space form

        P(omega) = H (i omega I - F)^-1 G Sigma G^T [(i omega I - F)^-1]^H H^T / (2 pi)

    at ``omega = 2 pi f`` for each frequency ``f`` in ``freqs``.

    Parameters
    ----------
    F : ndarray of shape (kp, kp)
        Drift matrix of the state equation, e.g. ``fit(...)["F"]``.
    G : ndarray of shape (kp, k)
        Input matrix that maps the k Wiener drivers into the state.
    H : ndarray of shape (k, kp)
        Observation matrix (carries the MA coefficients).
    Sigma : ndarray of shape (k, k)
        Covariance of the Wiener drivers, e.g. ``fit(...)["Sigma"]``.
    freqs : array_like of shape (m,)
        Frequencies in cycles per unit time (cycles per day for MJD times),
        not angular frequency.

    Returns
    -------
    ndarray of shape (m, k, k)
        Real part of the PSD matrix at each frequency. The diagonal holds each
        band's PSD; the off-diagonal entries are the cross-spectra.
    """
    state_dim = F.shape[0]
    k         = H.shape[0]
    I         = np.eye(state_dim)
    GSGt      = G @ Sigma @ G.T

    psd = np.zeros((len(freqs), k, k))
    for i, f in enumerate(freqs):
        omega = 2.0 * np.pi * f
        M     = np.linalg.solve((1j * omega) * I - F, np.eye(state_dim))
        S     = H @ M @ GSGt @ M.conj().T @ H.T
        psd[i] = np.real(S) / (2.0 * np.pi)

    return psd