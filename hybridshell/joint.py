"""Semi-rigid joint model with damage (Equations (2)-(4)).

All functions are vectorised over joints and work with numpy arrays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit

D_CAP = 0.999


@dataclass(frozen=True)
class JointParams:
    k0: float       # initial rotational stiffness, kN m/rad
    Mu: float       # ultimate moment, kN m
    n: float        # shape parameter of the power model
    theta_u: float  # ultimate rotation, rad
    beta: float     # energy weight of the Park-Ang type index

    @property
    def theta0(self) -> float:
        return self.Mu / self.k0

    def scaled(self, k_factor: float = 1.0, m_factor: float = 1.0) -> "JointParams":
        return JointParams(self.k0 * k_factor, self.Mu * m_factor, self.n,
                           self.theta_u, self.beta)


def power_moment(theta, k0, Mu, n, D=0.0):
    """Equation (2): M = (1-D) k0 theta / [1 + (|theta|/theta0)^n]^(1/n)."""
    theta = np.asarray(theta, float)
    theta0 = Mu / k0
    return (1.0 - D) * k0 * theta / (1.0 + (np.abs(theta) / theta0) ** n) ** (1.0 / n)


def power_rotation(M, k0, Mu, n, D=0.0, m_cap=0.999):
    """Inverse of Equation (2) for |M| < (1-D) Mu."""
    M = np.asarray(M, float)
    mu_eff = np.maximum((1.0 - D) * Mu, 1e-12)
    m = np.clip(np.abs(M) / mu_eff, 0.0, m_cap)
    t = m / (1.0 - m ** n) ** (1.0 / n)
    return np.sign(M) * t * Mu / k0


def power_secant(theta, k0, Mu, n, D=0.0):
    """Secant stiffness M/theta of Equation (2)."""
    theta = np.abs(np.asarray(theta, float))
    theta0 = Mu / k0
    return (1.0 - D) * k0 / (1.0 + (theta / theta0) ** n) ** (1.0 / n)


def power_energy(theta, k0, Mu, n, D=0.0, n_int: int = 32):
    """Integral of M d(theta) from 0 to |theta| along Equation (2)."""
    theta = np.abs(np.asarray(theta, float))
    s = np.linspace(0.0, 1.0, n_int)
    th = theta[..., None] * s
    m = power_moment(th, np.asarray(k0)[..., None], np.asarray(Mu)[..., None],
                     np.asarray(n)[..., None], np.asarray(D)[..., None])
    return np.trapezoid(m, th, axis=-1)


def hysteretic_energy(theta_max, k0, Mu, n, D=0.0):
    """Energy dissipated by a monotonic excursion to ``theta_max`` and elastic
    unloading with the damaged initial stiffness."""
    total = power_energy(theta_max, k0, Mu, n, D)
    m = power_moment(theta_max, k0, Mu, n, D)
    k_unload = np.maximum((1.0 - D) * k0, 1e-12)
    return np.maximum(total - 0.5 * m ** 2 / k_unload, 0.0)


def park_ang_term(theta_max, E_h, Mu, theta_u, beta):
    """First two terms of Equation (3)."""
    return theta_max / theta_u + beta * E_h / (Mu * theta_u)


def coupling_term(N_fail, N_u, lam_c):
    """Third term of Equation (3) for one failed member framing into a joint."""
    return lam_c * np.abs(N_fail) / np.maximum(N_u, 1e-12)


def update_damage(pa_prev, pa_stage, c_total):
    """Equation (3) written incrementally: the Park-Ang part is cumulative
    (monotone in theta_max and E_h) and the coupling part is a running sum."""
    pa = np.maximum(pa_prev, pa_stage)
    return pa, np.minimum(1.0, pa + c_total)


def fixity_factor(EI, L, k0, D):
    """Equation (4): end-fixity factor of a member end."""
    D = np.minimum(np.asarray(D, float), D_CAP)
    return 1.0 / (1.0 + 3.0 * EI / ((1.0 - D) * k0 * L))


def fit_power_model(theta, M, p0=None):
    """Least-squares fit of (k0, Mu, n) of Equation (2) to a measured curve.

    Returns the parameters and the coefficient of determination R^2.
    """
    theta = np.asarray(theta, float)
    M = np.asarray(M, float)
    if p0 is None:
        k_guess = np.polyfit(theta[: max(3, len(theta) // 10)],
                             M[: max(3, len(theta) // 10)], 1)[0]
        p0 = (max(k_guess, 1e-6), 1.1 * np.max(np.abs(M)), 1.5)

    def f(t, k0, Mu, n):
        return power_moment(t, k0, Mu, n)

    popt, _ = curve_fit(f, theta, M, p0=p0, bounds=([1e-9, 1e-9, 0.3], [np.inf, np.inf, 20.0]),
                        maxfev=20000)
    pred = f(theta, *popt)
    r2 = 1.0 - np.sum((M - pred) ** 2) / np.sum((M - M.mean()) ** 2)
    return {"k0": popt[0], "Mu": popt[1], "n": popt[2], "r2": r2}
