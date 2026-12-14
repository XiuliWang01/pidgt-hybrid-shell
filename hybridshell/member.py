"""Member resistance checks (Equation (5)).

Flexural buckling follows the Eurocode 9 / EN 1993-1-1 format
chi = 1 / (phi + sqrt(phi^2 - lam^2)), phi = 0.5 (1 + alpha (lam - lam0) + lam^2).
The effective length factor is obtained from the two end-fixity factors with
the non-sway approximation of ENV 1993-1-1 Annex E, using distribution
factors eta = 1 - gamma.
"""
from __future__ import annotations

import numpy as np


def effective_length_factor(gamma_s, gamma_t):
    e1 = 1.0 - np.clip(gamma_s, 0.0, 1.0)
    e2 = 1.0 - np.clip(gamma_t, 0.0, 1.0)
    return (1.0 + 0.145 * (e1 + e2) - 0.265 * e1 * e2) / (
        2.0 - 0.364 * (e1 + e2) - 0.247 * e1 * e2)


def buckling_reduction(lam_bar, alpha, lambda0):
    lam_bar = np.asarray(lam_bar, float)
    phi = 0.5 * (1.0 + alpha * (lam_bar - lambda0) + lam_bar ** 2)
    chi = 1.0 / (phi + np.sqrt(np.maximum(phi ** 2 - lam_bar ** 2, 0.0)))
    return np.where(lam_bar <= lambda0, 1.0, np.minimum(chi, 1.0))


def chi_factor(props, gamma_s, gamma_t):
    """Buckling reduction factor chi_e(gamma_s, gamma_t) of every member."""
    K = effective_length_factor(gamma_s, gamma_t)
    lam = K * props["L"] / props["i_min"]
    lam_bar = lam / (np.pi * np.sqrt(props["E"] / props["fy"]))
    return buckling_reduction(lam_bar, props["alpha"], props["lambda0"])


def axial_resistance(props, chi, N):
    """Axial resistance N_u used in Equations (3) and (5): buckling resistance
    in compression and tensile resistance in tension."""
    N_rd = props["A"] * props["fy"]
    return np.where(N < 0.0, chi * N_rd, N_rd)


def failure_index(props, end_forces, gamma_s, gamma_t, xi_y=1.0, xi_z=1.0):
    """Equation (5).

    ``end_forces`` are local member end forces (E, 12) in the order
    [Fx, Fy, Fz, Mx, My, Mz] at the start followed by the end.
    Returns eta, chi, the axial force N (tension positive), the axial
    resistance N_u and a boolean failure flag.
    """
    N = end_forces[:, 6]
    My = np.maximum(np.abs(end_forces[:, 4]), np.abs(end_forces[:, 10]))
    Mz = np.maximum(np.abs(end_forces[:, 5]), np.abs(end_forces[:, 11]))
    chi = chi_factor(props, gamma_s, gamma_t)
    N_u = axial_resistance(props, chi, N)
    My_rd = props["Wy"] * props["fy"]
    Mz_rd = props["Wz"] * props["fy"]
    eta = np.abs(N) / N_u + (My / My_rd) ** xi_y + (Mz / Mz_rd) ** xi_z
    eps = (np.abs(N) / (props["E"] * props["A"]) + My / (props["E"] * props["Wy"])
           + Mz / (props["E"] * props["Wz"]))
    failed = (eta >= 1.0) | ((N > 0.0) & (eps >= props["eps_f"]))
    return eta, chi, N, N_u, failed
