"""Staged alternate-path analysis with bidirectional joint-member coupling.

Each stage solves the surviving structure twice:

* the residual (static) state under the gravity combination P, and
* the peak state under P + (1 - Omega) R_r, where R_r are the nodal forces
  that the members removed at the previous stage exerted on their joints
  (Equation (6) with psi = 1).  For a linear system Omega = 2 reproduces the
  peak of an instantaneous removal, u_0 + 2 (u_1 - u_0).

Member failure follows Equation (5) evaluated with the peak forces and the
end-fixity factors of Equation (4); joint damage follows Equation (3).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .frame import SpringState, global_end_forces, solve
from .joint import (coupling_term, fixity_factor, hysteretic_energy,
                    park_ang_term, power_energy)
from .member import failure_index
from .structure import ShellModel

COUPLING_MODES = ("rigid", "none", "j2m", "m2j", "bi")


@dataclass
class AnalysisOptions:
    coupling: str = "bi"          # M1 rigid, M2 none, M3 j2m, M4 m2j, M5 bi
    lambda_c: float = 0.35
    omega: float = 2.0
    max_stages: int = 12
    delta_c_ratio: float = 1.0 / 125.0
    delta_g_ratio: float = 1.0 / 20.0
    xi_y: float = 1.0
    xi_z: float = 1.0
    second_order: bool = True
    snap_threshold: float = 0.5      # mode amplitude defining a snapped joint
    exceed_threshold: float = 0.2    # mode amplitude counted as beyond delta_c
    global_fraction: float = 0.25    # share of snapped joints taken as global collapse


@dataclass
class StageRecord:
    alive: np.ndarray
    D: np.ndarray
    eta: np.ndarray
    gamma: np.ndarray
    u_in: np.ndarray
    R_in: np.ndarray
    E_in: float
    u_peak: np.ndarray
    u_res: np.ndarray
    D_next: np.ndarray
    f_peak: np.ndarray
    f_res: np.ndarray
    y_fail: np.ndarray
    seconds: float


@dataclass
class ScenarioResult:
    removed: int
    stages: list = field(default_factory=list)
    fail_stage: np.ndarray | None = None     # (E,) stage of failure, -1 if none
    joint_fail_stage: np.ndarray | None = None
    exceed: np.ndarray | None = None         # (N,) joints beyond delta_c
    collapse: bool = False
    RI: float = 1.0
    mode: str = "local"
    daf: float = 1.0
    seconds: float = 0.0


# ----------------------------------------------------------------- helpers

def member_energy(props, f):
    """Strain energy of members from their local end forces (E, 12)."""
    L, E, G = props["L"], props["E"], props["G"]
    N, T = f[:, 6], f[:, 9]
    U = N ** 2 * L / (2 * E * props["A"]) + T ** 2 * L / (2 * G * props["J"])
    U += L / (6 * E * props["Iy"]) * (f[:, 4] ** 2 - f[:, 4] * f[:, 10] + f[:, 10] ** 2)
    U += L / (6 * E * props["Iz"]) * (f[:, 5] ** 2 - f[:, 5] * f[:, 11] + f[:, 11] ** 2)
    return U


def end_params(model: ShellModel, key: str) -> np.ndarray:
    return model.jp[key][model.members]            # (E, 2)


def effective_damage(D_nodes, coupling):
    if coupling in ("rigid", "none"):
        return np.zeros_like(D_nodes)
    if coupling == "m2j":
        return np.where(D_nodes >= 1.0, 1.0, 0.0)
    return D_nodes


def springs_for(model: ShellModel, D_eff_nodes, coupling) -> SpringState:
    return SpringState(k0=end_params(model, "k0"), Mu=end_params(model, "Mu"),
                       n=end_params(model, "n"), D=D_eff_nodes[model.members],
                       rigid=(coupling == "rigid"))


def gamma_factors(model: ShellModel, D_eff_nodes, coupling):
    if coupling == "rigid":
        return np.ones((model.n_members, 2))
    EI = model.props["E"] * model.props["Iy"]
    L = model.props["L"]
    k0 = end_params(model, "k0")
    D = D_eff_nodes[model.members]
    return np.stack([fixity_factor(EI, L, k0[:, 0], D[:, 0]),
                     fixity_factor(EI, L, k0[:, 1], D[:, 1])], axis=1)


def joint_energy(model: ShellModel, spring_rot, D_nodes, alive):
    k0, Mu, n = end_params(model, "k0"), end_params(model, "Mu"), end_params(model, "n")
    D = np.minimum(D_nodes[model.members], 1.0)
    e = power_energy(spring_rot, k0, Mu, n, D)
    return float(e[alive].sum())


def classify(RI: float) -> str:
    if RI >= 0.90:
        return "local"
    if RI >= 0.80:
        return "regional"
    return "progressive"


def robustness_index(model: ShellModel, fail_stage, exceed) -> float:
    lost = fail_stage >= 0
    lost |= exceed[model.members[:, 0]] | exceed[model.members[:, 1]]
    L = model.props["L"]
    return float(1.0 - L[lost].sum() / L.sum())


# ------------------------------------------------------------- stage engine

@dataclass
class StageState:
    alive: np.ndarray
    D: np.ndarray
    PA: np.ndarray
    C: np.ndarray
    u: np.ndarray
    R: np.ndarray


def analyze_stage(model: ShellModel, st: StageState, opt: AnalysisOptions):
    """One stage of the alternate-path analysis.

    Returns a dictionary with the peak and residual responses, the failure
    index, the new failures, the updated damage terms and the stability flag.
    """
    D_eff = effective_damage(st.D, opt.coupling)
    springs = springs_for(model, D_eff, opt.coupling)
    load_peak = model.P + (1.0 - opt.omega) * st.R
    res = solve(model, st.alive, springs, model.P, opt.second_order)
    peak = solve(model, st.alive, springs, load_peak, opt.second_order)
    if opt.second_order and not (res.stable and peak.stable):
        # loss of stability inside a member is captured by Equation (5);
        # fall back to first-order equilibrium and keep only true mechanisms
        res = solve(model, st.alive, springs, model.P, False)
        peak = solve(model, st.alive, springs, load_peak, False)
    out = {"stable": res.stable and peak.stable, "peak": peak, "res": res}
    if not out["stable"]:
        # local snap-through: members framing into the joints that dominate
        # the unstable mode are lost together
        mode = peak.mode if peak.mode is not None else res.mode
        snapped = mode > opt.snap_threshold
        out["mode"] = mode
        out["new_fail"] = st.alive & (snapped[model.members[:, 0]] | snapped[model.members[:, 1]])
        return out

    gamma = gamma_factors(model, D_eff, opt.coupling)
    eta, chi, Nax, N_u, failed = failure_index(model.props, peak.forces, gamma[:, 0],
                                               gamma[:, 1], opt.xi_y, opt.xi_z)
    new_fail = failed & st.alive

    # joint damage, Equation (3)
    PA, C = st.PA.copy(), st.C.copy()
    if opt.coupling in ("j2m", "m2j", "bi"):
        th = np.abs(peak.spring_rot)
        th[~st.alive] = 0.0
        theta_max = np.zeros(model.n_nodes)
        np.maximum.at(theta_max, model.members[:, 0], th[:, 0])
        np.maximum.at(theta_max, model.members[:, 1], th[:, 1])
        Dj = np.minimum(st.D, 0.999)
        E_h = hysteretic_energy(theta_max, model.jp["k0"], model.jp["Mu"], model.jp["n"], Dj)
        pa_stage = park_ang_term(theta_max, E_h, model.jp["Mu"], model.jp["theta_u"],
                                 model.jp["beta"])
        PA = np.maximum(PA, pa_stage)
        if opt.coupling in ("m2j", "bi"):
            for e in np.where(new_fail)[0]:
                inc = coupling_term(Nax[e], N_u[e], opt.lambda_c)
                C[model.members[e, 0]] += inc
                C[model.members[e, 1]] += inc
    D_next = np.minimum(1.0, PA + C) if opt.coupling in ("j2m", "m2j", "bi") else st.D.copy()
    D_next = np.maximum(D_next, st.D)

    out.update(gamma=gamma, eta=eta, new_fail=new_fail, PA=PA, C=C, D_next=D_next,
               N=Nax, N_u=N_u)
    return out


def initial_state(model: ShellModel, removed: int, opt: AnalysisOptions):
    """Intact static state and the removal of member ``removed``."""
    alive = np.ones(model.n_members, bool)
    D0 = np.zeros(model.n_nodes)
    springs = springs_for(model, D0, opt.coupling)
    intact = solve(model, alive, springs, model.P, opt.second_order)
    alive[removed] = False
    R = global_end_forces(model, intact.forces, [removed])
    st = StageState(alive=alive, D=D0, PA=np.zeros(model.n_nodes),
                    C=np.zeros(model.n_nodes), u=intact.u, R=R)
    return st, intact


def input_descriptors(model: ShellModel, st: StageState, forces_in, rot_in,
                      opt: AnalysisOptions):
    """Edge features eta and gamma and the stored energy of the input state."""
    D_eff = effective_damage(st.D, opt.coupling)
    gamma = gamma_factors(model, D_eff, opt.coupling)
    eta, *_ = failure_index(model.props, forces_in, gamma[:, 0], gamma[:, 1],
                            opt.xi_y, opt.xi_z)
    eta = np.where(st.alive, eta, 0.0)
    U = member_energy(model.props, forces_in)[st.alive].sum()
    U += joint_energy(model, rot_in, D_eff, st.alive) if opt.coupling != "rigid" else 0.0
    return eta, gamma, float(U)


def run_scenario(model: ShellModel, removed: int, opt: AnalysisOptions,
                 record: bool = True) -> ScenarioResult:
    t_start = time.perf_counter()
    st, intact = initial_state(model, removed, opt)
    forces_in, rot_in = intact.forces, intact.spring_rot
    E, N = model.n_members, model.n_nodes
    out = ScenarioResult(removed=removed)
    fail_stage = -np.ones(E, int)
    joint_fail = -np.ones(N, int)
    exceed = np.zeros(N, bool)
    delta_c = opt.delta_c_ratio * model.span
    delta_g = opt.delta_g_ratio * model.span
    rem_nodes = model.members[removed]
    daf = 1.0

    for k in range(opt.max_stages):
        t0 = time.perf_counter()
        eta_in, gamma_in, E_in = input_descriptors(model, st, forces_in, rot_in, opt)
        r = analyze_stage(model, st, opt)
        if not r["stable"]:
            exceed |= r["mode"] > opt.exceed_threshold
            new = np.where(r["new_fail"])[0]
            if new.size == 0 or exceed.mean() > opt.global_fraction:
                out.collapse = True
                fail_stage[new] = k
                break
            fail_stage[new] = k
            alive = st.alive.copy()
            alive[new] = False
            st = StageState(alive=alive, D=st.D, PA=st.PA, C=st.C, u=st.u,
                            R=global_end_forces(model, forces_in, new))
            continue
        peak, res = r["peak"], r["res"]
        exceed |= np.abs(peak.u[:, 2]) > delta_c
        if np.abs(peak.u[:, 2]).max() > delta_g:
            # snap-through beyond the global collapse limit
            out.collapse = True
            break
        uz_p = np.abs(peak.u[rem_nodes, 2]).mean()
        uz_s = np.abs(res.u[rem_nodes, 2]).mean()
        if uz_s > 1e-9:
            daf = max(daf, uz_p / uz_s)
        newly_failed_joints = (r["D_next"] >= 1.0) & (joint_fail < 0)
        joint_fail[newly_failed_joints] = k
        if record:
            out.stages.append(StageRecord(
                alive=st.alive.copy(), D=st.D.copy(), eta=eta_in, gamma=gamma_in,
                u_in=st.u.copy(), R_in=st.R.copy(), E_in=E_in,
                u_peak=peak.u.copy(), u_res=res.u.copy(), D_next=r["D_next"].copy(),
                f_peak=np.where(st.alive[:, None], peak.forces, 0.0),
                f_res=np.where(st.alive[:, None], res.forces, 0.0),
                y_fail=r["new_fail"].copy(), seconds=time.perf_counter() - t0))
        new = np.where(r["new_fail"])[0]
        fail_stage[new] = k
        if new.size == 0:
            break
        alive = st.alive.copy()
        alive[new] = False
        st = StageState(alive=alive, D=r["D_next"], PA=r["PA"], C=r["C"], u=res.u,
                        R=global_end_forces(model, res.forces, new))
        forces_in, rot_in = res.forces, res.spring_rot

    out.fail_stage = fail_stage
    out.joint_fail_stage = joint_fail
    out.exceed = exceed
    out.RI = robustness_index(model, fail_stage, exceed)
    out.mode = classify(out.RI)
    out.daf = daf
    out.seconds = time.perf_counter() - t_start
    return out
