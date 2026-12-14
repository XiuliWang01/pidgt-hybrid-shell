"""Uncertainty-aware sequential failure propagation (UA-SFP), Equations (16)-(18)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .collapse import (AnalysisOptions, StageState, analyze_stage, classify,
                       effective_damage, gamma_factors, initial_state,
                       robustness_index)
from .frame import global_end_forces
from .graph import build_graph, static_tensors
from .joint import coupling_term
from .member import failure_index
from .structure import ShellModel
from .training import predict


@dataclass
class UASFPOptions:
    tau_p: float = 0.5
    omega: float = 0.08
    tau_rho: float = 0.06
    trigger: str = "uasfp"          # uasfp | none | variance | random
    tau_var: float = 0.06           # threshold of the variance-only trigger
    random_rate: float = 0.1        # call probability of the random trigger
    seed: int = 0


@dataclass
class RolloutResult:
    fail_stage: np.ndarray
    exceed: np.ndarray
    RI: float
    mode: str
    fe_calls: int
    n_stages: int
    seconds: float
    fe_seconds: float
    rho: list = field(default_factory=list)


def ensemble_predict(members, graph):
    """Equation (16): mean and spread of the failure probability and the mean
    of the other outputs over an ensemble of (network, normalizer) pairs."""
    outs = [predict(net, norm, [graph], batch_size=1)[0] for net, norm in members]
    p = torch.stack([o["p"] for o in outs])
    mean = {k: torch.stack([o[k] for o in outs]).mean(0) for k in outs[0]}
    mean["p_bar"] = p.mean(0)
    mean["sigma"] = ((p - p.mean(0)) ** 2).mean(0).sqrt()
    return {k: v.numpy() for k, v in mean.items()}


def acquisition(p_bar, sigma, tau_p, omega):
    """rho^(k) of Equation (17)."""
    if p_bar.size == 0:
        return 0.0
    return float(np.max(sigma * np.exp(-np.abs(p_bar - tau_p) / omega)))


def rollout(model: ShellModel, removed: int, members, opt: AnalysisOptions,
            uopt: UASFPOptions) -> RolloutResult:
    t_start = time.perf_counter()
    rng = np.random.default_rng(uopt.seed + removed)
    cache = static_tensors(model)
    st, intact = initial_state(model, removed, opt)
    forces_in = intact.forces
    E, N = model.n_members, model.n_nodes
    fail_stage = -np.ones(E, int)
    exceed = np.zeros(N, bool)
    delta_c = opt.delta_c_ratio * model.span
    delta_g = opt.delta_g_ratio * model.span
    fe_calls, fe_time, rhos, k = 0, 0.0, [], 0

    for k in range(opt.max_stages):
        D_eff = effective_damage(st.D, opt.coupling)
        gamma = gamma_factors(model, D_eff, opt.coupling)
        eta, *_ = failure_index(model.props, forces_in, gamma[:, 0], gamma[:, 1],
                                opt.xi_y, opt.xi_z)
        eta = np.where(st.alive, eta, 0.0)
        g = build_graph(model, st.alive, st.D, eta, gamma, st.u, st.R, cache=cache)
        pr = ensemble_predict(members, g)
        rho = acquisition(pr["p_bar"], pr["sigma"], uopt.tau_p, uopt.omega)
        rhos.append(rho)
        if uopt.trigger == "uasfp":
            call_fe = rho > uopt.tau_rho
        elif uopt.trigger == "variance":
            call_fe = pr["sigma"].size > 0 and float(pr["sigma"].max()) > uopt.tau_var
        elif uopt.trigger == "random":
            call_fe = rng.random() < uopt.random_rate
        else:
            call_fe = False

        if call_fe:
            t0 = time.perf_counter()
            r = analyze_stage(model, st, opt)
            fe_time += time.perf_counter() - t0
            fe_calls += 1
            if not r["stable"]:
                exceed |= r["mode"] > opt.exceed_threshold
                new = np.where(r["new_fail"])[0]
                fail_stage[new] = k
                if new.size == 0 or exceed.mean() > opt.global_fraction:
                    break
                alive = st.alive.copy()
                alive[new] = False
                st = StageState(alive=alive, D=st.D, PA=st.PA, C=st.C, u=st.u,
                                R=global_end_forces(model, forces_in, new))
                continue
            u_peak, u_res = r["peak"].u, r["res"].u
            new = np.where(r["new_fail"])[0]
            D_next, PA, C = r["D_next"], r["PA"], r["C"]
            f_res = r["res"].forces
        else:
            idx = g.member_id.numpy()
            u_peak, u_res = pr["u_peak"], pr["u_res"]
            new = idx[pr["p_bar"] >= uopt.tau_p]
            f_res = np.zeros((E, 12))
            f_res[idx] = pr["f_res"]
            f_peak = np.zeros((E, 12))
            f_peak[idx] = pr["f_peak"]
            D_next = np.maximum(st.D, pr["D"]) if opt.coupling != "none" else st.D
            C = st.C.copy()
            if opt.coupling in ("m2j", "bi") and new.size:
                _, _, Nax, N_u, _ = failure_index(model.props, f_peak, gamma[:, 0],
                                                  gamma[:, 1], opt.xi_y, opt.xi_z)
                for e in new:
                    inc = coupling_term(Nax[e], N_u[e], opt.lambda_c)
                    C[model.members[e, 0]] += inc
                    C[model.members[e, 1]] += inc
            PA = np.maximum(st.PA, np.clip(D_next - C, 0.0, None))

        exceed |= np.abs(u_peak[:, 2]) > delta_c
        fail_stage[new] = k
        if np.abs(u_peak[:, 2]).max() > delta_g or new.size == 0:
            break
        alive = st.alive.copy()
        alive[new] = False
        st = StageState(alive=alive, D=D_next, PA=PA, C=C, u=u_res,
                        R=global_end_forces(model, f_res, new))
        forces_in = f_res

    RI = robustness_index(model, fail_stage, exceed)
    return RolloutResult(fail_stage=fail_stage, exceed=exceed, RI=RI, mode=classify(RI),
                         fe_calls=fe_calls, n_stages=k + 1,
                         seconds=time.perf_counter() - t_start, fe_seconds=fe_time,
                         rho=rhos)
