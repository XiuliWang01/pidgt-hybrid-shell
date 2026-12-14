"""Controlled analyses of coupling assumptions and hybrid layouts (Section 4.5)."""
from __future__ import annotations

import os
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from .collapse import AnalysisOptions, run_scenario, springs_for
from .frame import solve
from .geometry import MEMBER_TYPES, build_dome, select_removal_scenarios
from .structure import KIND_NAMES, build_model

MODEL_LABELS = {"rigid": "M1", "none": "M2", "j2m": "M3", "m2j": "M4", "bi": "M5"}


def make(cfg, span, rings, rise, layout, k_factor, shell_type="K8"):
    geo = build_dome(shell_type, span, rise, rings)
    return build_model(geo, layout, cfg, k_factor)


def _run(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg, case, removed, opt = args
    model = make(cfg, *case)
    res = run_scenario(model, removed, opt, record=False)
    return removed, res


def run_many(cfg, case, removals, opt, workers=1):
    tasks = [(cfg, case, r, opt) for r in removals]
    if workers > 1:
        with Pool(workers) as pool:
            out = pool.map(_run, tasks)
    else:
        out = [_run(t) for t in tasks]
    return dict(out)


def first_failure(model, res) -> str:
    fs = res.fail_stage
    js = res.joint_fail_stage
    k_m = fs[fs >= 0].min() if (fs >= 0).any() else np.inf
    k_j = js[js >= 0].min() if (js >= 0).any() else np.inf
    if np.isinf(k_m) and np.isinf(k_j):
        return "none"
    if k_j <= k_m:
        j = np.where(js == k_j)[0][0]
        return f"{KIND_NAMES[model.joint_kind[j]]} joint"
    e = np.where(fs == k_m)[0]
    mat = "Steel" if model.is_steel[e[0]] else "Al"
    return f"{mat} {MEMBER_TYPES[model.geo.member_type[e[0]]]}"


def describe(model, res) -> dict:
    return {"RI": res.RI, "max_DAF": res.daf, "failed_members": int((res.fail_stage >= 0).sum()),
            "first_failure": first_failure(model, res), "mode": res.mode}


def critical_scenario(results: dict):
    return min(results, key=lambda r: results[r].RI)


def ultimate_load_factor(model, opt: AnalysisOptions, lo=0.5, hi=10.0, tol=0.02) -> float:
    """Load factor at which the intact second-order solution loses stability
    or a member reaches Equation (5)."""
    from .collapse import gamma_factors
    from .member import failure_index
    alive = np.ones(model.n_members, bool)
    D0 = np.zeros(model.n_nodes)
    sp = springs_for(model, D0, opt.coupling)
    gamma = gamma_factors(model, D0, opt.coupling)

    def ok(lam):
        r = solve(model, alive, sp, lam * model.P, True)
        if not r.stable or not r.converged:
            return False
        *_, failed = failure_index(model.props, r.forces, gamma[:, 0], gamma[:, 1])
        return not failed.any()

    if not ok(lo):
        return lo
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return 0.5 * (lo + hi)


def coupling_comparison(cfg, case, removed, base: AnalysisOptions, workers=1,
                        lambda_c=None):
    """Table 5: the same removal under modeling assumptions M1-M5."""
    opts = []
    for mode in ("rigid", "none", "j2m", "m2j", "bi"):
        o = replace(base, coupling=mode)
        if lambda_c is not None:
            o = replace(o, lambda_c=lambda_c)
        opts.append(o)
    tasks = [(cfg, case, removed, o) for o in opts]
    if workers > 1:
        with Pool(min(workers, len(tasks))) as pool:
            out = pool.map(_run, tasks)
    else:
        out = [_run(t) for t in tasks]
    model = make(cfg, *case)
    table = {}
    for o, (_, res) in zip(opts, out):
        table[MODEL_LABELS[o.coupling]] = describe(model, res)
    m2 = table["M2"]["RI"]
    d3, d4, d5 = m2 - table["M3"]["RI"], m2 - table["M4"]["RI"], m2 - table["M5"]["RI"]
    table["interaction_ratio"] = d5 / (d3 + d4) if (d3 + d4) > 1e-9 else float("nan")
    return table


def removal_set(cfg, case, per_type=8):
    geo = build_dome(case[5] if len(case) > 5 else "K8", case[0], case[2], case[1])
    return select_removal_scenarios(geo, per_type)
