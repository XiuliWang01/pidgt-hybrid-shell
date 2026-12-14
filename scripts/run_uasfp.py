"""Collapse-path identification with UA-SFP against the reference staged analysis."""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hybridshell.cli import apply_overrides  # noqa: E402
from hybridshell.collapse import AnalysisOptions, springs_for  # noqa: E402
from hybridshell.config import load_config  # noqa: E402
from hybridshell.dataset import load_manifest, load_scenario, make_model, scenario_path  # noqa: E402
from hybridshell.frame import solve  # noqa: E402
from hybridshell.metrics import failure_order_tau, top_k_hit  # noqa: E402
from hybridshell.training import load_checkpoint, save_json  # noqa: E402
from hybridshell.uasfp import UASFPOptions, rollout  # noqa: E402


def stiffness_importance(model, removed, opt):
    """Loss of global stiffness (increase of compliance P.u) after linear removal."""
    alive = np.ones(model.n_members, bool)
    sp = springs_for(model, np.zeros(model.n_nodes), opt.coupling)
    sp.nonlinear = False
    u0 = solve(model, alive, sp, model.P, second_order=False).u
    alive[removed] = False
    r = solve(model, alive, sp, model.P, second_order=False)
    if not r.stable:
        return np.inf
    return float((model.P * r.u).sum() / (model.P * u0).sum() - 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default="data/generated")
    ap.add_argument("--runs", default="runs/pidgt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--triggers", nargs="*", default=["none", "uasfp", "variance", "random"])
    ap.add_argument("--max-scenarios", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = apply_overrides(load_config(args.config), args.set)
    data_cfg, specs = load_manifest(args.data)
    opt = AnalysisOptions(**data_cfg["analysis"])
    uc = cfg["uasfp"]
    ckpts = sorted(Path(args.runs).glob("seed_*.pt"))[: uc["ensemble"]]
    members = [load_checkpoint(p) for p in ckpts]
    print(f"ensemble of {len(members)} networks")

    scen = []
    for spec, removals in specs:
        if spec.split != args.split:
            continue
        for r in removals:
            p = scenario_path(Path(args.data), spec.model_id, r)
            if p.exists():
                scen.append((spec, r, load_scenario(p)))
    if args.max_scenarios:
        scen = scen[: args.max_scenarios]

    results = {}
    rate = 0.1
    for trig in args.triggers:
        uopt = UASFPOptions(tau_p=uc["tau_p"], omega=uc["omega"], tau_rho=uc["tau_rho"],
                            trigger=trig, random_rate=rate)
        rows = []
        ri_ref, ri_pred = defaultdict(list), defaultdict(list)
        for spec, r, ref in scen:
            model = make_model(spec, data_cfg)
            ro = rollout(model, r, members, opt, uopt)
            ref_mode = "local" if ref["RI"] >= 0.9 else ("regional" if ref["RI"] >= 0.8 else "progressive")
            rows.append({"mode_ok": ro.mode == ref_mode,
                         "tau": failure_order_tau(ref["fail_stage"], ro.fail_stage),
                         "fe_calls": ro.fe_calls, "stages": ro.n_stages,
                         "time": ro.seconds, "fe_time": float(ref["seconds"])})
            ri_ref[spec.model_id].append(float(ref["RI"]))
            ri_pred[spec.model_id].append(ro.RI)
        hits = [top_k_hit(ri_ref[m], ri_pred[m], 10) for m in ri_ref]
        calls = np.mean([x["fe_calls"] for x in rows])
        res = {"mode_accuracy_%": 100 * float(np.mean([x["mode_ok"] for x in rows])),
               "kendall_tau": float(np.mean([x["tau"] for x in rows])),
               "top10_hit_%": 100 * float(np.mean(hits)),
               "fe_calls_per_scenario": float(calls),
               "time_per_scenario_s": float(np.mean([x["time"] for x in rows])),
               "reference_time_per_scenario_s": float(np.mean([x["fe_time"] for x in rows])),
               "n_scenarios": len(rows)}
        res["speedup"] = res["reference_time_per_scenario_s"] / res["time_per_scenario_s"]
        results[trig] = res
        if trig == "uasfp":
            rate = calls / max(np.mean([x["stages"] for x in rows]), 1e-9)
        print(trig, {k: round(v, 3) for k, v in res.items()})

    ri_ref, ri_stiff = defaultdict(list), defaultdict(list)
    for spec, r, ref in scen:
        model = make_model(spec, data_cfg)
        ri_ref[spec.model_id].append(float(ref["RI"]))
        ri_stiff[spec.model_id].append(-stiffness_importance(model, r, opt))
    results["stiffness_index"] = {"top10_hit_%": 100 * float(np.mean(
        [top_k_hit(ri_ref[m], ri_stiff[m], 10) for m in ri_ref]))}
    print("stiffness_index", results["stiffness_index"])
    save_json(results, args.out or Path(args.runs) / f"uasfp_{args.split}.json")


if __name__ == "__main__":
    main()
