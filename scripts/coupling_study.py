"""Influence of the coupling assumptions M1-M5 on the benchmark dome and
sensitivity to the coupling intensity lambda_c."""
import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")

from hybridshell.cli import apply_overrides  # noqa: E402
from hybridshell.collapse import AnalysisOptions  # noqa: E402
from hybridshell.config import load_config  # noqa: E402
from hybridshell.studies import (coupling_comparison, critical_scenario, make,  # noqa: E402
                                 removal_set, run_many)
from hybridshell.training import save_json  # noqa: E402
from hybridshell.geometry import MEMBER_TYPES  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--span", type=float, default=50.0)
    ap.add_argument("--rings", type=int, default=10)
    ap.add_argument("--rise", type=float, default=0.20)
    ap.add_argument("--layout", default="S-A1")
    ap.add_argument("--k-factor", type=float, default=1.0)
    ap.add_argument("--member", type=int, default=None, help="removed member (default: most critical under M5)")
    ap.add_argument("--per-type", type=int, default=8)
    ap.add_argument("--lambdas", type=float, nargs="*", default=[0.1, 0.2, 0.35, 0.5, 0.6])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default="results/coupling_study.json")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    base = AnalysisOptions(**cfg["analysis"])
    case = (args.span, args.rings, args.rise, args.layout, args.k_factor)
    model = make(cfg, *case)

    if args.member is None:
        removals = removal_set(cfg, case, args.per_type)
        res = run_many(cfg, case, removals, replace(base, coupling="bi"), args.workers)
        member = critical_scenario(res)
        print("RI of the removal scenarios under M5:",
              {r: round(v.RI, 3) for r, v in res.items()})
    else:
        member = args.member
    mat = "Steel" if model.is_steel[member] else "Al"
    desc = f"{mat} {MEMBER_TYPES[model.geo.member_type[member]]}, ring {model.geo.member_ring[member]}"
    print(f"removed member {member} ({desc})")

    table = coupling_comparison(cfg, case, member, base, args.workers)
    print(f"{'Model':6s}{'RI':>8s}{'DAF':>8s}{'Failed':>8s}  {'First failure':18s}Mode")
    for k in ("M1", "M2", "M3", "M4", "M5"):
        t = table[k]
        print(f"{k:6s}{t['RI']:8.3f}{t['max_DAF']:8.2f}{t['failed_members']:8d}  "
              f"{t['first_failure']:18s}{t['mode']}")
    print(f"combined / sum of one-way effects: {table['interaction_ratio']:.2f}")

    sens = {}
    for lam in args.lambdas:
        t = coupling_comparison(cfg, case, member, base, args.workers, lambda_c=lam)
        sens[lam] = {"RI_M5": t["M5"]["RI"], "mode_M5": t["M5"]["mode"],
                     "interaction_ratio": t["interaction_ratio"]}
        print(f"lambda_c {lam:.2f}: RI(M5) {t['M5']['RI']:.3f} {t['M5']['mode']}, "
              f"ratio {t['interaction_ratio']:.2f}")
    save_json({"case": case, "removed": member, "description": desc, "table": table,
               "lambda_sensitivity": sens}, args.out)


if __name__ == "__main__":
    main()
