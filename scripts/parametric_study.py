"""Most critical removal scenario of each layout and parameter set, with and
without joint-member coupling."""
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
from hybridshell.geometry import MEMBER_TYPES  # noqa: E402
from hybridshell.studies import (critical_scenario, make, removal_set, run_many,  # noqa: E402
                                 ultimate_load_factor)
from hybridshell.training import save_json  # noqa: E402

CASES = [
    ("all-steel", 0.20, 1.0), ("all-aluminum", 0.20, 1.0), ("S-A2", 0.20, 1.0),
    ("S-A1", 0.20, 1.0), ("S-A3", 0.20, 1.0), ("S-A2", 0.20, 0.6),
    ("S-A2", 0.20, 1.4), ("S-A2", 1 / 7, 1.0),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--span", type=float, default=50.0)
    ap.add_argument("--rings", type=int, default=10)
    ap.add_argument("--per-type", type=int, default=8)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default="results/parametric_study.json")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    base = AnalysisOptions(**cfg["analysis"])
    rows = []
    print(f"{'Layout':14s}{'Rise':>7s}{'k':>5s}{'RI cpl':>8s}{'RI unc':>8s}{'DAF':>6s}  "
          f"{'Critical member':22s}{'Mode':12s}{'St/Al (t)':>12s}{'lam_u':>7s}")
    for layout, rise, kf in CASES:
        case = (args.span, args.rings, rise, layout, kf)
        model = make(cfg, *case)
        removals = removal_set(cfg, case, args.per_type)
        cpl = run_many(cfg, case, removals, replace(base, coupling="bi"), args.workers)
        unc = run_many(cfg, case, removals, replace(base, coupling="none"), args.workers)
        rc, ru = critical_scenario(cpl), critical_scenario(unc)
        m_st, m_al = model.steel_mass()
        mat = "Steel" if model.is_steel[rc] else "Al"
        crit = f"{mat} {MEMBER_TYPES[model.geo.member_type[rc]]}, ring {model.geo.member_ring[rc]}"
        lam_u = ultimate_load_factor(model, replace(base, coupling="none"))
        row = {"layout": layout, "rise_to_span": rise, "k_factor": kf,
               "RI_coupled": cpl[rc].RI, "RI_uncoupled": unc[ru].RI, "max_DAF": cpl[rc].daf,
               "critical_member": crit, "mode": cpl[rc].mode, "steel_t": m_st, "al_t": m_al,
               "lambda_u": lam_u}
        rows.append(row)
        print(f"{layout:14s}{rise:7.3f}{kf:5.1f}{row['RI_coupled']:8.3f}{row['RI_uncoupled']:8.3f}"
              f"{row['max_DAF']:6.2f}  {crit:22s}{row['mode']:12s}{m_st:6.1f}/{m_al:5.1f}{lam_u:7.2f}")
    save_json(rows, args.out)


if __name__ == "__main__":
    main()
