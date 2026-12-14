"""Nonlinear dynamic removal analysis of one scenario in OpenSeesPy."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")

from hybridshell.cli import apply_overrides  # noqa: E402
from hybridshell.config import load_config  # noqa: E402
from hybridshell.geometry import build_dome, select_removal_scenarios  # noqa: E402
from hybridshell.opensees_model import DynamicOptions, run_dynamic_scenario  # noqa: E402
from hybridshell.structure import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--shell", default="K8")
    ap.add_argument("--span", type=float, default=50.0)
    ap.add_argument("--rings", type=int, default=10)
    ap.add_argument("--rise", type=float, default=0.20)
    ap.add_argument("--layout", default="S-A1")
    ap.add_argument("--k-factor", type=float, default=1.0)
    ap.add_argument("--member", type=int, default=None, help="removed member (default: first scenario)")
    ap.add_argument("--dt", type=float, default=1.0e-3)
    ap.add_argument("--duration", type=float, default=6.0, help="analysed time in units of T1")
    ap.add_argument("--uncoupled", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default="results/opensees_history.csv")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    geo = build_dome(args.shell, args.span, args.rise, args.rings)
    model = build_model(geo, args.layout, cfg, args.k_factor)
    member = args.member if args.member is not None else select_removal_scenarios(geo)[0]
    opt = DynamicOptions(lambda_c=cfg["analysis"]["lambda_c"], dt=args.dt,
                         duration_factor=args.duration, coupling=not args.uncoupled)
    res = run_dynamic_scenario(model, member, cfg, opt)
    print(f"member {member}: T1 = {res.T1:.3f} s, RI = {res.RI:.3f} ({res.mode}), "
          f"failed members = {len(res.failed)}, DAF = {res.daf:.2f}, max D = {res.D.max():.3f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.out, np.column_stack([res.time, res.disp]), delimiter=",",
               header="time_s,uz_removal_m", comments="")


if __name__ == "__main__":
    main()
