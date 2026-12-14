"""Fit the three-parameter power model (Equation (2)) to a moment-rotation curve.

The input CSV has two columns, rotation (rad) and moment (kN m), with a
header row.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hybridshell.joint import fit_power_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("--plot", default=None, help="optional output figure (png)")
    args = ap.parse_args()
    data = np.loadtxt(args.csv, delimiter=",", skiprows=1)
    theta, M = data[:, 0], data[:, 1]
    fit = fit_power_model(theta, M)
    print(f"k0 = {fit['k0']:.2f} kN m/rad, Mu = {fit['Mu']:.3f} kN m, "
          f"n = {fit['n']:.3f}, R2 = {fit['r2']:.4f}")
    if args.plot:
        import matplotlib.pyplot as plt
        from hybridshell.joint import power_moment
        t = np.linspace(0, theta.max(), 200)
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        ax.plot(theta, M, "o", ms=3, mfc="none", label="Test")
        ax.plot(t, power_moment(t, fit["k0"], fit["Mu"], fit["n"]), "-", label="Equation (2)")
        ax.set_xlabel("Rotation (rad)")
        ax.set_ylabel("Moment (kN m)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=300)


if __name__ == "__main__":
    main()
