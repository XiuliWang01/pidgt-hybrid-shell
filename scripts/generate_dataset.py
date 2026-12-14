"""Generate staged progressive-collapse data for all models and removal scenarios."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from hybridshell.config import load_config  # noqa: E402
from hybridshell.dataset import generate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="data/generated")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--no-ood", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    generate(cfg, args.out, workers=args.workers, include_ood=not args.no_ood)


if __name__ == "__main__":
    main()
