"""Train PI-DGT (one network per seed) and report test and OOD accuracy."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hybridshell.cli import apply_overrides  # noqa: E402
from hybridshell.config import load_config  # noqa: E402
from hybridshell.dataset import load_graphs, load_manifest  # noqa: E402
from hybridshell.training import evaluate, save_json, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default="data/generated")
    ap.add_argument("--out", default="runs/pidgt")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. model.global_attention=false")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = apply_overrides(load_config(args.config), args.set)
    seeds = args.seeds if args.seeds is not None else cfg["train"]["seeds"]

    train_g = load_graphs(args.data, "train")
    val_g = load_graphs(args.data, "val")
    test_g = load_graphs(args.data, "test")
    _, specs = load_manifest(args.data)
    ood_names = sorted({s.split for s, _ in specs if s.split.startswith("OOD")})
    ood_g = {n: load_graphs(args.data, n) for n in ood_names}
    print(f"graphs: train {len(train_g)}, val {len(val_g)}, test {len(test_g)}, "
          + ", ".join(f"{k} {len(v)}" for k, v in ood_g.items()))

    out = Path(args.out)
    results = {}
    for seed in seeds:
        net, norm = train(cfg["model"], cfg["train"], train_g, val_g, seed,
                          out / f"seed_{seed}.pt")
        res = {"test": evaluate(net, norm, test_g, cfg["uasfp"]["tau_p"])}
        for name, gs in ood_g.items():
            if gs:
                res[name] = evaluate(net, norm, gs, cfg["uasfp"]["tau_p"])
        results[seed] = res
        print(f"seed {seed}: {res['test']}")

    summary = {}
    for split in results[seeds[0]]:
        keys = results[seeds[0]][split].keys()
        summary[split] = {k: {"mean": float(np.mean([results[s][split][k] for s in seeds])),
                              "std": float(np.std([results[s][split][k] for s in seeds]))}
                          for k in keys}
    save_json({"config": cfg, "per_seed": results, "summary": summary}, out / "metrics.json")
    for split, vals in summary.items():
        print(split + ": " + ", ".join(f"{k} {v['mean']:.3f}±{v['std']:.3f}" for k, v in vals.items()))


if __name__ == "__main__":
    main()
