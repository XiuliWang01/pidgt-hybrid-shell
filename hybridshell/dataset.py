"""Generation and loading of the staged collapse datasets (Section 4.1)."""
from __future__ import annotations

import csv
import itertools
import json
import os
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .collapse import AnalysisOptions, ScenarioResult, run_scenario
from .geometry import build_dome, select_removal_scenarios
from .graph import build_graph, static_tensors
from .structure import ShellModel, build_model

STAGE_KEYS = ("alive", "D", "eta", "gamma", "u_in", "R_in", "u_peak", "u_res",
              "D_next", "f_peak", "f_res", "y_fail")


@dataclass
class ModelSpec:
    model_id: str
    shell_type: str
    span: float
    rings: int
    rise_to_span: float
    layout: str
    k_factor: float
    split: str


_MODEL_CACHE: dict = {}


def make_model(spec: ModelSpec, cfg: dict) -> ShellModel:
    key = (spec.model_id, json.dumps(cfg["sections"], sort_keys=True),
           json.dumps(cfg["joints"], sort_keys=True))
    if key not in _MODEL_CACHE:
        geo = build_dome(spec.shell_type, spec.span, spec.rise_to_span, spec.rings)
        _MODEL_CACHE[key] = build_model(geo, spec.layout, cfg, spec.k_factor)
    return _MODEL_CACHE[key]


def model_specs(cfg: dict, seed: int | None = None) -> list[ModelSpec]:
    dc = cfg["dataset"]
    seed = dc.get("seed", 0) if seed is None else seed
    specs = []
    for span, rs, lay, kf in itertools.product(dc["spans"], dc["rise_to_span"],
                                               dc["layouts"], dc["k_factors"]):
        rings = int(dc["rings"].get(span, dc["rings"].get(str(span), round(span / 5))))
        mid = f"{dc['shell_type']}_{span}_{rs:.4f}_{lay}_{kf:.1f}"
        specs.append(ModelSpec(mid, dc["shell_type"], float(span), rings, float(rs),
                               lay, float(kf), ""))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(specs))
    sp = dc["split"]
    total = sum(sp.values())
    n_val = int(round(len(specs) * sp["val"] / total))
    n_test = int(round(len(specs) * sp["test"] / total))
    for rank, i in enumerate(order):
        specs[i].split = "val" if rank < n_val else ("test" if rank < n_val + n_test else "train")
    for o in dc.get("ood", []):
        for lay, kf in itertools.product(o["layouts"], o["k_factors"]):
            mid = f"{o['shell_type']}_{o['span']}_{o['rise_to_span']:.4f}_{lay}_{kf:.1f}"
            specs.append(ModelSpec(mid, o["shell_type"], float(o["span"]), int(o["rings"]),
                                   float(o["rise_to_span"]), lay, float(kf), o["name"]))
    return specs


def scenario_path(root: Path, model_id: str, removed: int) -> Path:
    return root / "scenarios" / f"{model_id}__{removed:05d}.npz"


def save_scenario(path: Path, res: ScenarioResult):
    arrays = {"removed": res.removed, "fail_stage": res.fail_stage,
              "joint_fail_stage": res.joint_fail_stage, "exceed": res.exceed,
              "RI": res.RI, "daf": res.daf, "collapse": res.collapse,
              "seconds": res.seconds, "n_stages": len(res.stages),
              "stage_seconds": np.array([s.seconds for s in res.stages])}
    for k, s in enumerate(res.stages):
        for key in STAGE_KEYS:
            arrays[f"s{k}_{key}"] = getattr(s, key)
        arrays[f"s{k}_E_in"] = s.E_in
    np.savez_compressed(path, **arrays)


def load_scenario(path: Path) -> dict:
    z = np.load(path)
    out = {k: z[k] for k in ("removed", "fail_stage", "joint_fail_stage", "exceed",
                             "RI", "daf", "collapse", "seconds", "stage_seconds")}
    out["stages"] = []
    for k in range(int(z["n_stages"])):
        st = {key: z[f"s{k}_{key}"] for key in STAGE_KEYS}
        st["E_in"] = float(z[f"s{k}_E_in"])
        out["stages"].append(st)
    return out


def _worker(args):
    spec_d, removed, cfg, root = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    spec = ModelSpec(**spec_d)
    path = scenario_path(Path(root), spec.model_id, removed)
    if path.exists():
        return spec.model_id, removed, None
    model = make_model(spec, cfg)
    opt = AnalysisOptions(**cfg["analysis"])
    res = run_scenario(model, removed, opt)
    save_scenario(path, res)
    return spec.model_id, removed, (res.RI, len(res.stages), int((res.fail_stage >= 0).sum()),
                                    res.seconds)


def generate(cfg: dict, root: str | Path, workers: int = 1, include_ood: bool = True,
             log=print):
    root = Path(root)
    (root / "scenarios").mkdir(parents=True, exist_ok=True)
    specs = model_specs(cfg)
    if not include_ood:
        specs = [s for s in specs if s.split in ("train", "val", "test")]
    tasks, manifest = [], []
    for spec in specs:
        geo = build_dome(spec.shell_type, spec.span, spec.rise_to_span, spec.rings)
        removals = select_removal_scenarios(geo, cfg["dataset"]["per_type"])
        manifest.append({**asdict(spec), "removals": removals})
        tasks += [(asdict(spec), r, cfg, str(root)) for r in removals]
    with open(root / "manifest.json", "w") as fh:
        json.dump({"config": cfg, "models": manifest}, fh, indent=1)
    log(f"{len(specs)} models, {len(tasks)} scenarios")
    done = 0
    if workers > 1:
        with Pool(workers) as pool:
            for mid, r, info in pool.imap_unordered(_worker, tasks, chunksize=1):
                done += 1
                if info is not None:
                    log(f"[{done}/{len(tasks)}] {mid} member {r}: RI={info[0]:.3f} "
                        f"stages={info[1]} failed={info[2]} t={info[3]:.1f}s")
    else:
        for t in tasks:
            mid, r, info = _worker(t)
            done += 1
            if info is not None:
                log(f"[{done}/{len(tasks)}] {mid} member {r}: RI={info[0]:.3f} "
                    f"stages={info[1]} failed={info[2]} t={info[3]:.1f}s")
    write_summary(root)


def write_summary(root: Path):
    man = json.load(open(root / "manifest.json"))
    rows = []
    for m in man["models"]:
        for r in m["removals"]:
            p = scenario_path(root, m["model_id"], r)
            if not p.exists():
                continue
            z = np.load(p)
            rows.append([m["model_id"], m["split"], r, float(z["RI"]), int(z["n_stages"]),
                         int((z["fail_stage"] >= 0).sum()), float(z["daf"]),
                         bool(z["collapse"]), float(z["seconds"])])
    with open(root / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_id", "split", "removed", "RI", "n_stages", "n_failed", "daf",
                    "collapse", "seconds"])
        w.writerows(rows)


def load_manifest(root: str | Path):
    man = json.load(open(Path(root) / "manifest.json"))
    specs = []
    for m in man["models"]:
        d = {k: m[k] for k in ModelSpec.__dataclass_fields__}
        specs.append((ModelSpec(**d), m["removals"]))
    return man["config"], specs


def load_graphs(root: str | Path, split: str, max_scenarios: int | None = None):
    """Stage graphs of one split, each tagged with its model id and scenario."""
    root = Path(root)
    cfg, specs = load_manifest(root)
    graphs = []
    count = 0
    for spec, removals in specs:
        if spec.split != split:
            continue
        model = make_model(spec, cfg)
        cache = static_tensors(model)
        for r in removals:
            p = scenario_path(root, spec.model_id, r)
            if not p.exists():
                continue
            sc = load_scenario(p)
            for k, st in enumerate(sc["stages"]):
                g = build_graph(model, st["alive"], st["D"], st["eta"], st["gamma"],
                                st["u_in"], st["R_in"], st["E_in"], target=st, cache=cache)
                g.meta = {"model_id": spec.model_id, "removed": r, "stage": k}
                graphs.append(g)
            count += 1
            if max_scenarios is not None and count >= max_scenarios:
                return graphs
    return graphs
