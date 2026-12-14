"""Training, inference and evaluation metrics of PI-DGT."""
from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from .graph import EDGE_FEATURES, NODE_FEATURES
from .losses import Normalizer, stack_targets, total_loss
from .metrics import f1_score, roc_auc
from .model import PIDGT, collate, count_parameters


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_network(model_cfg: dict) -> PIDGT:
    return PIDGT(NODE_FEATURES, EDGE_FEATURES, model_cfg)


def forward(net, norm: Normalizer, graphs):
    b = norm.inputs(collate(graphs))
    node_out, edge_out = net(b)
    return norm.decode(node_out, edge_out), b


def batches(graphs, size, shuffle, rng):
    idx = np.arange(len(graphs))
    if shuffle:
        rng.shuffle(idx)
    for s in range(0, len(idx), size):
        yield [graphs[i] for i in idx[s:s + size]]


@torch.no_grad()
def validation_loss(net, norm, graphs, tcfg, batch_size):
    net.eval()
    tot, n = 0.0, 0
    for gb in batches(graphs, batch_size, False, None):
        pred, b = forward(net, norm, gb)
        loss, _ = total_loss(pred, gb, b, norm, tcfg)
        tot += loss.item() * len(gb)
        n += len(gb)
    return tot / max(n, 1)


def train(model_cfg: dict, tcfg: dict, train_graphs, val_graphs, seed: int,
          out_path: str | Path, log=print):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    norm = Normalizer(train_graphs)
    net = build_network(model_cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    epochs = tcfg["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, history = math.inf, None, []
    for ep in range(epochs):
        net.train()
        t0 = time.perf_counter()
        parts = {"data": 0.0, "eq": 0.0, "en": 0.0, "fail": 0.0}
        nb = 0
        for gb in batches(train_graphs, tcfg["batch_size"], True, rng):
            pred, b = forward(net, norm, gb)
            loss, comp = total_loss(pred, gb, b, norm, tcfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            for k in parts:
                parts[k] += comp[k]
            nb += 1
        sched.step()
        val = validation_loss(net, norm, val_graphs, tcfg, tcfg["batch_size"])
        history.append({"epoch": ep, "val": val, **{k: v / nb for k, v in parts.items()}})
        if val < best:
            best, best_state = val, copy.deepcopy(net.state_dict())
        log(f"seed {seed} epoch {ep + 1}/{epochs} val {val:.4f} "
            + " ".join(f"{k} {v / nb:.4f}" for k, v in parts.items())
            + f" ({time.perf_counter() - t0:.1f}s)")
    net.load_state_dict(best_state)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "norm": norm.state_dict(),
                "model_cfg": model_cfg, "seed": seed, "history": history}, out_path)
    return net, norm


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build_network(ck["model_cfg"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, Normalizer(state=ck["norm"])


@torch.no_grad()
def predict(net, norm, graphs, batch_size=8):
    net.eval()
    outs = []
    for gb in batches(graphs, batch_size, False, None):
        pred, b = forward(net, norm, gb)
        for i in range(len(gb)):
            ns, ne = b.node_ptr[i], b.node_ptr[i + 1]
            es, ee = b.edge_ptr[i], b.edge_ptr[i + 1]
            outs.append({k: (v[ns:ne] if k in ("u_peak", "u_res", "D") else v[es:ee]).clone()
                         for k, v in pred.items()})
    return outs


@torch.no_grad()
def evaluate(net, norm, graphs, tau_p=0.5, batch_size=8):
    """Accuracy metrics of Table 4."""
    preds = predict(net, norm, graphs, batch_size)
    tgt = stack_targets(graphs)
    cat = {k: torch.cat([p[k] for p in preds]) for k in preds[0]}
    u_t, u_p = tgt["u_peak"][:, :3], cat["u_peak"][:, :3]
    nrmse = torch.sqrt(((u_p - u_t) ** 2).mean()) / (u_t.max() - u_t.min())
    f_t = torch.cat([tgt["f_peak"], tgt["f_res"]], 1)
    f_p = torch.cat([cat["f_peak"], cat["f_res"]], 1)
    r2 = 1 - ((f_p - f_t) ** 2).sum() / ((f_t - f_t.mean(0)) ** 2).sum()
    mae_d = (cat["D"] - tgt["D_next"]).abs().mean()
    y = tgt["y"].numpy().astype(int)
    p = cat["p"].numpy()
    t0 = time.perf_counter()
    predict(net, norm, graphs[: min(len(graphs), 32)], batch_size=1)
    ms = 1000 * (time.perf_counter() - t0) / min(len(graphs), 32)
    return {"NRMSE_u_%": 100 * nrmse.item(), "R2_f": r2.item(),
            "MAE_D_x1e-2": 100 * mae_d.item(), "F1_%": 100 * f1_score(y, p >= tau_p),
            "AUC": roc_auc(y, p), "Params_M": count_parameters(net) / 1e6,
            "Time_ms": ms}


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)

