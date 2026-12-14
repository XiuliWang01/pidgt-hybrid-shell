import numpy as np
import torch

from hybridshell.collapse import AnalysisOptions, run_scenario
from hybridshell.config import load_config
from hybridshell.geometry import build_dome
from hybridshell.graph import build_graph
from hybridshell.losses import Normalizer, equilibrium_residual, total_loss
from hybridshell.model import collate
from hybridshell.structure import build_model
from hybridshell.training import build_network, forward


def _graphs():
    cfg = load_config()
    m = build_model(build_dome("K8", 20.0, 0.2, 4), "S-A1", cfg)
    res = run_scenario(m, 10, AnalysisOptions())
    gs = []
    for s in res.stages:
        gs.append(build_graph(m, s.alive, s.D, s.eta, s.gamma, s.u_in, s.R_in, s.E_in,
                              target=s.__dict__))
    return gs


def test_labels_satisfy_equilibrium():
    for g in _graphs():
        assert equilibrium_residual(g.target["f_res"], g).item() < 1e-6


def test_forward_and_backward():
    torch.manual_seed(0)
    gs = _graphs()
    cfg = load_config()
    net = build_network({**cfg["model"], "hidden": 32, "layers": 2})
    norm = Normalizer(gs)
    pred, b = forward(net, norm, gs)
    loss, parts = total_loss(pred, gs, b, norm, cfg["train"])
    loss.backward()
    assert np.isfinite(loss.item())
    assert pred["p"].shape[0] == sum(g.x_edge.shape[0] for g in gs)


def test_batch_offsets():
    gs = _graphs()
    b = collate(gs + gs)
    assert b.edge_index.max().item() == b.x_node.shape[0] - 1
