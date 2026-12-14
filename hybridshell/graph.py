"""Heterogeneous graph representation of a failure stage (Equation (1))."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

from .structure import ShellModel

NODE_FEATURES = 23
EDGE_FEATURES = 15


@dataclass
class StageGraph:
    """Tensors of one stage graph G^(k).  Edge index refers to surviving members."""
    x_node: torch.Tensor      # (N, NODE_FEATURES)
    x_edge: torch.Tensor      # (E, EDGE_FEATURES)
    edge_index: torch.Tensor  # (2, E)
    edge_kind: torch.Tensor   # (E,) 0 steel, 1 aluminum, 2 transition
    gate_in: torch.Tensor     # (E, 5) [D_i, D_j, eta, gamma_s, gamma_t]
    spd: torch.Tensor         # (N, N) shortest-path distance (hops)
    path_mean: torch.Tensor   # (N, N, 2) mean [D, eta] along the shortest path
    phys: dict                # tensors used by the physics residuals
    target: dict | None = None
    member_id: torch.Tensor | None = None   # (E,) index of the member in the model


def shortest_path_features(n_nodes: int, edges: np.ndarray, D: np.ndarray,
                           eta: np.ndarray):
    """Hop distance between all joints and the mean of D over the joints and
    of eta over the members lying on one shortest path (Equation (10))."""
    a, b = edges[:, 0], edges[:, 1]
    adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(n_nodes, n_nodes)).tocsr()
    dist, pred = shortest_path(adj, directed=False, unweighted=True,
                               return_predecessors=True)
    eta_mat = np.zeros((n_nodes, n_nodes))
    eta_mat[a, b] = eta
    eta_mat[b, a] = eta
    unreachable = ~np.isfinite(dist)
    dist = np.where(unreachable, -1, dist).astype(int)
    sum_d = np.where(dist == 0, D[None, :], 0.0)
    sum_e = np.zeros((n_nodes, n_nodes))
    max_d = dist.max()
    for d in range(1, max_d + 1):
        i, j = np.nonzero(dist == d)
        p = pred[i, j]
        sum_d[i, j] = sum_d[i, p] + D[j]
        sum_e[i, j] = sum_e[i, p] + eta_mat[p, j]
    n_nodes_on = np.maximum(dist + 1, 1)
    n_edges_on = np.maximum(dist, 1)
    mean_d = sum_d / n_nodes_on
    mean_e = sum_e / n_edges_on
    mean_d[unreachable] = 1.0
    mean_e[unreachable] = 1.0
    return dist, np.stack([mean_d, mean_e], axis=-1)


def static_tensors(model: ShellModel):
    """Per-model quantities shared by all stages."""
    pr = model.props
    k0 = model.jp["k0"][model.members]
    Mu = model.jp["Mu"][model.members]
    n = model.jp["n"][model.members]
    d = model.nodes[model.members[:, 1]] - model.nodes[model.members[:, 0]]
    d = d / pr["L"][:, None]
    kind_oh = np.eye(3)[model.kind]
    edge_static = np.column_stack([
        pr["L"], np.log(pr["A"]), np.log(pr["Iy"]), np.log(pr["Iz"]),
        np.log(pr["E"]), np.log(pr["fy"]), d, kind_oh,
    ])
    jk_oh = np.eye(3)[model.joint_kind]
    return {"edge_static": edge_static, "jk_oh": jk_oh, "k0": k0, "Mu": Mu, "n": n}


def build_graph(model: ShellModel, alive, D, eta, gamma, u_in, R_in, E_in=0.0,
                target: dict | None = None, cache: dict | None = None) -> StageGraph:
    if cache is None:
        cache = static_tensors(model)
    idx = np.where(alive)[0]
    edges = model.members[idx]
    span = model.span
    P = model.P
    p_scale = max(np.abs(P[:, 2]).max(), 1e-9)

    x_node = np.column_stack([
        model.nodes / span, model.supports.astype(float), P[:, :3] / p_scale,
        R_in[:, :3] / p_scale, R_in[:, 3:] / (p_scale * span / 50.0), D,
        u_in[:, :3] / (span / 1000.0), u_in[:, 3:] * 100.0, cache["jk_oh"],
    ])
    x_edge = np.column_stack([cache["edge_static"][idx], eta[idx], gamma[idx]])
    gate_in = np.column_stack([D[edges[:, 0]], D[edges[:, 1]], eta[idx],
                               gamma[idx, 0], gamma[idx, 1]])
    spd, path_mean = shortest_path_features(model.n_nodes, edges, D, eta[idx])

    pr = model.props
    free = ~model.supports.copy()
    connected = np.zeros(model.n_nodes, bool)
    connected[edges.ravel()] = True
    free &= connected
    phys = {
        "R": torch.tensor(model.R[idx], dtype=torch.float32),
        "P": torch.tensor(P, dtype=torch.float32),
        "free": torch.tensor(free),
        "L": torch.tensor(pr["L"][idx], dtype=torch.float32),
        "EA": torch.tensor((pr["E"] * pr["A"])[idx], dtype=torch.float32),
        "GJ": torch.tensor((pr["G"] * pr["J"])[idx], dtype=torch.float32),
        "EIy": torch.tensor((pr["E"] * pr["Iy"])[idx], dtype=torch.float32),
        "EIz": torch.tensor((pr["E"] * pr["Iz"])[idx], dtype=torch.float32),
        "k0": torch.tensor(cache["k0"][idx], dtype=torch.float32),
        "Mu": torch.tensor(cache["Mu"][idx], dtype=torch.float32),
        "n": torch.tensor(cache["n"][idx], dtype=torch.float32),
        "u_in": torch.tensor(u_in, dtype=torch.float32),
        "D_in": torch.tensor(D, dtype=torch.float32),
        "E_in": torch.tensor(float(E_in), dtype=torch.float32),
        "span": float(span),
    }
    tgt = None
    if target is not None:
        tgt = {
            "u_peak": torch.tensor(target["u_peak"], dtype=torch.float32),
            "u_res": torch.tensor(target["u_res"], dtype=torch.float32),
            "D_next": torch.tensor(target["D_next"], dtype=torch.float32),
            "f_peak": torch.tensor(target["f_peak"][idx], dtype=torch.float32),
            "f_res": torch.tensor(target["f_res"][idx], dtype=torch.float32),
            "y": torch.tensor(target["y_fail"][idx].astype(np.float32)),
        }
    return StageGraph(
        x_node=torch.tensor(x_node, dtype=torch.float32),
        x_edge=torch.tensor(x_edge, dtype=torch.float32),
        edge_index=torch.tensor(edges.T.copy(), dtype=torch.long),
        edge_kind=torch.tensor(model.kind[idx], dtype=torch.long),
        gate_in=torch.tensor(gate_in, dtype=torch.float32),
        spd=torch.tensor(spd, dtype=torch.long),
        path_mean=torch.tensor(path_mean, dtype=torch.float32),
        phys=phys, target=tgt, member_id=torch.tensor(idx, dtype=torch.long),
    )
