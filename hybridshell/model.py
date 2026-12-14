"""Physics-informed damage-gated heterogeneous graph transformer (PI-DGT),
Equations (7)-(12)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

N_KINDS = 3
NODE_OUT = 13   # peak u (6), residual u (6), damage logit (1)
EDGE_OUT = 25   # peak end forces (12), residual end forces (12), failure logit (1)


def mlp(d_in: int, d_out: int, hidden: int | None = None, depth: int = 2) -> nn.Sequential:
    hidden = hidden or d_out
    layers: list[nn.Module] = []
    d = d_in
    for _ in range(depth - 1):
        layers += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


@dataclass
class Batch:
    x_node: torch.Tensor
    x_edge: torch.Tensor
    edge_index: torch.Tensor
    edge_kind: torch.Tensor
    gate_in: torch.Tensor
    node_ptr: list
    edge_ptr: list
    spd: list
    path_mean: list


def collate(graphs) -> Batch:
    node_ptr, edge_ptr = [0], [0]
    ei = []
    for g in graphs:
        ei.append(g.edge_index + node_ptr[-1])
        node_ptr.append(node_ptr[-1] + g.x_node.shape[0])
        edge_ptr.append(edge_ptr[-1] + g.x_edge.shape[0])
    return Batch(
        x_node=torch.cat([g.x_node for g in graphs]),
        x_edge=torch.cat([g.x_edge for g in graphs]),
        edge_index=torch.cat(ei, dim=1),
        edge_kind=torch.cat([g.edge_kind for g in graphs]),
        gate_in=torch.cat([g.gate_in for g in graphs]),
        node_ptr=node_ptr, edge_ptr=edge_ptr,
        spd=[g.spd for g in graphs], path_mean=[g.path_mean for g in graphs],
    )


class TypedMLP(nn.Module):
    """One MLP per member kind (or a shared one when heterogeneity is off)."""

    def __init__(self, d_in, d_out, heterogeneous: bool):
        super().__init__()
        self.heterogeneous = heterogeneous
        n = N_KINDS if heterogeneous else 1
        self.nets = nn.ModuleList([mlp(d_in, d_out) for _ in range(n)])

    def forward(self, x, kind):
        if not self.heterogeneous:
            return self.nets[0](x)
        out = x.new_zeros(x.shape[0], self.nets[0][-1].out_features)
        for k, net in enumerate(self.nets):
            m = kind == k
            if m.any():
                out[m] = net(x[m])
        return out


class DGTLayer(nn.Module):
    def __init__(self, d: int, heads: int, max_spd: int, cfg: dict):
        super().__init__()
        self.d, self.heads, self.dh = d, heads, d // heads
        self.max_spd = max_spd
        self.use_gate = cfg.get("damage_gate", True)
        self.use_attn = cfg.get("global_attention", True)
        self.use_path = cfg.get("path_bias", True)
        het = cfg.get("heterogeneous", True)
        self.gate = nn.Linear(5, d)                                   # Equation (8)
        self.edge_update = TypedMLP(3 * d, d, het)                    # Equation (9)
        self.node_update = mlp(2 * d, d)                              # psi_v in Equation (11)
        self.norm = nn.LayerNorm(d)
        if self.use_attn:
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, d, bias=False)
            self.v = nn.Linear(d, d, bias=False)
            self.spd_bias = nn.Embedding(max_spd + 2, heads)          # b_spd
            self.path_bias = nn.Linear(2, heads, bias=False)          # w_d

    def attention(self, h, b: Batch):
        out = torch.zeros_like(h)
        q, k, v = self.q(h), self.k(h), self.v(h)
        for g in range(len(b.spd)):
            s, e = b.node_ptr[g], b.node_ptr[g + 1]
            n = e - s
            qg = q[s:e].view(n, self.heads, self.dh).transpose(0, 1)
            kg = k[s:e].view(n, self.heads, self.dh).transpose(0, 1)
            vg = v[s:e].view(n, self.heads, self.dh).transpose(0, 1)
            logits = qg @ kg.transpose(1, 2) / self.dh ** 0.5           # (H, n, n)
            spd = b.spd[g].clamp(min=-1, max=self.max_spd)
            spd = torch.where(spd < 0, torch.full_like(spd, self.max_spd + 1), spd)
            logits = logits + self.spd_bias(spd).permute(2, 0, 1)
            if self.use_path:
                logits = logits + self.path_bias(b.path_mean[g]).permute(2, 0, 1)
            alpha = torch.softmax(logits, dim=-1)                         # Equation (10)
            out[s:e] = (alpha @ vg).transpose(0, 1).reshape(n, self.d)
        return out

    def forward(self, h, e, b: Batch):
        src, dst = b.edge_index
        if self.use_gate:
            g = torch.sigmoid(self.gate(b.gate_in))
        else:
            g = torch.ones_like(e)
        e_new = e + g * self.edge_update(torch.cat([h[src], h[dst], e], dim=-1), b.edge_kind)
        agg = torch.zeros_like(h)
        agg.index_add_(0, src, e_new)
        agg.index_add_(0, dst, e_new)
        upd = self.node_update(torch.cat([h, agg], dim=-1))
        glob = self.attention(h, b) if self.use_attn else 0.0
        return self.norm(h + upd + glob), e_new


class PIDGT(nn.Module):
    def __init__(self, node_in: int, edge_in: int, cfg: dict):
        super().__init__()
        d = cfg.get("hidden", 192)
        het = cfg.get("heterogeneous", True)
        self.node_enc = mlp(node_in, d)                                # phi_v
        self.edge_enc = TypedMLP(edge_in, d, het)                      # phi_kappa
        self.layers = nn.ModuleList([
            DGTLayer(d, cfg.get("heads", 4), cfg.get("max_spd", 64), cfg)
            for _ in range(cfg.get("layers", 6))])
        self.node_dec = mlp(d, NODE_OUT, d)                            # H_u, H_D
        self.edge_dec = mlp(d, EDGE_OUT, d)                            # H_f, H_p

    def forward(self, b: Batch):
        h = self.node_enc(b.x_node)
        e = self.edge_enc(b.x_edge, b.edge_kind)
        for layer in self.layers:
            h, e = layer(h, e, b)
        return self.node_dec(h), self.edge_dec(e)                      # Equation (12)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
