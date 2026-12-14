"""Training objective of PI-DGT, Equations (13)-(15)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import Batch


class Normalizer:
    """Feature and target scaling estimated on the training graphs."""

    def __init__(self, graphs=None, state=None):
        if state is not None:
            self.__dict__.update({k: torch.as_tensor(v) for k, v in state.items()})
            return
        xn = torch.cat([g.x_node for g in graphs])
        xe = torch.cat([g.x_edge for g in graphs])
        self.xn_mean, self.xn_std = xn.mean(0), xn.std(0).clamp_min(1e-6)
        self.xe_mean, self.xe_std = xe.mean(0), xe.std(0).clamp_min(1e-6)
        u = torch.cat([torch.cat([g.target["u_peak"], g.target["u_res"]], 1) for g in graphs])
        f = torch.cat([torch.cat([g.target["f_peak"], g.target["f_res"]], 1) for g in graphs])
        self.u_std = u.std(0).clamp_min(1e-9)
        self.f_std = f.std(0).clamp_min(1e-9)

    def state_dict(self):
        return {k: v for k, v in self.__dict__.items()}

    def inputs(self, b: Batch) -> Batch:
        b.x_node = (b.x_node - self.xn_mean) / self.xn_std
        b.x_edge = (b.x_edge - self.xe_mean) / self.xe_std
        return b

    def decode(self, node_out, edge_out):
        """Map raw network outputs to physical quantities."""
        u = node_out[:, :12] * self.u_std
        D = torch.sigmoid(node_out[:, 12])
        f = edge_out[:, :24] * self.f_std
        p_logit = edge_out[:, 24]
        return {"u_peak": u[:, :6], "u_res": u[:, 6:], "D": D,
                "f_peak": f[:, :12], "f_res": f[:, 12:], "p_logit": p_logit,
                "p": torch.sigmoid(p_logit)}


def stack_targets(graphs):
    return {k: torch.cat([g.target[k] for g in graphs]) for k in graphs[0].target}


def data_loss(pred, tgt, norm: Normalizer):
    u_p = torch.cat([pred["u_peak"], pred["u_res"]], 1) / norm.u_std
    u_t = torch.cat([tgt["u_peak"], tgt["u_res"]], 1) / norm.u_std
    f_p = torch.cat([pred["f_peak"], pred["f_res"]], 1) / norm.f_std
    f_t = torch.cat([tgt["f_peak"], tgt["f_res"]], 1) / norm.f_std
    return F.mse_loss(u_p, u_t) + F.mse_loss(f_p, f_t) + F.mse_loss(pred["D"], tgt["D_next"])


def failure_loss(pred, tgt, w1: float, w0: float):
    """Class-weighted cross-entropy of Equation (15)."""
    y = tgt["y"]
    weight = torch.where(y > 0.5, torch.full_like(y, w1), torch.full_like(y, w0))
    return F.binary_cross_entropy_with_logits(pred["p_logit"], y, weight=weight)


def _nodal_sum(f, R, edge_index, n_nodes):
    """sum_j T_ij^T f_ij at every joint (Equation (13))."""
    Rt = R.transpose(1, 2)
    out = f.new_zeros(n_nodes, 6)
    for end, nodes in ((0, edge_index[0]), (1, edge_index[1])):
        o = 6 * end
        out.index_add_(0, nodes, torch.cat([(Rt @ f[:, o:o + 3, None]).squeeze(-1),
                                             (Rt @ f[:, o + 3:o + 6, None]).squeeze(-1)], 1))
    return out


def equilibrium_residual(f_res, g) -> torch.Tensor:
    ph = g.phys
    s = _nodal_sum(f_res, ph["R"], g.edge_index, g.x_node.shape[0])
    r = (s - ph["P"])[ph["free"]]
    p2 = (ph["P"][ph["free"]] ** 2).sum(1)
    eps = p2.mean().clamp_min(1e-9)
    return ((r ** 2).sum(1) / (p2 + eps)).mean()


def member_energy_t(f, ph):
    U = f[:, 6] ** 2 * ph["L"] / (2 * ph["EA"]) + f[:, 9] ** 2 * ph["L"] / (2 * ph["GJ"])
    U = U + ph["L"] / (6 * ph["EIy"]) * (f[:, 4] ** 2 - f[:, 4] * f[:, 10] + f[:, 10] ** 2)
    U = U + ph["L"] / (6 * ph["EIz"]) * (f[:, 5] ** 2 - f[:, 5] * f[:, 11] + f[:, 11] ** 2)
    return U


def joint_energy_t(M, k0, Mu, n, D, n_int: int = 16):
    """Integral of Equation (2) up to the rotation that carries moment M."""
    D = D.clamp(0.0, 0.99)
    theta0 = Mu / k0
    m = (M.abs() / ((1 - D) * Mu)).clamp(max=0.99)
    theta = theta0 * m / (1 - m ** n).clamp_min(1e-6) ** (1 / n)
    s = torch.linspace(0, 1, n_int, device=M.device)
    t = theta[..., None] * s
    Mt = (1 - D)[..., None] * k0[..., None] * t / (1 + (t / theta0[..., None]) ** n[..., None]) ** (1 / n[..., None])
    return torch.trapezoid(Mt, t, dim=-1)


def energy_residual(u_peak, f_peak, g) -> torch.Tensor:
    """Pseudo-static energy balance (Equation (14)) written between the input
    state of the stage and its peak state, normalised by the gravity work.
    The joint term integrates Equation (2) with the damage of the stage."""
    ph = g.phys
    W_tot = (ph["P"][:, :3] * u_peak[:, :3]).sum()
    W = W_tot - (ph["P"][:, :3] * ph["u_in"][:, :3]).sum()
    U = member_energy_t(f_peak, ph).sum()
    Dn = ph["D_in"][g.edge_index.T]                                     # (E, 2)
    M = torch.stack([f_peak[:, 4], f_peak[:, 10]], 1)
    U = U + joint_energy_t(M, ph["k0"], ph["Mu"], ph["n"], Dn).sum()
    eps = 1e-3 * ph["P"][:, 2].abs().sum() * ph["span"] / 1000.0
    r = ((W - (U - ph["E_in"])) / (W_tot.abs() + eps)) ** 2
    return r.clamp(max=1.0)


def physics_losses(pred, graphs, b: Batch):
    eq, en = [], []
    for i, g in enumerate(graphs):
        ns, ne = b.node_ptr[i], b.node_ptr[i + 1]
        es, ee = b.edge_ptr[i], b.edge_ptr[i + 1]
        eq.append(equilibrium_residual(pred["f_res"][es:ee], g))
        en.append(energy_residual(pred["u_peak"][ns:ne], pred["f_peak"][es:ee], g))
    return torch.stack(eq).mean(), torch.stack(en).mean()


def total_loss(pred, graphs, b: Batch, norm: Normalizer, cfg: dict):
    tgt = stack_targets(graphs)
    l_data = data_loss(pred, tgt, norm)
    l_fail = failure_loss(pred, tgt, cfg["w1"], cfg["w0"])
    l_eq, l_en = physics_losses(pred, graphs, b)
    loss = (l_data + cfg["lambda_eq"] * l_eq + cfg["lambda_en"] * l_en
            + cfg["lambda_fail"] * l_fail)
    return loss, {"data": l_data.item(), "eq": l_eq.item(), "en": l_en.item(),
                  "fail": l_fail.item()}
