"""Assembly of a steel-aluminum hybrid shell model from geometry and layout."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import DomeGeometry, MEMBER_TYPES
from .joint import JointParams
from .sections import AL_6061_T6, STEEL_Q355, Material, Section, section_from_config

KIND_NAMES = ("St", "Al", "SA")          # member kinds (graph edge types)
JOINT_NAMES = ("St", "Al", "SA")         # joint kinds
LAYOUTS = ("S-A1", "S-A2", "S-A3", "all-steel", "all-aluminum")


def steel_mask(geo: DomeGeometry, layout: str) -> np.ndarray:
    """Members made of steel for a given hybrid layout (Section 4.1)."""
    t = geo.member_type
    ring = geo.member_ring
    n = geo.n_rings
    if layout == "S-A1":
        if geo.shell_type == "Lamella":
            raise ValueError("S-A1 is undefined for Lamella domes")
        if geo.shell_type == "Schwedler":
            return (t == MEMBER_TYPES.index("rib")) & (np.arange(len(t)) % 3 == 0)
        return t == MEMBER_TYPES.index("rib")
    if layout == "S-A2":
        return (t == MEMBER_TYPES.index("hoop")) & (ring % 2 == 0)
    if layout == "S-A3":
        lo = geo.node_ring[geo.members].min(axis=1)
        return (lo >= n - 2) & ~((t == MEMBER_TYPES.index("hoop")) & (ring == n - 2))
    if layout == "all-steel":
        return np.ones(len(t), bool)
    if layout == "all-aluminum":
        return np.zeros(len(t), bool)
    raise ValueError(f"unknown layout {layout}")


@dataclass
class ShellModel:
    geo: DomeGeometry
    layout: str
    k_factor: float
    nodes: np.ndarray
    members: np.ndarray
    is_steel: np.ndarray
    kind: np.ndarray            # (E,) member kind index in KIND_NAMES
    joint_kind: np.ndarray      # (N,) joint kind index in JOINT_NAMES
    props: dict                 # member property arrays
    jp: dict                    # joint parameter arrays (per node)
    R: np.ndarray               # (E, 3, 3) local axes (rows x, y, z)
    supports: np.ndarray
    P: np.ndarray               # (N, 6) nodal loads, kN
    span: float

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_members(self) -> int:
        return self.members.shape[0]

    def steel_mass(self) -> float:
        m = self.props["A"] * self.props["L"] * self.props["density"] / 1000.0
        return float(m[self.is_steel].sum()), float(m[~self.is_steel].sum())


def _local_axes(nodes, members, center):
    xi, xj = nodes[members[:, 0]], nodes[members[:, 1]]
    ex = xj - xi
    L = np.linalg.norm(ex, axis=1)
    ex = ex / L[:, None]
    normal = 0.5 * (xi + xj) - center
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    ey = np.cross(normal, ex)
    ey /= np.linalg.norm(ey, axis=1)[:, None]
    ez = np.cross(ex, ey)
    return np.stack([ex, ey, ez], axis=1), L


def _tributary_area(geo: DomeGeometry) -> np.ndarray:
    area = np.zeros(geo.n_nodes)
    for a, b, c in geo.faces:
        pa, pb, pc = geo.nodes[a], geo.nodes[b], geo.nodes[c]
        s = 0.5 * np.linalg.norm(np.cross(pb - pa, pc - pa))
        area[[a, b, c]] += s / 3.0
    return area


def build_model(geo: DomeGeometry, layout: str, cfg: dict,
                k_factor: float = 1.0) -> ShellModel:
    is_steel = steel_mask(geo, layout)
    sec_st: Section = section_from_config(cfg["sections"]["steel"])
    sec_al: Section = section_from_config(cfg["sections"]["aluminum"])
    R, L = _local_axes(geo.nodes, geo.members, geo.center)

    def pick(attr_st, attr_al):
        return np.where(is_steel, attr_st, attr_al).astype(float)

    mat_st: Material = STEEL_Q355
    mat_al: Material = AL_6061_T6
    props = {
        "L": L,
        "A": pick(sec_st.A, sec_al.A),
        "Iy": pick(sec_st.Iy, sec_al.Iy),
        "Iz": pick(sec_st.Iz, sec_al.Iz),
        "J": pick(sec_st.J, sec_al.J),
        "Wy": pick(sec_st.Wy, sec_al.Wy),
        "Wz": pick(sec_st.Wz, sec_al.Wz),
        "i_min": pick(sec_st.i_min, sec_al.i_min),
        "E": pick(mat_st.E, mat_al.E),
        "G": pick(mat_st.G, mat_al.G),
        "fy": pick(mat_st.fy, mat_al.fy),
        "eps_f": pick(mat_st.eps_f, mat_al.eps_f),
        "alpha": pick(mat_st.alpha, mat_al.alpha),
        "lambda0": pick(mat_st.lambda0, mat_al.lambda0),
        "density": pick(mat_st.density, mat_al.density),
    }

    # joint classification
    N = geo.n_nodes
    has_st = np.zeros(N, bool)
    has_al = np.zeros(N, bool)
    for e, (a, b) in enumerate(geo.members):
        if is_steel[e]:
            has_st[[a, b]] = True
        else:
            has_al[[a, b]] = True
    joint_kind = np.where(has_st & has_al, 2, np.where(has_st, 0, 1))
    kind = np.where(is_steel, 0, 1)
    sa_member = is_steel & ((joint_kind[geo.members[:, 0]] == 2)
                            | (joint_kind[geo.members[:, 1]] == 2))
    kind[sa_member] = 2

    jcfg = cfg["joints"]
    al = JointParams(**jcfg["aluminum"])
    sa = JointParams(**jcfg["transition"])
    st = sa.scaled(jcfg["steel_k_ratio"], jcfg["steel_m_ratio"])
    table = {0: st, 1: al, 2: sa}
    jp = {key: np.array([getattr(table[int(k)], key) for k in joint_kind], float)
          for key in ("k0", "Mu", "n", "theta_u", "beta")}
    jp["k0"] = jp["k0"] * k_factor

    # loads: 1.2 D + 0.5 L on the tributary surface area plus member self-weight
    lcfg = cfg["loads"]
    q = lcfg["dead_factor"] * lcfg["dead"] + lcfg["live_factor"] * lcfg["live"]
    area = _tributary_area(geo)
    P = np.zeros((N, 6))
    P[:, 2] -= q * area
    w = props["A"] * props["density"] * 9.81e-3 * L * lcfg["dead_factor"]
    np.subtract.at(P[:, 2], geo.members[:, 0], 0.5 * w)
    np.subtract.at(P[:, 2], geo.members[:, 1], 0.5 * w)
    P[geo.supports] = 0.0

    return ShellModel(geo=geo, layout=layout, k_factor=k_factor,
                      nodes=geo.nodes, members=geo.members, is_steel=is_steel,
                      kind=kind, joint_kind=joint_kind, props=props, jp=jp, R=R,
                      supports=geo.supports, P=P, span=geo.span)
