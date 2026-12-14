"""Geometry of single-layer spherical reticulated shells.

Kiewitt-8 (K8), Schwedler and Lamella domes are generated on a spherical cap
whose base lies on z = 0.  Members carry a topological type (``rib``,
``diag``, ``hoop``), the ring index of their outer end and the sector index,
which are used to assign hybrid layouts and to select removal scenarios.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

MEMBER_TYPES = ("rib", "diag", "hoop")


@dataclass
class DomeGeometry:
    shell_type: str
    span: float
    rise: float
    n_rings: int
    nodes: np.ndarray            # (N, 3)
    node_ring: np.ndarray        # (N,)
    members: np.ndarray          # (E, 2) node indices
    member_type: np.ndarray      # (E,) index into MEMBER_TYPES
    member_ring: np.ndarray      # (E,) ring index of the outer end
    member_sector: np.ndarray    # (E,) sector index (-1 if undefined)
    supports: np.ndarray         # (N,) bool
    center: np.ndarray           # (3,) sphere centre
    faces: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), int))

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_members(self) -> int:
        return self.members.shape[0]

    def member_lengths(self) -> np.ndarray:
        d = self.nodes[self.members[:, 1]] - self.nodes[self.members[:, 0]]
        return np.linalg.norm(d, axis=1)


def _sphere(span: float, rise: float):
    radius = (0.25 * span ** 2 + rise ** 2) / (2.0 * rise)
    phi_max = np.arcsin(0.5 * span / radius)
    center = np.array([0.0, 0.0, rise - radius])
    return radius, phi_max, center


def _point(radius, center, phi, theta):
    return center + radius * np.array(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
    )


def _triangles(n_nodes: int, members: np.ndarray) -> np.ndarray:
    adj = [set() for _ in range(n_nodes)]
    for a, b in members:
        adj[a].add(b)
        adj[b].add(a)
    tris = set()
    for a, b in members:
        for c in adj[a] & adj[b]:
            tris.add(tuple(sorted((int(a), int(b), int(c)))))
    return np.array(sorted(tris), dtype=int).reshape(-1, 3)


def _finish(shell_type, span, rise, n_rings, nodes, node_ring, mem, mtype,
            mring, msector, center) -> DomeGeometry:
    members = np.array(mem, dtype=int)
    supports = node_ring == n_rings
    geo = DomeGeometry(
        shell_type=shell_type, span=span, rise=rise, n_rings=n_rings,
        nodes=np.asarray(nodes, float), node_ring=np.asarray(node_ring, int),
        members=members, member_type=np.asarray(mtype, int),
        member_ring=np.asarray(mring, int),
        member_sector=np.asarray(msector, int), supports=supports,
        center=center,
    )
    geo.faces = _triangles(geo.n_nodes, members)
    return geo


def kiewitt8(span: float, rise_to_span: float, n_rings: int) -> DomeGeometry:
    """Kiewitt-8 dome: ring i carries 8*i joints, 1 + 4n(n+1) joints in total."""
    rise = span * rise_to_span
    radius, phi_max, center = _sphere(span, rise)
    nodes, node_ring, index = [_point(radius, center, 0.0, 0.0)], [0], {(0, 0): 0}
    for i in range(1, n_rings + 1):
        phi = phi_max * i / n_rings
        for k in range(8 * i):
            index[(i, k)] = len(nodes)
            nodes.append(_point(radius, center, phi, 2.0 * np.pi * k / (8 * i)))
            node_ring.append(i)

    mem, mtype, mring, msector = [], [], [], []
    seen = set()

    def add(a, b, t, ring, sector):
        key = (min(a, b), max(a, b))
        if key in seen:
            return
        seen.add(key)
        mem.append(key)
        mtype.append(MEMBER_TYPES.index(t))
        mring.append(ring)
        msector.append(sector)

    for i in range(1, n_rings + 1):
        for m in range(8):
            if i == 1:
                add(0, index[(1, m)], "rib", 1, m)
                continue
            for jp in range(i):
                a = index[(i - 1, (m * (i - 1) + jp) % (8 * (i - 1)))]
                b1 = index[(i, (m * i + jp) % (8 * i))]
                add(a, b1, "rib" if jp == 0 else "diag", i, m)
                if jp < i - 1:
                    b2 = index[(i, (m * i + jp + 1) % (8 * i))]
                    add(a, b2, "diag", i, m)
        for k in range(8 * i):
            add(index[(i, k)], index[(i, (k + 1) % (8 * i))], "hoop", i, k // i)
    return _finish("K8", span, rise, n_rings, nodes, np.array(node_ring),
                   mem, mtype, mring, msector, center)


def schwedler(span: float, rise_to_span: float, n_rings: int,
              n_meridians: int = 24) -> DomeGeometry:
    """Schwedler dome with meridional ribs, hoops and one diagonal per panel."""
    rise = span * rise_to_span
    radius, phi_max, center = _sphere(span, rise)
    nodes, node_ring, index = [_point(radius, center, 0.0, 0.0)], [0], {}
    for i in range(1, n_rings + 1):
        phi = phi_max * i / n_rings
        for k in range(n_meridians):
            index[(i, k)] = len(nodes)
            nodes.append(_point(radius, center, phi, 2.0 * np.pi * k / n_meridians))
            node_ring.append(i)
    sec = n_meridians // 8
    mem, mtype, mring, msector = [], [], [], []
    for i in range(1, n_rings + 1):
        for k in range(n_meridians):
            a = 0 if i == 1 else index[(i - 1, k)]
            mem.append((a, index[(i, k)])); mtype.append(0); mring.append(i); msector.append(k // sec)
            mem.append((index[(i, k)], index[(i, (k + 1) % n_meridians)]))
            mtype.append(2); mring.append(i); msector.append(k // sec)
            if i > 1:
                mem.append((index[(i - 1, k)], index[(i, (k + 1) % n_meridians)]))
                mtype.append(1); mring.append(i); msector.append(k // sec)
    return _finish("Schwedler", span, rise, n_rings, nodes, np.array(node_ring),
                   mem, mtype, mring, msector, center)


def lamella(span: float, rise_to_span: float, n_rings: int,
            n_per_ring: int = 32) -> DomeGeometry:
    """Lamella dome: staggered rings joined by two diagonal families and hoops."""
    rise = span * rise_to_span
    radius, phi_max, center = _sphere(span, rise)
    nodes, node_ring, index = [_point(radius, center, 0.0, 0.0)], [0], {}
    for i in range(1, n_rings + 1):
        phi = phi_max * i / n_rings
        shift = 0.5 * (i % 2)
        for k in range(n_per_ring):
            index[(i, k)] = len(nodes)
            nodes.append(_point(radius, center, phi,
                                2.0 * np.pi * (k + shift) / n_per_ring))
            node_ring.append(i)
    sec = n_per_ring // 8
    mem, mtype, mring, msector = [], [], [], []
    for i in range(1, n_rings + 1):
        for k in range(n_per_ring):
            if i == 1:
                if k % 2 == 0:
                    mem.append((0, index[(1, k)])); mtype.append(1); mring.append(1); msector.append(k // sec)
            else:
                off = 1 if i % 2 == 0 else 0
                a = index[(i, k)]
                mem.append((index[(i - 1, (k - 1 + off) % n_per_ring)], a))
                mtype.append(1); mring.append(i); msector.append(k // sec)
                mem.append((index[(i - 1, (k + off) % n_per_ring)], a))
                mtype.append(1); mring.append(i); msector.append(k // sec)
            mem.append((index[(i, k)], index[(i, (k + 1) % n_per_ring)]))
            mtype.append(2); mring.append(i); msector.append(k // sec)
    return _finish("Lamella", span, rise, n_rings, nodes, np.array(node_ring),
                   mem, mtype, mring, msector, center)


def build_dome(shell_type: str, span: float, rise_to_span: float,
               n_rings: int | None = None) -> DomeGeometry:
    if n_rings is None:
        n_rings = int(round(span / 5.0))
    shell_type = shell_type.upper()
    if shell_type == "K8":
        return kiewitt8(span, rise_to_span, n_rings)
    if shell_type == "SCHWEDLER":
        return schwedler(span, rise_to_span, n_rings)
    if shell_type == "LAMELLA":
        return lamella(span, rise_to_span, n_rings)
    raise ValueError(f"unknown shell type {shell_type}")


def select_removal_scenarios(geo: DomeGeometry, per_type: int = 8,
                             sector: int = 0) -> list[int]:
    """Pick ``per_type`` rib, diagonal and hoop members of one sector, spread
    from the crown to the supports (Section 4.1)."""
    chosen: list[int] = []
    for t in range(3):
        idx = np.where((geo.member_type == t) & (geo.member_sector == sector)
                       & ~(geo.supports[geo.members[:, 0]] & geo.supports[geo.members[:, 1]]))[0]
        if idx.size == 0:
            continue
        idx = idx[np.argsort(geo.member_ring[idx], kind="stable")]
        picks = np.unique(np.linspace(0, idx.size - 1, min(per_type, idx.size)).round().astype(int))
        chosen.extend(int(i) for i in idx[picks])
    return chosen
