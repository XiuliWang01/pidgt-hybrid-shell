"""Nonlinear dynamic member-removal analysis in OpenSeesPy.

Members are modelled with corotational force-based fiber elements (four per
member, five integration points each) carrying an initial bow of L/1000.
Each member end is connected to its joint by a zero-length element whose
strong-axis rotational component follows the secant of Equation (2) and is
updated with the joint damage of Equation (3) during the analysis; the other
components are stiff.  The removed member is replaced by its static end forces,
which decay linearly to zero over t_r (Equation (6)).  Members satisfying
Equation (5) are deleted during the response, and the force they carried is
transferred to their end joints through the coupling term of Equation (3).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .collapse import classify
from .frame import fundamental_period
from .joint import (coupling_term, fixity_factor, hysteretic_energy, park_ang_term,
                    power_secant)
from .member import failure_index
from .structure import ShellModel

try:
    import openseespy.opensees as ops
except ImportError:  # pragma: no cover
    ops = None

G = 9.81


@dataclass
class DynamicOptions:
    lambda_c: float = 0.35
    n_ele: int = 4
    n_ip: int = 5
    bow: float = 1.0 / 1000.0
    damping: float = 0.02
    dt: float = 1.0e-3
    t_r_factor: float = 0.08
    duration_factor: float = 6.0       # analysed time after removal, in T1
    check_every: int = 5               # steps between damage/failure checks
    stiff_factor: float = 1.0e3
    coupling: bool = True


@dataclass
class DynamicResult:
    time: np.ndarray
    disp: np.ndarray                   # vertical displacement at the removal location
    failed: dict = field(default_factory=dict)        # member -> failure time
    D: np.ndarray | None = None
    RI: float = 1.0
    mode: str = "local"
    T1: float = 0.0
    daf: float = 1.0


class OpenSeesShell:
    def __init__(self, model: ShellModel, opt: DynamicOptions):
        if ops is None:
            raise ImportError("openseespy is required for the dynamic analysis")
        self.m = model
        self.opt = opt
        self.alive = np.ones(model.n_members, bool)
        self.D = np.zeros(model.n_nodes)
        self.PA = np.zeros(model.n_nodes)
        self.C = np.zeros(model.n_nodes)
        self.theta_max = np.zeros(model.n_nodes)
        self.tags = {}

    # ------------------------------------------------------------ model
    def _fiber_section(self, tag, e, mat):
        m = self.m
        h = m.props
        if m.is_steel[e]:
            sec = self.section_dims["steel"]
            ro = 0.5 * sec["d"]
            ri = ro - sec["t"]
            ops.section("Fiber", tag, "-GJ", float(h["G"][e] * h["J"][e]))
            ops.patch("circ", mat, 16, 2, 0.0, 0.0, float(ri), float(ro), 0.0, 360.0)
        else:
            hh, b, tw, tf = self._h_dims(e)
            ops.section("Fiber", tag, "-GJ", float(h["G"][e] * h["J"][e]))
            # local z is the web direction (strong-axis bending about local y)
            ops.patch("rect", mat, 2, 8, -b / 2, hh / 2 - tf, b / 2, hh / 2)
            ops.patch("rect", mat, 2, 8, -b / 2, -hh / 2, b / 2, -hh / 2 + tf)
            ops.patch("rect", mat, 2, 8, -tw / 2, -hh / 2 + tf, tw / 2, hh / 2 - tf)

    def _h_dims(self, e):
        sec = self.section_dims["aluminum"]
        return sec["h"], sec["b"], sec["tw"], sec["tf"]

    def build(self, section_dims: dict):
        m, opt = self.m, self.opt
        self.section_dims = section_dims
        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        ops.uniaxialMaterial("Steel01", 1, 355e3, 206e6, 0.01)
        ops.uniaxialMaterial("Steel01", 2, 240e3, 70e6, 0.01)
        ops.uniaxialMaterial("Elastic", 3, 1.0e12)
        node_mass = -m.P[:, 2] / G
        for i, x in enumerate(m.nodes):
            ops.node(i + 1, *map(float, x))
            if m.supports[i]:
                ops.fix(i + 1, 1, 1, 1, 0, 0, 0)
        nxt = m.n_nodes + 1
        ele = 1
        self.end_nodes, self.springs, self.beams, self.inner = {}, {}, {}, {}
        rot_mass = 1e-4
        for e, (a, b) in enumerate(m.members):
            R = m.R[e]
            L = m.props["L"][e]
            xa, xb = m.nodes[a], m.nodes[b]
            mat = 1 if m.is_steel[e] else 2
            sec_tag = 100000 + e
            self._fiber_section(sec_tag, e, mat)
            ops.beamIntegration("Lobatto", sec_tag, sec_tag, opt.n_ip)
            ops.geomTransf("Corotational", sec_tag, *map(float, R[2]))
            ends = []
            for xj in (xa, xb):
                ops.node(nxt, *map(float, xj))
                ends.append(nxt)
                nxt += 1
            pts = [ends[0]]
            for s in range(1, opt.n_ele):
                t = s / opt.n_ele
                xb_ = xa + t * (xb - xa) + opt.bow * L * np.sin(np.pi * t) * R[2]
                ops.node(nxt, *map(float, xb_))
                pts.append(nxt)
                nxt += 1
            pts.append(ends[1])
            m_mem = m.props["A"][e] * m.props["density"][e] * L / 1000.0
            for p in pts:
                mp = float(m_mem / len(pts))
                ops.mass(p, mp, mp, mp,
                         rot_mass, rot_mass, rot_mass)
            beams = []
            for s in range(opt.n_ele):
                ops.element("forceBeamColumn", ele, pts[s], pts[s + 1], sec_tag, sec_tag)
                beams.append(ele)
                ele += 1
            springs = []
            for j_end, (jn, en) in enumerate(((a, ends[0]), (b, ends[1]))):
                k = power_secant(0.0, m.jp["k0"][jn], m.jp["Mu"][jn], m.jp["n"][jn])
                mtag = 200000 + 2 * e + j_end
                ops.uniaxialMaterial("Elastic", mtag, float(k))
                ops.element("zeroLength", ele, int(jn) + 1, en, "-mat", 3, 3, 3, 3, mtag, 3,
                            "-dir", 1, 2, 3, 4, 5, 6, "-orient", *map(float, R[0]), *map(float, R[1]))
                ops.parameter(ele, "element", ele, "material", 5, "E")
                springs.append(ele)
                ele += 1
            self.end_nodes[e], self.beams[e], self.springs[e] = ends, beams, springs
            self.inner[e] = pts[1:-1]
        for i in range(m.n_nodes):
            mi = float(node_mass[i])
            ops.mass(i + 1, mi, mi, mi, rot_mass, rot_mass, rot_mass)

    # ------------------------------------------------------------ states
    def end_forces(self, e):
        """Local member end forces [start (6), end (6)] in the order of Equation (5)."""
        f0 = np.array(ops.eleResponse(self.beams[e][0], "localForce"))
        f1 = np.array(ops.eleResponse(self.beams[e][-1], "localForce"))
        return np.concatenate([f0[:6], f1[6:]])

    def spring_rotation(self, e):
        return np.array([ops.eleResponse(t, "deformation")[4] for t in self.springs[e]])

    def update_springs(self):
        m = self.m
        for e in np.where(self.alive)[0]:
            th = self.spring_rotation(e)
            for j_end, jn in enumerate(m.members[e]):
                D = min(self.D[jn], 0.999) if self.opt.coupling else 0.0
                k = power_secant(th[j_end], m.jp["k0"][jn], m.jp["Mu"][jn], m.jp["n"][jn], D)
                ops.updateParameter(self.springs[e][j_end], float(max(k, 1e-6 * m.jp["k0"][jn])))

    def remove_member(self, e):
        for t in self.beams[e] + self.springs[e]:
            ops.remove("element", t)
        for nd in self.end_nodes[e] + self.inner[e]:
            ops.remove("node", nd)
        self.alive[e] = False

    # ------------------------------------------------------------ analyses
    def gravity(self, steps=10):
        m = self.m
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        for i in range(m.n_nodes):
            if not m.supports[i]:
                ops.load(i + 1, *map(float, m.P[i]))
        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("UmfPack")
        ops.test("NormDispIncr", 1e-6, 50)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 1.0 / steps)
        ops.analysis("Static")
        ok = ops.analyze(steps)
        ops.loadConst("-time", 0.0)
        return ok

    def period(self):
        from .collapse import springs_for
        return fundamental_period(self.m, springs_for(self.m, np.zeros(self.m.n_nodes), "bi"))

    def run_removal(self, removed: int) -> DynamicResult:
        m, opt = self.m, self.opt
        T1 = self.period()
        t_r = opt.t_r_factor * T1
        a, b = m.members[removed]
        F = [np.array(ops.eleForce(t))[:6] for t in self.springs[removed]]
        self.remove_member(removed)
        ops.timeSeries("Path", 2, "-time", 0.0, t_r, 1e6, "-values", 1.0, 0.0, 0.0)
        ops.pattern("Plain", 2, 2)
        ops.load(int(a) + 1, *map(float, F[0]))
        ops.load(int(b) + 1, *map(float, F[1]))
        w1 = 2.0 * np.pi / T1
        ops.rayleigh(2.0 * opt.damping * w1, 0.0, 0.0, 0.0)
        ops.wipeAnalysis()
        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("UmfPack")
        ops.test("NormDispIncr", 1e-6, 30)
        ops.algorithm("Newton")
        ops.integrator("Newmark", 0.5, 0.25)
        ops.analysis("Transient")

        n_steps = int(np.ceil(opt.duration_factor * T1 / opt.dt))
        ts, us, failed = [], [], {}
        EI = m.props["E"] * m.props["Iy"]
        for step in range(n_steps):
            if ops.analyze(1, opt.dt) != 0:
                break
            t = ops.getTime()
            ts.append(t)
            us.append(0.5 * (ops.nodeDisp(int(a) + 1, 3) + ops.nodeDisp(int(b) + 1, 3)))
            if step % opt.check_every:
                continue
            alive_idx = np.where(self.alive)[0]
            forces = np.zeros((m.n_members, 12))
            rot = np.zeros((m.n_members, 2))
            for e in alive_idx:
                forces[e] = self.end_forces(e)
                rot[e] = self.spring_rotation(e)
            # Equation (3): Park-Ang part
            th = np.abs(rot)
            np.maximum.at(self.theta_max, m.members[:, 0], th[:, 0])
            np.maximum.at(self.theta_max, m.members[:, 1], th[:, 1])
            if opt.coupling:
                E_h = hysteretic_energy(self.theta_max, m.jp["k0"], m.jp["Mu"], m.jp["n"],
                                        np.minimum(self.D, 0.999))
                self.PA = np.maximum(self.PA, park_ang_term(self.theta_max, E_h, m.jp["Mu"],
                                                            m.jp["theta_u"], m.jp["beta"]))
            # Equation (5)
            Dm = self.D[m.members] if opt.coupling else np.zeros((m.n_members, 2))
            gs = fixity_factor(EI, m.props["L"], m.jp["k0"][m.members[:, 0]], Dm[:, 0])
            gt = fixity_factor(EI, m.props["L"], m.jp["k0"][m.members[:, 1]], Dm[:, 1])
            eta, chi, N, N_u, fail = failure_index(m.props, forces, gs, gt)
            for e in np.where(fail & self.alive)[0]:
                failed[int(e)] = t
                if opt.coupling:
                    inc = coupling_term(N[e], N_u[e], opt.lambda_c)
                    self.C[m.members[e]] += inc
                self.remove_member(e)
            if opt.coupling:
                self.D = np.maximum(self.D, np.minimum(1.0, self.PA + self.C))
            self.update_springs()
            if abs(us[-1]) > m.span / 20.0:
                break

        ts, us = np.array(ts), np.array(us)
        lost = ~self.alive.copy()
        lost[removed] = False
        L = m.props["L"]
        RI = float(1.0 - L[lost].sum() / L.sum())
        peak = np.abs(us).max() if us.size else 0.0
        static = self.static_reference(removed)
        return DynamicResult(time=ts, disp=us, failed=failed, D=self.D.copy(), RI=RI,
                             mode=classify(RI), T1=T1, daf=float(peak / max(static, 1e-12)))

    def static_reference(self, removed):
        """Nonlinear static vertical displacement at the removal location of the
        damaged structure (frame solver), used for the dynamic amplification factor."""
        from .collapse import springs_for
        from .frame import solve
        alive = np.ones(self.m.n_members, bool)
        alive[removed] = False
        r = solve(self.m, alive, springs_for(self.m, np.zeros(self.m.n_nodes), "bi"), self.m.P)
        a, b = self.m.members[removed]
        return abs(0.5 * (r.u[a, 2] + r.u[b, 2]))


def run_dynamic_scenario(model: ShellModel, removed: int, cfg: dict,
                         opt: DynamicOptions | None = None) -> DynamicResult:
    opt = opt or DynamicOptions(lambda_c=cfg["analysis"]["lambda_c"])
    sim = OpenSeesShell(model, opt)
    sim.build(cfg["sections"])
    if sim.gravity() != 0:
        raise RuntimeError("gravity analysis did not converge")
    return sim.run_removal(removed)
