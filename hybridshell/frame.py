"""Second-order 3D frame solver with semi-rigid member-end springs.

Each member is a 3D Euler-Bernoulli beam with a linearised geometric
stiffness.  The out-of-plane (strong-axis) rotation at each member end is
connected to the joint through a rotational spring whose secant stiffness
follows Equation (2); the internal member-end rotations are condensed out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, eigh
from scipy.sparse import coo_matrix

from .joint import power_secant
from .structure import ShellModel

RIGID_SPRING = 1.0e3      # multiplier of 4EI/L used for rigid joints
GROUND_ROT = 1.0e-6       # regularising rotational stiffness to ground, kN m/rad


@dataclass
class SpringState:
    """Spring description for the alive members (arrays of shape (E, 2))."""
    k0: np.ndarray
    Mu: np.ndarray
    n: np.ndarray
    D: np.ndarray
    rigid: bool = False
    nonlinear: bool = True


@dataclass
class FrameResult:
    u: np.ndarray             # (N, 6) nodal displacements/rotations
    forces: np.ndarray        # (E, 12) local end forces of alive members (0 for others)
    spring_rot: np.ndarray    # (E, 2) spring rotations
    stable: bool
    converged: bool
    mode: np.ndarray | None = None   # (N,) normalised instability mode amplitude


def _elastic_local(props, idx):
    L = props["L"][idx]; A = props["A"][idx]; E = props["E"][idx]; G = props["G"][idx]
    Iy = props["Iy"][idx]; Iz = props["Iz"][idx]; J = props["J"][idx]
    n = idx.size
    k = np.zeros((n, 12, 12))
    ea = E * A / L
    gj = G * J / L
    for a, b, s in ((0, 0, 1), (6, 6, 1), (0, 6, -1)):
        k[:, a, b] += s * ea
    for a, b, s in ((3, 3, 1), (9, 9, 1), (3, 9, -1)):
        k[:, a, b] += s * gj
    # bending in local x-y plane (v, theta_z): dofs 1, 5, 7, 11
    c = E * Iz / L ** 3
    sub = np.array([[12, 6, -12, 6], [6, 4, -6, 2], [-12, -6, 12, -6], [6, 2, -6, 4]], float)
    d = [1, 5, 7, 11]
    for i in range(4):
        for j in range(4):
            p = (L if i in (1, 3) else 1.0) * (L if j in (1, 3) else 1.0)
            k[:, d[i], d[j]] += c * sub[i, j] * p
    # bending in local x-z plane (w, theta_y): dofs 2, 4, 8, 10
    c = E * Iy / L ** 3
    sub = np.array([[12, -6, -12, -6], [-6, 4, 6, 2], [-12, 6, 12, 6], [-6, 2, 6, 4]], float)
    d = [2, 4, 8, 10]
    for i in range(4):
        for j in range(4):
            p = (L if i in (1, 3) else 1.0) * (L if j in (1, 3) else 1.0)
            k[:, d[i], d[j]] += c * sub[i, j] * p
    for a in range(12):
        for b in range(a):
            k[:, a, b] = k[:, b, a]
    return k


def _geometric_local(props, idx, N):
    """Linearised geometric stiffness, N tension positive (kN)."""
    L = props["L"][idx]
    n = idx.size
    kg = np.zeros((n, 12, 12))
    c = N / (30.0 * L)
    s1 = np.array([[36, 3, -36, 3], [3, 4, -3, -1], [-36, -3, 36, -3], [3, -1, -3, 4]], float)
    s2 = np.array([[36, -3, -36, -3], [-3, 4, 3, -1], [-36, 3, 36, 3], [-3, -1, 3, 4]], float)
    for d, s in (([1, 5, 7, 11], s1), ([2, 4, 8, 10], s2)):
        for i in range(4):
            for j in range(4):
                p = (L if i in (1, 3) else 1.0) * (L if j in (1, 3) else 1.0)
                kg[:, d[i], d[j]] += c * s[i, j] * p
    return kg


def _condense(km, ks):
    """Condense the internal strong-axis member-end rotations.

    km: (n, 12, 12) member stiffness in member dofs; ks: (n, 2) spring
    stiffness at the two ends.  Returns the 12x12 condensed stiffness and the
    operator that recovers internal rotations from external dofs.
    """
    n = km.shape[0]
    ext = [0, 1, 2, 3, 5, 6, 7, 8, 9, 11]   # dofs shared directly with the joint
    K = np.zeros((n, 14, 14))
    # external ordering 0..11 (joint dofs), internal 12, 13 (member rotations)
    mp = {d: d for d in ext}
    mp[4], mp[10] = 12, 13
    order = [mp[d] for d in range(12)]
    order = np.array(order)
    K[:, order[:, None], order[None, :]] = km
    for end, (je, ji) in enumerate(((4, 12), (10, 13))):
        k = ks[:, end]
        K[:, je, je] += k; K[:, ji, ji] += k
        K[:, je, ji] -= k; K[:, ji, je] -= k
    Kee = K[:, :12, :12]; Kei = K[:, :12, 12:]; Kii = K[:, 12:, 12:]
    Kii_inv = np.linalg.inv(Kii)
    recover = -Kii_inv @ Kei.transpose(0, 2, 1)       # (n, 2, 12)
    Kc = Kee + Kei @ recover
    return Kc, recover


def _transform(R):
    n = R.shape[0]
    T = np.zeros((n, 12, 12))
    for b in range(4):
        T[:, 3 * b:3 * b + 3, 3 * b:3 * b + 3] = R
    return T


def spring_stiffness(model: ShellModel, idx, springs: SpringState, theta):
    props = model.props
    if springs.rigid:
        k = RIGID_SPRING * 4.0 * props["E"][idx] * props["Iy"][idx] / props["L"][idx]
        return np.stack([k, k], axis=1)
    D = np.minimum(springs.D[idx], 1.0)
    floor = 1e-6 * springs.k0[idx]
    if springs.nonlinear:
        k = power_secant(theta, springs.k0[idx], springs.Mu[idx], springs.n[idx], D)
    else:
        k = (1.0 - D) * springs.k0[idx]
    return np.maximum(k, floor)


def solve(model: ShellModel, alive: np.ndarray, springs: SpringState,
          load: np.ndarray, second_order: bool = True, max_iter: int = 25,
          tol: float = 1e-5, relax: float = 0.6) -> FrameResult:
    """Static solution of the alive structure under nodal loads ``load`` (N, 6)."""
    N = model.n_nodes
    idx = np.where(alive)[0]
    mem = model.members[idx]
    T = _transform(model.R[idx])
    ke = _elastic_local(model.props, idx)

    connected = np.zeros(N, bool)
    connected[mem.ravel()] = True
    fixed = np.zeros((N, 6), bool)
    fixed[model.supports, :3] = True
    fixed[~connected, :] = True
    free = ~fixed.ravel()

    dof = np.concatenate([6 * mem[:, :1] + np.arange(6), 6 * mem[:, 1:] + np.arange(6)], axis=1)
    theta = np.zeros((idx.size, 2))
    Naxial = np.zeros(idx.size)
    u = np.zeros(6 * N)
    stable, converged = True, False
    Kc = recover = None
    ks = spring_stiffness(model, idx, springs, theta)
    F = load.ravel()
    for it in range(max_iter):
        km = ke + (_geometric_local(model.props, idx, Naxial) if second_order else 0.0)
        Kc, recover = _condense(km, ks)
        Kg = T.transpose(0, 2, 1) @ Kc @ T
        rows = np.broadcast_to(dof[:, :, None], Kg.shape).ravel()
        cols = np.broadcast_to(dof[:, None, :], Kg.shape).ravel()
        K = coo_matrix((Kg.ravel(), (rows, cols)), shape=(6 * N, 6 * N)).toarray()
        K[np.arange(3, 6 * N, 6), np.arange(3, 6 * N, 6)] += GROUND_ROT
        K[np.arange(4, 6 * N, 6), np.arange(4, 6 * N, 6)] += GROUND_ROT
        K[np.arange(5, 6 * N, 6), np.arange(5, 6 * N, 6)] += GROUND_ROT
        Kff = K[np.ix_(free, free)]
        try:
            c = cho_factor(Kff, check_finite=False)
        except LinAlgError:
            stable = False
            break
        u_new = np.zeros(6 * N)
        u_new[free] = cho_solve(c, F[free], check_finite=False)
        ue = np.einsum("eij,ej->ei", T, u_new[dof])
        f_loc = np.einsum("eij,ej->ei", Kc, ue)
        th_int = np.einsum("eij,ej->ei", recover, ue)
        theta_new = ue[:, [4, 10]] - th_int
        Naxial_new = f_loc[:, 6]
        du = np.linalg.norm(u_new - u) / max(np.linalg.norm(u_new), 1e-12)
        u = u_new
        theta = theta_new
        Naxial = Naxial_new if it == 0 else relax * Naxial_new + (1 - relax) * Naxial
        if not (springs.nonlinear and not springs.rigid) and not second_order:
            converged = True
            break
        ks_new = spring_stiffness(model, idx, springs, theta)
        ks = relax * ks_new + (1.0 - relax) * ks
        if it > 0 and du < tol:
            converged = True
            break

    mode = None
    if not stable:
        mode = _instability_mode(Kff, free, N)
    forces = np.zeros((model.n_members, 12))
    spring_rot = np.zeros((model.n_members, 2))
    if stable:
        ue = np.einsum("eij,ej->ei", T, u[dof])
        forces[idx] = np.einsum("eij,ej->ei", Kc, ue)
        spring_rot[idx] = ue[:, [4, 10]] - np.einsum("eij,ej->ei", recover, ue)
    return FrameResult(u=u.reshape(N, 6), forces=forces, spring_rot=spring_rot,
                       stable=stable, converged=converged, mode=mode)


def _instability_mode(Kff, free, N):
    w, v = eigh(Kff, subset_by_index=[0, 0], check_finite=False)
    vec = np.zeros(6 * N)
    vec[free] = v[:, 0]
    amp = np.linalg.norm(vec.reshape(N, 6)[:, :3], axis=1)
    return amp / max(amp.max(), 1e-12)


def global_end_forces(model: ShellModel, forces: np.ndarray, members_idx) -> np.ndarray:
    """Nodal forces (N, 6) exerted on the joints by the given members' end
    forces, i.e. -sum T^T f."""
    out = np.zeros((model.n_nodes, 6))
    if len(members_idx) == 0:
        return out
    idx = np.asarray(members_idx)
    T = _transform(model.R[idx])
    fg = np.einsum("eji,ej->ei", T, forces[idx])
    a, b = model.members[idx, 0], model.members[idx, 1]
    np.subtract.at(out, a, fg[:, :6])
    np.subtract.at(out, b, fg[:, 6:])
    return out


def fundamental_period(model: ShellModel, springs: SpringState, g: float = 9.81) -> float:
    """First natural period of the intact shell with lumped translational mass
    from the gravity combination and the member self-weight."""
    N = model.n_nodes
    idx = np.arange(model.n_members)
    mem = model.members
    T = _transform(model.R)
    ke = _elastic_local(model.props, idx)
    ks = spring_stiffness(model, idx, springs, np.zeros((idx.size, 2)))
    Kc, _ = _condense(ke, ks)
    Kg = T.transpose(0, 2, 1) @ Kc @ T
    dof = np.concatenate([6 * mem[:, :1] + np.arange(6), 6 * mem[:, 1:] + np.arange(6)], axis=1)
    rows = np.broadcast_to(dof[:, :, None], Kg.shape).ravel()
    cols = np.broadcast_to(dof[:, None, :], Kg.shape).ravel()
    K = coo_matrix((Kg.ravel(), (rows, cols)), shape=(6 * N, 6 * N)).toarray()
    m_node = np.abs(model.P[:, 2]) / g
    m_mem = model.props["A"] * model.props["L"] * model.props["density"] / 1000.0
    np.add.at(m_node, mem[:, 0], 0.5 * m_mem)
    np.add.at(m_node, mem[:, 1], 0.5 * m_mem)
    free = np.ones((N, 6), bool)
    free[model.supports, :3] = False
    free[:, 3:] = False
    trans = free.ravel()
    # condense rotational dofs statically
    rot = np.zeros((N, 6), bool)
    rot[:, 3:] = True
    rot = rot.ravel()
    K[np.where(rot)[0], np.where(rot)[0]] += GROUND_ROT
    Ktt = K[np.ix_(trans, trans)]
    Ktr = K[np.ix_(trans, rot)]
    Krr = K[np.ix_(rot, rot)]
    Kred = Ktt - Ktr @ np.linalg.solve(Krr, Ktr.T)
    M = np.repeat(m_node, 3)[free[:, :3].ravel()]
    Ms = 1.0 / np.sqrt(M)
    w2 = eigh(Ms[:, None] * Kred * Ms[None, :], subset_by_index=[0, 0],
              eigvals_only=True, check_finite=False)[0]
    return float(2.0 * np.pi / np.sqrt(max(w2, 1e-12)))
