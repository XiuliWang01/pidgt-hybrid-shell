import numpy as np

from hybridshell.collapse import springs_for
from hybridshell.config import load_config
from hybridshell.frame import global_end_forces, solve
from hybridshell.geometry import build_dome
from hybridshell.structure import build_model


def _model(layout="S-A1"):
    cfg = load_config()
    return build_model(build_dome("K8", 20.0, 0.2, 4), layout, cfg)


def test_equilibrium_of_end_forces():
    m = _model()
    alive = np.ones(m.n_members, bool)
    sp = springs_for(m, np.zeros(m.n_nodes), "bi")
    r = solve(m, alive, sp, m.P, second_order=False)
    resid = -global_end_forces(m, r.forces, np.arange(m.n_members)) - m.P
    free = ~m.supports
    assert np.abs(resid[free]).max() < 1e-6 * np.abs(m.P).max()


def test_released_forces_preserve_state():
    m = _model()
    sp = springs_for(m, np.zeros(m.n_nodes), "bi")
    sp.nonlinear = False
    alive = np.ones(m.n_members, bool)
    intact = solve(m, alive, sp, m.P, second_order=False)
    R = global_end_forces(m, intact.forces, [10])
    alive[10] = False
    r = solve(m, alive, sp, m.P + R, second_order=False)
    assert np.allclose(r.u, intact.u, atol=1e-9)


def test_rigid_joints_are_stiffer():
    m = _model()
    alive = np.ones(m.n_members, bool)
    semi = solve(m, alive, springs_for(m, np.zeros(m.n_nodes), "bi"), m.P)
    rigid = solve(m, alive, springs_for(m, np.zeros(m.n_nodes), "rigid"), m.P)
    assert np.abs(rigid.u[:, 2]).max() < np.abs(semi.u[:, 2]).max()
