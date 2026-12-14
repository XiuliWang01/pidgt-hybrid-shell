import numpy as np

from hybridshell.geometry import build_dome, kiewitt8, select_removal_scenarios


def test_kiewitt8_joint_count():
    for n, expected in ((8, 289), (10, 441), (12, 625), (16, 1089)):
        assert kiewitt8(10.0 * n / 2, 0.2, n).n_nodes == expected


def test_kiewitt8_is_triangulated_disk():
    geo = kiewitt8(40.0, 0.2, 8)
    V, E, F = geo.n_nodes, geo.n_members, len(geo.faces)
    assert V - E + F == 1
    assert len(np.unique(np.sort(geo.members, axis=1), axis=0)) == E


def test_rise_and_supports():
    geo = build_dome("K8", 50.0, 0.2, 10)
    assert np.isclose(geo.nodes[:, 2].max(), 10.0)
    assert np.allclose(geo.nodes[geo.supports, 2], 0.0, atol=1e-9)
    assert geo.supports.sum() == 80


def test_removal_scenarios():
    geo = build_dome("K8", 40.0, 0.2, 8)
    sc = select_removal_scenarios(geo, 8)
    assert len(sc) == 24
    assert set(geo.member_type[sc]) == {0, 1, 2}
