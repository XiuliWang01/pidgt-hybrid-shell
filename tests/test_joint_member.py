import numpy as np

from hybridshell.joint import (fit_power_model, fixity_factor, power_moment,
                               power_rotation)
from hybridshell.member import buckling_reduction, effective_length_factor


def test_power_model_inverse():
    th = np.linspace(0.001, 0.15, 20)
    M = power_moment(th, 120.0, 6.5, 1.6, D=0.3)
    assert np.allclose(power_rotation(M, 120.0, 6.5, 1.6, D=0.3, m_cap=1.0), th, rtol=1e-6)


def test_damage_scales_curve():
    th = np.linspace(0, 0.1, 5)
    assert np.allclose(power_moment(th, 100, 5, 1.5, D=0.4), 0.6 * power_moment(th, 100, 5, 1.5))


def test_fit_recovers_parameters():
    th = np.linspace(0, 0.12, 60)
    M = power_moment(th, 150.0, 8.0, 1.3)
    fit = fit_power_model(th, M)
    assert abs(fit["k0"] / 150.0 - 1) < 1e-3 and fit["r2"] > 0.9999


def test_fixity_and_effective_length():
    assert np.isclose(fixity_factor(1.0, 1.0, 1e12, 0.0), 1.0)
    assert fixity_factor(1.0, 1.0, 1.0, 0.999) < 0.01
    assert np.isclose(effective_length_factor(1.0, 1.0), 0.5)
    assert np.isclose(effective_length_factor(0.0, 0.0), 1.0)


def test_buckling_curve():
    assert buckling_reduction(0.05, 0.2, 0.1) == 1.0
    chi = buckling_reduction(np.array([0.5, 1.0, 2.0]), 0.2, 0.1)
    assert np.all(np.diff(chi) < 0)
