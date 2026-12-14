"""Cross-section and material properties (units: m, kN, kN/m^2)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Material:
    name: str
    E: float          # kN/m^2
    G: float          # kN/m^2
    fy: float         # yield / 0.2% proof strength, kN/m^2
    density: float    # kg/m^3
    eps_f: float      # fracture strain
    alpha: float      # imperfection factor of the buckling curve
    lambda0: float    # plateau slenderness of the buckling curve


STEEL_Q355 = Material("Q355", 206e6, 79e6, 355e3, 7850.0, 0.20, 0.21, 0.20)
AL_6061_T6 = Material("6061-T6", 70e6, 27e6, 240e3, 2700.0, 0.08, 0.20, 0.10)


@dataclass(frozen=True)
class Section:
    name: str
    A: float
    Iy: float   # strong axis (out-of-plane bending of the shell member)
    Iz: float
    J: float
    Wy: float
    Wz: float

    @property
    def i_min(self) -> float:
        return float(np.sqrt(min(self.Iy, self.Iz) / self.A))


def h_section(h: float, b: float, tw: float, tf: float) -> Section:
    hw = h - 2.0 * tf
    A = 2.0 * b * tf + hw * tw
    Iy = (b * h ** 3 - (b - tw) * hw ** 3) / 12.0
    Iz = 2.0 * tf * b ** 3 / 12.0 + hw * tw ** 3 / 12.0
    J = (2.0 * b * tf ** 3 + hw * tw ** 3) / 3.0
    return Section(f"H{h*1e3:.0f}x{b*1e3:.0f}x{tw*1e3:.0f}x{tf*1e3:.0f}",
                   A, Iy, Iz, J, Iy / (0.5 * h), Iz / (0.5 * b))


def chs_section(d: float, t: float) -> Section:
    di = d - 2.0 * t
    A = np.pi / 4.0 * (d ** 2 - di ** 2)
    I = np.pi / 64.0 * (d ** 4 - di ** 4)
    return Section(f"CHS{d*1e3:.0f}x{t*1e3:.0f}", A, I, I, 2.0 * I,
                   I / (0.5 * d), I / (0.5 * d))


def section_from_config(cfg: dict) -> Section:
    kind = cfg["type"].lower()
    if kind == "h":
        return h_section(cfg["h"], cfg["b"], cfg["tw"], cfg["tf"])
    if kind == "chs":
        return chs_section(cfg["d"], cfg["t"])
    raise ValueError(f"unknown section type {kind}")
