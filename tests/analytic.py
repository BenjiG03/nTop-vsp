"""Closed-form answers for the E2E tests (scipy's root finders, independent of the drivers' own)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize_scalar

GAMMA = 1.4


def cp_max_rayleigh(mach, g=GAMMA):
    """Stagnation Cp behind a normal shock (Rayleigh pitot formula)."""
    m2 = mach * mach
    p02 = ((g + 1) ** 2 * m2 / (4 * g * m2 - 2 * (g - 1))) ** (g / (g - 1)) * (1 - g + 2 * g * m2) / (g + 1)
    return 2.0 / (g * m2) * (p02 - 1.0)


def deflection(mach, beta, g=GAMMA):
    """Flow turning behind an oblique shock of angle ``beta`` (theta-beta-M)."""
    return np.arctan(2.0 / np.tan(beta) * (mach**2 * np.sin(beta) ** 2 - 1.0) / (mach**2 * (g + np.cos(2.0 * beta)) + 2.0))


def oblique_shock_cp(mach, theta, g=GAMMA):
    """Cp behind the weak oblique shock turning the flow through theta."""
    if theta <= 0.0:
        return 0.0
    mu = np.arcsin(1.0 / mach)
    widest = minimize_scalar(lambda b: -deflection(mach, b, g), bounds=(mu, 0.5 * np.pi), method="bounded",
                             options={"xatol": 1e-12}).x
    assert deflection(mach, widest, g) > theta, "detached shock"
    beta = brentq(lambda b: deflection(mach, b, g) - theta, mu, widest, xtol=1e-14)
    p21 = 1.0 + 2.0 * g / (g + 1.0) * (mach**2 * np.sin(beta) ** 2 - 1.0)
    return 2.0 / (g * mach**2) * (p21 - 1.0)


def prandtl_meyer_cp(mach, turn, g=GAMMA):
    """Cp after an isentropic expansion through ``turn`` radians from Mach ``mach``."""
    if turn <= 0.0:
        return 0.0
    k = np.sqrt((g + 1.0) / (g - 1.0))

    def nu(m):
        r = np.sqrt(m * m - 1.0)
        return k * np.arctan(r / k) - np.arctan(r)

    target = nu(mach) + turn
    m2 = brentq(lambda m: nu(m) - target, mach, 1e4, xtol=1e-14) if nu(1e4) > target else 1e4  # 1e4: vacuum
    ratio = ((1.0 + 0.5 * (g - 1.0) * mach**2) / (1.0 + 0.5 * (g - 1.0) * m2**2)) ** (g / (g - 1.0))
    return 2.0 / (g * mach**2) * (ratio - 1.0)


def plate_reference(path, weights, grid, planform, edge):
    """A reference table for the plate: CN = w_wedge (shock - expansion) + w_newtonian 2 sin^2(alpha) over the
    planform, CA = 2 cos^2(alpha) over the edge; columns M, alpha_rad, Axial, Normal."""
    with open(path, "w") as f:
        f.write("M,alpha_rad,Axial,Normal\n")
        for m in grid[0]:
            for deg in grid[1]:
                a = np.radians(deg)
                cn = (weights["Wedge"] * (oblique_shock_cp(m, a) - prandtl_meyer_cp(m, a))
                      + weights["Newtonian"] * 2.0 * np.sin(a) ** 2) * planform
                f.write(",".join(repr(float(v)) for v in (m, a, 2.0 * np.cos(a) ** 2 * edge, cn)) + "\n")
