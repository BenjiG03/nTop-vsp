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


# --- meshes and the nTop graph's skin friction, for the driver tests that need no nTop

def box(lengths, n):
    """A closed box centred at the origin, each face cut into n x n squares of two triangles: (triangles (t, 3, 3),
    centroids, outward vector areas)."""
    tris = []
    u = np.linspace(-0.5, 0.5, n + 1)
    for axis in range(3):
        for side in (-1.0, 1.0):
            i, j = [k for k in range(3) if k != axis]
            for a in range(n):
                for b in range(n):
                    q = np.zeros((4, 3))
                    q[:, axis] = side * 0.5
                    q[:, i] = u[[a, a + 1, a + 1, a]]
                    q[:, j] = u[[b, b, b + 1, b + 1]]
                    q *= lengths
                    for t in (q[[0, 1, 2]], q[[0, 2, 3]]):
                        s = 0.5 * np.cross(t[1] - t[0], t[2] - t[0])
                        tris.append(t if s[axis] * side > 0 else t[::-1])
    tri = np.array(tris)
    return tri, tri.mean(axis=1), 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])


def sphere(radius, levels):
    """An icosphere: (triangles, centroids, outward vector areas)."""
    p = (1 + 5 ** 0.5) / 2
    v = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1),
         (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7),
         (9, 8, 1)]
    tri = np.array(v, float)[np.array(f)]
    tri /= np.linalg.norm(tri, axis=2, keepdims=True)
    for _ in range(levels):
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, bc, ca = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in (a + b, b + c, c + a)]
        tri = np.concatenate([np.stack(t, axis=1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    tri *= radius
    return tri, tri.mean(axis=1), 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])


R_GAS, PRANDTL = 287.05, 0.72


def sutherland(t):
    return 1.458e-6 * t ** 1.5 / (t + 110.4)


def skin_friction(cp, normals, centroids, areas, v, front, mach, p_inf, t_inf, arm, transition, wall_t=None, g=GAMMA):
    """The Viscous Correction's nTop graph (removed) face by face: friction sums [sum cf A t, sum cf A arm x t]."""
    hg = 0.5 * (g - 1.0)
    sine = -(normals @ v)
    p_ratio = 1.0 + cp * g * mach ** 2 * 0.5
    pitot = 1.0 + 0.5 * g * mach ** 2 * (cp_max_rayleigh(mach, g) if mach > 1 else
                                          2.0 / (g * mach ** 2) * ((1 + hg * mach ** 2) ** (g / (g - 1)) - 1))
    edge_m2 = np.maximum((np.clip(p_ratio / pitot, 1e-12, 1.0) ** (-(g - 1.0) / g) - 1.0) / hg, 0.0)
    energy = edge_m2 * hg
    t_e = t_inf * (1.0 + hg * mach ** 2) / (1.0 + energy)
    rho, speed2, mu_e = p_ratio * p_inf / (t_e * R_GAS), edge_m2 * t_e * g * R_GAS, sutherland(t_e)
    running = np.maximum(centroids @ v - front, 0.0) / np.maximum(np.sqrt(np.maximum(1.0 - sine ** 2, 0.0)), 0.05)
    re = rho * np.sqrt(speed2) * running / mu_e

    def wall(recovery):
        adiabatic = t_e * (1.0 + energy * recovery)
        return adiabatic, (adiabatic if wall_t is None else np.full_like(adiabatic, wall_t))
    t_aw, t_w = wall(PRANDTL ** 0.5)
    t_star = t_e + (t_w - t_e) * 0.5 + (t_aw - t_e) * 0.22
    dr = t_e / t_star
    cf_lam = dr * 0.664 / np.sqrt(np.maximum(re * dr * mu_e / sutherland(t_star), 1.0))
    _, t_wt = wall(PRANDTL ** (1.0 / 3.0))
    m = np.maximum(energy * PRANDTL ** (1.0 / 3.0), 1e-6)
    ratio = t_wt / t_e
    a2, b = m / ratio, (1.0 + m) / ratio - 1.0
    root = np.sqrt(b * b + 4.0 * a2)
    stretch = np.sqrt(m) / (np.arcsin((2.0 * a2 - b) / root) + np.arcsin(b / root))
    reduced = re * (mu_e / sutherland(t_wt)) * np.sqrt(t_e / t_wt) / stretch
    cf_turb = 0.455 / np.log(np.maximum(reduced, 1000.0) * 0.06) ** 2 / stretch ** 2
    turbulent = np.clip(re - transition + 0.5, 0.0, 1.0)
    s = np.clip((-np.arcsin(np.clip(sine, -1, 1)) - np.radians(30.0)) / np.radians(30.0), 0.0, 1.0)
    attached = 1.0 - s * s * (3.0 - 2.0 * s)
    cf = np.nan_to_num((turbulent * cf_turb + (1.0 - turbulent) * cf_lam) * rho * speed2 * attached
                       / (g * p_inf * mach ** 2))
    tang = v[None, :] - (normals @ v)[:, None] * normals
    w = (cf * areas)[:, None] * tang / np.maximum(np.linalg.norm(tang, axis=1), 1e-9)[:, None]
    return np.concatenate([w.sum(0), np.cross(arm, w).sum(0)])
