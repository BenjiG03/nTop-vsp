"""Numba kernels of the on-mesh analyses: sums over the faces of a mesh for many flight conditions.

Face data: unit normals ``n`` (F, 3), centroids ``c`` (F, 3), moment arms ``arm`` (F, 3) about the moment point,
vector areas; ``G`` (F, 6) = [S_f, arm_f x S_f]. Directions ``V`` (D, 3) are unit freestreams in the mesh's axes;
u = -n.V is the sine of a face's impact angle. Each kernel returns raw sums; ``to_coefficients`` turns them into
coefficients."""
from __future__ import annotations

import numba as nb
import numpy as np

from . import local_methods as lm
from .geometry import wind_axes

TABLE_POINTS = 2048  # intervals per table segment
SEPARATION = lm.SEPARATION
GAS_CONSTANT, PRANDTL = 287.05, 0.72
SUTHERLAND_C, SUTHERLAND_S = 1.458e-6, 110.4


def directions(conds, R):
    """(unique unit freestreams in the mesh's axes (D, 3), each condition's index into them). ``R`` = [x y z] axes
    as columns."""
    keys = np.round(np.column_stack([conds["AoA"], conds["Beta"]]), 9)
    unique, index = np.unique(keys, axis=0, return_inverse=True)
    return np.array([R @ wind_axes(a, b)[0] for a, b in unique]), index.ravel()


def to_coefficients(raw, R, ref):
    """Raw sums (k, 6) of p/q_inf [S, arm x S] -> [CA, CY, CN, Cl, Cm, Cn] (force on the body: minus the sums)."""
    sref, _, cref, _ = ref
    return np.hstack([-raw[:, :3] @ R / sref, -raw[:, 3:] @ R / (sref * cref)])


# --- Modified Newtonian: Cp = Cp_max max(u, 0)^2, so one sum per direction serves every Mach number

@nb.njit(parallel=True, cache=True)
def newtonian_sums(n, G, V, cpm):
    """sum_f cpm_f max(u_f, 0)^2 G_f per direction (D, 6); ``cpm`` (F,) the per-face Cp_max factor (ones for a
    Cp_max common to the faces, scaled afterwards)."""
    out = np.zeros((V.shape[0], 6))
    for d in nb.prange(V.shape[0]):
        acc = np.zeros(6)
        for f in range(n.shape[0]):
            u = -(n[f, 0] * V[d, 0] + n[f, 1] * V[d, 1] + n[f, 2] * V[d, 2])
            if u > 0.0:
                w = cpm[f] * u * u
                for c in range(6):
                    acc[c] += w * G[f, c]
        out[d] = acc
    return out


# --- Tangent wedge / cone: Cp tabulated against u per Mach number, the bridge above detachment exact

def law_table(mach, gamma, impact, expansion, separated, points=TABLE_POINTS):
    """(u at detachment, Cp at it, table (2 points + 2,)): u in [-1, 0] uniform, then [0, u_lim] uniform in
    sqrt(u_lim - u) (Cp has an infinite slope at detachment)."""
    limit = float(lm.cone_table(mach, gamma)[0][-1]) if impact == "cone" else lm.max_deflection(mach, gamma)
    ul = np.sin(limit * (1.0 - 1e-9))
    s = np.linspace(0.0, np.sqrt(ul), points + 1)
    u = np.concatenate([np.linspace(-1.0, 0.0, points + 1), ul - s * s])
    cp = lm.tangent_wedge_cp(np.arcsin(u), mach, 0.0, gamma, expansion, separated, impact=impact)
    return ul, cp[-points - 1], cp


@nb.njit(cache=True)
def _law_cp(u, tab, ul, cpl, cpm, m):
    if u <= 0.0:
        p = (u + 1.0) * m
        base = 0
    elif u < ul:
        p = np.sqrt(ul - u) * (m / np.sqrt(ul))
        base = m + 1
    else:  # above detachment: sin^2 delta from Cp at detachment to Cp_max
        return cpl + (cpm - cpl) * min((u * u - ul * ul) / (1.0 - ul * ul), 1.0)
    i = min(int(p), m - 1)
    return tab[base + i] + (p - i) * (tab[base + i + 1] - tab[base + i])


@nb.njit(parallel=True, cache=True)
def law_sums(n, G, V, d_of, tabs, ul, cpl, cpm_cond, cpm_face, field, m_of, m):
    """sum_f Cp_f G_f per condition (k, 6): condition q at direction ``d_of[q]`` and Mach index ``m_of[q]``. Cp_max
    is ``cpm_face[f]`` with ``field``, else ``cpm_cond[q]``."""
    k = d_of.shape[0]
    out = np.zeros((k, 6))
    for q in nb.prange(k):
        d, j = d_of[q], m_of[q]
        tab = tabs[j]
        acc = np.zeros(6)
        for f in range(n.shape[0]):
            u = -(n[f, 0] * V[d, 0] + n[f, 1] * V[d, 1] + n[f, 2] * V[d, 2])
            u = min(max(u, -1.0), 1.0)
            cp = _law_cp(u, tab, ul[j], cpl[j], cpm_face[f] if field else cpm_cond[q], m)
            for c in range(6):
                acc[c] += cp * G[f, c]
        out[q] = acc
    return out


@nb.njit(parallel=True, cache=True)
def law_cp(n, v, tab, ul, cpl, cpm, m):
    """Cp of every face at one condition (``cpm`` (F,))."""
    out = np.empty(n.shape[0])
    for f in nb.prange(n.shape[0]):
        u = min(max(-(n[f, 0] * v[0] + n[f, 1] * v[1] + n[f, 2] * v[2]), -1.0), 1.0)
        out[f] = _law_cp(u, tab, ul, cpl, cpm[f], m)
    return out


# --- Viscous correction: the boundary-layer edge state is altitude-free; Reynolds numbers are not

@nb.njit(cache=True)
def _mu(t):
    return SUTHERLAND_C * t * np.sqrt(t) / (t + SUTHERLAND_S)


@nb.njit(cache=True)
def _stretch(m, ratio):
    """White's van Driest II factor: sqrt(m) / (asin((2 a^2 - b) / root) + asin(b / root))."""
    a2 = m / ratio
    b = (1.0 + m) / ratio - 1.0
    root = np.sqrt(b * b + 4.0 * a2)
    return np.sqrt(m) / (np.arcsin((2.0 * a2 - b) / root) + np.arcsin(b / root))


@nb.njit(parallel=True, cache=True)
def friction_sums(n, c, arm, area, V, d_of, front, mach, cpm_cond, cpm_face, field, inviscid, start, T, P,
                  transition, wall_t, gamma):
    """Skin-friction sums per flight condition (rows (R, 6)): sum_f cf_f A_f [t_f, arm_f x t_f], cf on q_inf, t_f the
    freestream projected on the face. Inviscid condition q (direction ``d_of[q]``, Mach ``mach[q]``) has the rows
    ``start[q]:start[q + 1]`` at freestream temperatures ``T`` and pressures ``P``. Edge Cp: Modified Newtonian
    (``inviscid``) or 0. ``wall_t`` <= 0: adiabatic wall."""
    hg = 0.5 * (gamma - 1.0)
    pr_l, pr_t = np.sqrt(PRANDTL), PRANDTL ** (1.0 / 3.0)
    sin0 = np.sin(SEPARATION[0])
    out = np.zeros((T.shape[0], 6))
    for q in nb.prange(d_of.shape[0]):
        d = d_of[q]
        v0, v1, v2 = V[d, 0], V[d, 1], V[d, 2]
        m2 = mach[q] * mach[q]
        r0, r1 = start[q], start[q + 1]
        if mach[q] > 1.0:  # behind a normal shock
            pitot = ((gamma + 1.0) ** 2 * m2 / (4.0 * gamma * m2 - 2.0 * (gamma - 1.0))) ** (gamma / (gamma - 1.0)) \
                * (1.0 - gamma + 2.0 * gamma * m2) / (gamma + 1.0)
        else:
            pitot = (1.0 + hg * m2) ** (gamma / (gamma - 1.0))
        acc = np.zeros((r1 - r0, 6))
        g = np.empty(6)
        for f in range(n.shape[0]):
            vn = n[f, 0] * v0 + n[f, 1] * v1 + n[f, 2] * v2
            u = min(max(-vn, -1.0), 1.0)
            attached = 1.0
            if u < -sin0:  # leeward beyond 30 degrees: fades out by 60 (separated)
                t = min((-np.arcsin(u) - SEPARATION[0]) / (SEPARATION[1] - SEPARATION[0]), 1.0)
                attached = 1.0 - t * t * (3.0 - 2.0 * t)
                if attached <= 0.0:
                    continue
            cp = (cpm_face[f] if field else cpm_cond[q]) * u * u if inviscid and u > 0.0 else 0.0
            p_ratio = 1.0 + 0.5 * gamma * m2 * cp
            edge_m2 = max(((min(max(p_ratio / pitot, 1e-12), 1.0)) ** (-(gamma - 1.0) / gamma) - 1.0) / hg, 0.0)
            if edge_m2 <= 0.0:
                continue
            energy = edge_m2 * hg
            tau_e = (1.0 + hg * m2) / (1.0 + energy)  # T_e / T_inf
            shear = p_ratio * edge_m2 / m2 * attached  # rho_e V_e^2 / (2 q_inf) times the fade
            # rho_e V_e L / mu_e = re_k P / sqrt(T) / mu(T_e)
            run = max(c[f, 0] * v0 + c[f, 1] * v1 + c[f, 2] * v2 - front[d], 0.0)                 / max(np.sqrt(max(1.0 - u * u, 0.0)), 0.05)
            re_k = p_ratio * np.sqrt(edge_m2 * gamma / (GAS_CONSTANT * tau_e)) * run
            dx, dy, dz = v0 - vn * n[f, 0], v1 - vn * n[f, 1], v2 - vn * n[f, 2]
            w = area[f] / max(np.sqrt(dx * dx + dy * dy + dz * dz), 1e-9)
            g[0], g[1], g[2] = dx * w, dy * w, dz * w
            g[3] = (arm[f, 1] * dz - arm[f, 2] * dy) * w
            g[4] = (arm[f, 2] * dx - arm[f, 0] * dz) * w
            g[5] = (arm[f, 0] * dy - arm[f, 1] * dx) * w
            m_t = max(energy * pr_t, 1e-6)
            tau_awl, tau_awt = tau_e * (1.0 + energy * pr_l), tau_e * (1.0 + energy * pr_t)
            if wall_t <= 0.0:
                # adiabatic: every temperature ratio is altitude-free, and mu(tau T) = C tau^1.5 T^1.5 / (tau T + S)
                # folds each Reynolds number into k P / T^2 (tau T + S)
                tau_s = tau_e + 0.72 * (tau_awl - tau_e)  # Eckert: 0.5 (T_w - T_e) + 0.22 (T_aw - T_e)
                dr = tau_e / tau_s
                stretch = _stretch(m_t, tau_awt / tau_e)
                k_e = re_k / (SUTHERLAND_C * tau_e ** 1.5)
                k_l = k_e * dr * (tau_e / tau_s) ** 1.5
                k_t = k_e * (tau_e / tau_awt) ** 2 / stretch
                c_l, c_t = 0.664 * dr * shear, 0.455 / (stretch * stretch) * shear
                for r in range(r1 - r0):
                    ti, pt2 = T[r0 + r], P[r0 + r] / (T[r0 + r] * T[r0 + r])
                    re = k_e * pt2 * (tau_e * ti + SUTHERLAND_S)
                    cf_l = c_l / np.sqrt(max(k_l * pt2 * (tau_s * ti + SUTHERLAND_S), 1.0))
                    lt = np.log(max(k_t * pt2 * (tau_awt * ti + SUTHERLAND_S), 1000.0) * 0.06)
                    turb = min(max(re - transition + 0.5, 0.0), 1.0)
                    cf = cf_l + turb * (c_t / (lt * lt) - cf_l)
                    for k in range(6):
                        acc[r, k] += cf * g[k]
                continue
            for r in range(r1 - r0):
                ti = T[r0 + r]
                t_e = tau_e * ti
                mu_e = _mu(t_e)
                re = re_k * P[r0 + r] / (np.sqrt(ti) * mu_e)
                stretch = _stretch(m_t, wall_t / t_e)
                # laminar: Blasius at Eckert's reference temperature
                t_s = t_e + 0.5 * (wall_t - t_e) + 0.22 * (tau_awl * ti - t_e)
                dr = t_e / t_s
                cf_l = dr * 0.664 / np.sqrt(max(re * dr * mu_e / _mu(t_s), 1.0))
                # turbulent: van Driest II
                lt = np.log(max(re * (mu_e / _mu(wall_t)) * np.sqrt(t_e / wall_t) / stretch, 1000.0) * 0.06)
                cf_t = 0.455 / (lt * lt * stretch * stretch)
                turb = min(max(re - transition + 0.5, 0.0), 1.0)
                cf = (cf_l + turb * (cf_t - cf_l)) * shear
                for k in range(6):
                    acc[r, k] += cf * g[k]
        out[r0:r1] = acc
    return out
