"""Shock-expansion on OpenVSP's structured surface grids (after hypanel's ``marching.py``).

Each cell's surface streamline (the freestream projected on the surface) is traced upstream in the grid's (u, w)
index space, where the flow direction is constant per cell, so the path crosses cells exactly. A trace stops at a
pole (tip: tangent cone, or the cone at incidence), a ridge where the upstream directions of two cells meet (leading edge: tangent wedge), a
stagnation point, or an open grid boundary. On a smooth line of convergence (an attachment line) it slides along the
grid edge instead. The march carries J = nu + delta and ln(p0 / p_inf) from the start state: isentropic turns keep
both, compression runs above ``threshold`` take one shock: oblique, or (``corner_shock="conical"``) the cone's of half
angle the turn, at the local Mach. A ridge too steep for an attached start is sonic
at the corner (behind a normal shock) up to the Newtonian sonic inclination, and blunt (modified Newtonian) above. Tracing depends only on the flow direction and is
reduced to each cell's start and compression corners, so each Mach number costs one pass over those.
"""
from __future__ import annotations

from typing import NamedTuple

import numba as nb
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from . import local_methods as lm
from . import mesh_kernels as mk
from .geometry import triangle_distance
from .local_methods import normal_shock_total

RIDGE_MIN = np.radians(3.0)  # smallest dihedral that can be a ridge
RIDGE_RATIO = 2.5  # a ridge's dihedral exceeds its parallel neighbours' by this factor
STAGNATION = np.sin(np.radians(2.0))  # surface speed (freestream = 1) below which a trace stops
BLUNT_BLEND = np.radians(25.0)
MAX_CORNERS = 8
TABLE = 2049  # start-state table points over delta in [-pi/2, pi/2]
TIP, RIDGE, BOUNDARY, SMOOTH, UNFINISHED = 0, 1, 2, 3, 4
LEADING = ("auto", "wedge", "cone")
TIP_STARTS = ("tangent_cone", "cone_at_incidence")
CORNER_SHOCKS = ("oblique", "conical")
CONE_LX = np.linspace(np.log(0.005), np.log(60.0), 161)  # ln(M - 1) of a conical corner's upstream Mach
CONE_S = 257  # conical corner states per Mach, evenly over 0..detachment


class Grid(NamedTuple):
    """Cells of one or more structured surfaces, periodic in w. Per surface: shape (nu, nw) of nodes, first cell."""
    shape: np.ndarray  # (S, 2)
    cell0: np.ndarray  # (S,)
    nodes: np.ndarray  # (M, 3) every surface's nodes, row by row
    node0: np.ndarray  # (S,) first node of each surface
    surf: np.ndarray  # (N,) surface, row i, column j of each cell
    i: np.ndarray
    j: np.ndarray
    centroid: np.ndarray  # (N, 3)
    area: np.ndarray  # (N, 3) outward vector area
    normal: np.ndarray  # (N, 3)
    tu: np.ndarray  # (N, 3) d x / d i
    tw: np.ndarray  # (N, 3) d x / d j
    edge_s: np.ndarray  # (N,) length of the face to cell (i + 1, j)
    edge_t: np.ndarray  # (N,) length of the face to cell (i, j + 1)
    ridge_s: np.ndarray  # (N,) that face is a ridge
    ridge_t: np.ndarray
    pole_lo: np.ndarray  # (N,) the cell's i = 0 edge (pole_hi: i = nu - 1 edge) is degenerate (a tip)
    pole_hi: np.ndarray
    tip_delta: np.ndarray  # (N,) a tip-row cell's inclination to its tip's axis (flow along the axis); NaN elsewhere
    size: float  # median edge length


def _dihedral(n0, n1):
    return np.arccos(np.clip(np.sum(n0 * n1, axis=-1), -1.0, 1.0))


def _ridges(dih, axis):
    """Ridge faces: dihedral above RIDGE_MIN and RIDGE_RATIO x both parallel neighbours (axis 0 not periodic)."""
    if axis == 0:
        pad = np.pad(dih, ((1, 1), (0, 0)))
        lo, hi = pad[:-2], pad[2:]
    else:
        lo, hi = np.roll(dih, 1, axis=1), np.roll(dih, -1, axis=1)
    return (dih > RIDGE_MIN) & (dih > RIDGE_RATIO * np.maximum(lo, hi))


def grid(surfaces):
    """Grid from structured surfaces (each (nu, nw, 3) nodes, u rows, w columns around the surface). A last column
    repeating the first is dropped; w closes on itself. Each surface is oriented outward by its signed volume."""
    parts, shape, cell0, nodes, node0, n, m = [], [], [], [], [], 0, 0
    for P in surfaces:
        P = np.asarray(P, float)
        scale = np.ptp(P.reshape(-1, 3), axis=0).max()
        if np.abs(P[:, -1] - P[:, 0]).max() <= 1e-9 * scale:
            P = P[:, :-1]
        nu, nw = P.shape[:2]
        A, B = P[:-1], P[1:]
        C, D = np.roll(B, -1, axis=1), np.roll(A, -1, axis=1)
        area = 0.5 * np.cross(C - A, D - B)
        centroid = 0.25 * (A + B + C + D)
        if np.sum(centroid * area) < 0.0:
            area = -area
        mag = np.linalg.norm(area, axis=-1)
        normal = area / np.where(mag > 0.0, mag, 1.0)[..., None]
        tu, tw = 0.5 * (B - A + C - D), 0.5 * (D - A + C - B)
        edge_s = np.linalg.norm(C - B, axis=-1)
        edge_t = np.linalg.norm(C - D, axis=-1)
        dih_s = np.zeros((nu - 1, nw))
        dih_s[:-1] = _dihedral(normal[:-1], normal[1:])
        dih_t = _dihedral(normal, np.roll(normal, -1, axis=1))
        tol = 1e-9 * scale
        pole_lo = np.zeros((nu - 1, nw), bool)
        pole_hi = np.zeros((nu - 1, nw), bool)
        pole_lo[0] = np.linalg.norm(D[0] - A[0], axis=-1) <= tol
        pole_hi[-1] = np.linalg.norm(C[-1] - B[-1], axis=-1) <= tol
        tip = np.full((nu - 1, nw), np.nan)
        for row, pole in ((0, pole_lo[0]), (-1, pole_hi[-1])):
            axis = -area[row].sum(0)  # from the tip into the body
            if pole.all() and np.linalg.norm(axis) > 0.0:
                tip[row] = np.arcsin(np.clip(-(normal[row] @ (axis / np.linalg.norm(axis))), -1.0, 1.0))
        ii, jj = np.meshgrid(np.arange(nu - 1), np.arange(nw), indexing="ij")
        parts.append((np.full(ii.size, len(shape)), ii.ravel(), jj.ravel(), centroid.reshape(-1, 3), area.reshape(-1, 3),
                      normal.reshape(-1, 3), tu.reshape(-1, 3), tw.reshape(-1, 3), edge_s.ravel(), edge_t.ravel(),
                      _ridges(dih_s, 0).ravel(), _ridges(dih_t, 1).ravel(), pole_lo.ravel(), pole_hi.ravel(), tip.ravel(),
                      np.concatenate([edge_s.ravel(), edge_t.ravel()])))
        shape.append((nu, nw))
        cell0.append(n)
        node0.append(m)
        nodes.append(P.reshape(-1, 3))
        n += (nu - 1) * nw
        m += nu * nw
    cols = [np.concatenate(c) for c in zip(*parts)]
    edges = cols.pop()
    return Grid(np.array(shape, np.int64), np.array(cell0, np.int64), np.vstack(nodes), np.array(node0, np.int64), *cols, float(np.median(edges[edges > 0.0])))


def locate(g: Grid, points, surface, candidates=16):
    """The cell holding each of ``points`` on its ``surface``: the nearest cell (as two triangles, either
    diagonal) among the ``candidates`` with the nearest centroids."""
    points = np.asarray(points, float)
    nw = g.shape[g.surf, 1]
    base = g.node0[g.surf] + g.i * nw
    j1 = (g.j + 1) % nw
    A, B, C, D = (g.nodes[k] for k in (base + g.j, base + nw + g.j, base + nw + j1, base + j1))
    out = np.empty(len(points), np.int64)
    for s in np.unique(surface):
        at = np.nonzero(surface == s)[0]
        lo, n = g.cell0[s], (g.shape[s, 0] - 1) * g.shape[s, 1]
        _, near = cKDTree(g.centroid[lo:lo + n]).query(points[at], k=min(candidates, n))
        near = near.reshape(len(at), -1) + lo
        p = points[at, None]
        a, b, c, d = A[near], B[near], C[near], D[near]
        dist = np.minimum(np.minimum(triangle_distance(p, a, b, c), triangle_distance(p, a, c, d)),
                          np.minimum(triangle_distance(p, a, b, d), triangle_distance(p, b, c, d)))
        out[at] = near[np.arange(len(at)), np.argmin(dist, axis=1)]
    return out


# --- gas dynamics (scalar, numba)

@nb.njit(cache=True)
def _p0(m, g):
    """p0 / p."""
    return (1.0 + 0.5 * (g - 1.0) * m * m) ** (g / (g - 1.0))


@nb.njit(cache=True)
def _mach_from_q(q, g):
    """Mach number at p / p0 = q (scalar or array)."""
    return np.sqrt(np.maximum(2.0 / (g - 1.0) * (q ** (-(g - 1.0) / g) - 1.0), 0.0))


@nb.njit(cache=True)
def _pm(m, g):
    k = np.sqrt((g + 1.0) / (g - 1.0))
    b = np.sqrt(np.maximum(m * m - 1.0, 0.0))
    return k * np.arctan(b / k) - np.arctan(b)


@nb.njit(cache=True)
def _inv_pm(nu, g):
    """Mach number at Prandtl-Meyer angle ``nu`` > 0: Newton on nu^(1/3) in u = arctan(sqrt(M^2 - 1))."""
    k = np.sqrt((g + 1.0) / (g - 1.0))
    limit = 0.5 * np.pi * (k - 1.0)
    nu = min(max(nu, 1e-12), limit * (1.0 - 1e-12))
    target = nu ** (1.0 / 3.0)
    u = (nu / limit) ** (1.0 / 3.0) * 0.5 * np.pi
    for _ in range(8):
        t = np.tan(u)
        value = max(k * np.arctan(t / k) - u, 1e-300)
        slope = (k * k - 1.0) * t * t / (k * k + t * t)
        root = value ** (1.0 / 3.0)
        u = min(max(u - (root - target) * 3.0 * root * root / max(slope, 1e-300), 1e-9), 0.5 * np.pi - 1e-12)
    return 1.0 / np.cos(u)


@nb.njit(cache=True)
def _sonic_q(g):
    return (2.0 / (g + 1.0)) ** (g / (g - 1.0))


@nb.njit(cache=True)
def _ext_nu(m, g):
    """Prandtl-Meyer angle, continued below Mach 1 as -psi with p / p0 = p* + (1 - p*) sin^2 psi."""
    if m >= 1.0:
        return _pm(m, g)
    sonic = _sonic_q(g)
    q = 1.0 / _p0(m, g)
    return -np.arcsin(np.sqrt(min(max((q - sonic) / (1.0 - sonic), 0.0), 1.0)))


@nb.njit(cache=True)
def _state(nu, g):
    """(Mach, p / p0) at extended turning angle ``nu``; past the Prandtl-Meyer limit, vacuum."""
    if nu >= 0.0:
        k = np.sqrt((g + 1.0) / (g - 1.0))
        if nu >= 0.5 * np.pi * (k - 1.0):
            return 1e6, 0.0
        m = _inv_pm(nu, g)
        return m, 1.0 / _p0(m, g)
    sonic = _sonic_q(g)
    q = sonic + (1.0 - sonic) * np.sin(min(-nu, 0.5 * np.pi)) ** 2
    return _mach_from_q(q, g), q


@nb.njit(cache=True)
def _pitot(m, g):
    """p02 / p1 (Rayleigh pitot)."""
    m2 = m * m
    return ((g + 1.0) ** 2 * m2 / (4.0 * g * m2 - 2.0 * (g - 1.0))) ** (g / (g - 1.0)) * (1.0 - g + 2.0 * g * m2) / (g + 1.0)


@nb.njit(cache=True)
def _x_max(m, g):
    """x = M^2 sin^2(beta) - 1 at detachment."""
    m2 = m * m
    s2 = ((g + 1.0) * m2 - 4.0 + np.sqrt((g + 1.0) * ((g + 1.0) * m2 * m2 + 8.0 * (g - 1.0) * m2 + 16.0))) / (4.0 * g * m2)
    return m2 * s2 - 1.0


@nb.njit(cache=True)
def _tan_theta(x, m, g):
    m2 = m * m
    return 2.0 * x * np.sqrt(max(m2 - 1.0 - x, 0.0) / (1.0 + x)) / (m2 * (g + 1.0) - 2.0 * x)


@nb.njit(cache=True)
def _limit(m, g):
    """Detachment deflection (radians)."""
    return np.arctan(_tan_theta(_x_max(m, g), m, g))


@nb.njit(cache=True)
def _oblique(theta, m, g):
    """Weak oblique shock of deflection 0 <= theta <= detachment: (M2, p2 / p1, p02 / p01)."""
    xm = _x_max(m, g)
    target = np.tan(max(theta, 0.0))
    lo, hi = 0.0, xm
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _tan_theta(mid, m, g) < target:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    mn1 = np.sqrt(1.0 + x)
    beta = np.arcsin(min(mn1 / m, 1.0))
    mn2 = np.sqrt((1.0 + 0.5 * (g - 1.0) * mn1 * mn1) / (g * mn1 * mn1 - 0.5 * (g - 1.0)))
    return mn2 / max(np.sin(beta - theta), 1e-12), 1.0 + 2.0 * g / (g + 1.0) * x, normal_shock_total(mn1, g)


@nb.njit(cache=True)
def _corner(nu_up, lp0_up, turn, g, conical, cone):
    """(nu, ln p0) after a compression corner of ``turn``: oblique shock, or (``conical``) the surface state of the
    cone of half angle ``turn`` at the upstream Mach (``cone``: corner_cones' table); past detachment the normal-shock
    total pressure loss with modified Newtonian on the state before the corner."""
    m_up, q_up = _state(nu_up, g)
    if conical:
        x = (np.log(max(m_up - 1.0, 1e-12)) - cone[0, 0]) / cone[0, 1]
        i = min(max(int(x), 0), cone.shape[0] - 3)
        f = min(max(x - i, 0.0), 1.0)
        a, b = cone[1 + i], cone[2 + i]
        limit = a[2] + f * (b[2] - a[2])
        if turn <= limit:
            ns = (cone.shape[1] - 3) // 2
            u = turn / limit * (ns - 1)
            j = min(int(u), ns - 2)
            h = u - j
            m2 = (1 - f) * ((1 - h) * a[3 + j] + h * a[4 + j]) + f * ((1 - h) * b[3 + j] + h * b[4 + j])
            k = 3 + ns + j
            tr = (1 - f) * ((1 - h) * a[k] + h * a[k + 1]) + f * ((1 - h) * b[k] + h * b[k + 1])
            return _ext_nu(m2, g), lp0_up + np.log(tr)
    elif turn <= _limit(m_up, g):
        m2, _, tr = _oblique(turn, m_up, g)
        return _ext_nu(m2, g), lp0_up + np.log(tr)
    lp0 = lp0_up + np.log(normal_shock_total(m_up, g))
    p_up = np.exp(lp0_up) * q_up
    cp = 2.0 / (g * m_up * m_up) * (_pitot(m_up, g) - 1.0) * np.sin(min(turn, 0.5 * np.pi)) ** 2
    p = p_up * (1.0 + 0.5 * g * m_up * m_up * cp)
    return _ext_nu(_mach_from_q(min(p / np.exp(lp0), 1.0), g), g), lp0


# --- start states per Mach number

class Law(NamedTuple):
    """Start states and constants at one Mach number. ``J``, ``P`` (2, TABLE): J = nu + delta and ln(p0 / p_inf) of
    a start against its inclination (row 0 tangent wedge, row 1 tangent cone); ``blunt_at`` (2,) the inclination
    from which a start is blunt."""
    J: np.ndarray
    P: np.ndarray
    blunt_at: np.ndarray
    yaw: np.ndarray  # (TABLE,) exact yawed-cone over tangent-cone dCN/dalpha against the tip's own inclination
    consts: np.ndarray  # mach, gamma, nu_inf, P_inf, J_blunt, P_blunt, match_delta, eps, sonic, cp_floor


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@nb.njit(cache=True)
def _wedge_states(delta, m, g):
    out = np.empty((3, delta.size))
    for k in range(delta.size):
        out[0, k], out[1, k], out[2, k] = _oblique(delta[k], m, g)
    return out


def _cone_states(delta, m, g):
    """Exact cone at half angle ``delta`` (<= detachment): (M_c, p_c / p_inf, p02 / p01) and the detachment angle."""
    mu = np.arcsin(1.0 / m)
    span = 0.5 * np.pi - 1e-3 - mu
    beta = mu + np.concatenate([np.exp(np.linspace(np.log(1e-8), np.log(span / 320**2), 64, endpoint=False)),
                                span * np.linspace(0.0, 1.0, 321)[1:] ** 2])
    theta, cp = lm._cones_from_shocks(beta, m, g)
    last = int(np.argmax(theta))
    theta, cp, tr = theta[:last + 1], cp[:last + 1], np.array([normal_shock_total(m * np.sin(b), g) for b in beta[:last + 1]])
    d = np.clip(delta, theta[0], theta[-1])
    p = 1.0 + 0.5 * g * m * m * np.interp(d, theta, cp)
    total = np.interp(d, theta, tr)
    mach = _mach_from_q(np.minimum(p / (_p0(m, g) * total), 1.0), g)
    return np.vstack([mach, p, total]), float(theta[-1])


_CONES = {}


def corner_cones(gamma=1.4):
    """Conical corner table (cached): row 0 (ln(M - 1) start, step); then per upstream Mach (CONE_LX) its detachment
    half angle at column 2, and on CONE_S half angles evenly over 0..detachment the cone's surface Mach, then the shock's
    total-pressure ratio."""
    g = float(gamma)
    if g not in _CONES:
        tab = np.zeros((1 + CONE_LX.size, 3 + 2 * CONE_S))
        tab[0, :2] = CONE_LX[0], CONE_LX[1] - CONE_LX[0]
        frac = np.linspace(0.0, 1.0, CONE_S)
        for i, lx in enumerate(CONE_LX):
            m = 1.0 + np.exp(lx)
            limit = _cone_states(np.zeros(1), m, g)[1]
            (mach, _, total), _ = _cone_states(frac * limit * (1.0 - 1e-9), m, g)
            tab[1 + i, 2], tab[1 + i, 3:3 + CONE_S], tab[1 + i, 3 + CONE_S:] = limit, mach, total
        _CONES[g] = tab
    return _CONES[g]


_NO_CONES = np.zeros((3, 5))


def blunt_match(m, g):
    """Kaufman's match point of modified Newtonian and Prandtl-Meyer: (delta, J); the sonic point where none."""
    eps = 1.0 / _pitot(m, g)

    def residual(mq):
        q = 1.0 / _p0(mq, g)
        return 4.0 * (q - eps) * (1.0 - q) * (mq * mq - 1.0) - (g * mq * mq * q) ** 2

    grid_m = np.linspace(1.0 + 1e-4, 4.0, 2048)
    r = residual(grid_m)
    above = np.nonzero(r > 0.0)[0]
    mq = brentq(residual, grid_m[max(above[0] - 1, 0)], grid_m[above[0]]) if above.size and above[0] > 0 else 1.0
    q = 1.0 / _p0(mq, g)
    dq = np.arcsin(np.sqrt(np.clip((q - eps) / (1.0 - eps), 0.0, 1.0)))
    return dq, _pm(mq, g) + dq


_LAWS = {}


def law(mach, gamma=1.4, separated="freestream"):
    """Start-state tables at ``mach`` (cached): hypanel's ``source_state``. Attached tangent wedge or cone, blended
    to modified Newtonian over BLUNT_BLEND below the inclination where Newtonian pressure is sonic; blunt above it
    (or where the blended state is subsonic); leeward starts expand from the freestream."""
    key = (round(float(mach), 9), float(gamma), separated)
    if key in _LAWS:
        return _LAWS[key]
    m, g = float(mach), float(gamma)
    if m <= 1.0:
        raise ValueError("shock-expansion needs a supersonic freestream (Mach > 1)")
    pitot, eps = _pitot(m, g), 1.0 / _pitot(m, g)
    cp_max = 2.0 / (g * m * m) * (pitot - 1.0)
    sonic = np.arcsin(np.sqrt(np.clip((_sonic_q(g) - eps) / (1.0 - eps), 0.0, 1.0)))
    match_delta, j_blunt = blunt_match(m, g)
    delta = np.linspace(-0.5 * np.pi, 0.5 * np.pi, TABLE)
    wind = delta > 0.0
    d = np.maximum(delta, 1e-9)
    J, P, blunt_at = np.empty((2, TABLE)), np.empty((2, TABLE)), np.empty(2)
    for row in range(2):
        if row == 0:
            limit = _limit(m, g)
            att = _wedge_states(np.minimum(d, limit * (1.0 - 1e-9)), m, g)
        else:
            att, limit = _cone_states(d, m, g)
        mach_a, p_a, tr_a = att
        cp_a = (p_a - 1.0) / (0.5 * g * m * m)
        # detached: sin^2 bridge from the attached value at detachment to Cp_max, total pressure likewise
        s2, s2l = np.sin(d) ** 2, np.sin(limit) ** 2
        w_b = np.clip((s2 - s2l) / max(1.0 - s2l, 1e-12), 0.0, 1.0)
        at_lim = d >= limit * (1.0 - 1e-9)
        cp_t = np.where(at_lim, cp_a + (cp_max - cp_a) * w_b, cp_a)
        tr_t = np.where(at_lim, tr_a + (normal_shock_total(m, g) - tr_a) * w_b, tr_a)
        p_t = 1.0 + 0.5 * g * m * m * cp_t
        p0_t = _p0(m, g) * tr_t  # p0 / p_inf
        # blend to modified Newtonian below the sonic inclination
        w = _smoothstep((d - (sonic - BLUNT_BLEND)) / BLUNT_BLEND)
        cp_b = (1.0 - w) * cp_t + w * cp_max * np.sin(d) ** 2
        p0_b = np.exp((1.0 - w) * np.log(p0_t) + w * np.log(pitot))
        p_b = 1.0 + 0.5 * g * m * m * cp_b
        mach_b = _mach_from_q(np.minimum(p_b / p0_b, 1.0), g)
        blunt = wind & ((delta >= sonic) | (mach_b <= 1.0))
        J[row] = np.where(wind, _pm(mach_b, g) + delta, _pm(m, g))
        P[row] = np.where(wind, np.log(p0_b), np.log(_p0(m, g)))
        blunt_at[row] = delta[np.argmax(blunt)] if blunt.any() else 10.0
    floor = {"freestream": 0.0, "gabeaud": -1.0 / m**2}[separated]
    consts = np.array([m, g, _pm(m, g), np.log(_p0(m, g)), j_blunt, np.log(pitot), match_delta, eps, sonic, floor])
    theta, exact, tangent = lm.yawed_cone_table(m, g)
    yaw = np.where((delta > 0.0) & (delta <= theta[-1]), np.interp(delta, theta, exact / tangent), 1.0)
    _LAWS[key] = Law(J, P, blunt_at, yaw, consts)
    return _LAWS[key]


# --- trace (per flow direction)

class Trace(NamedTuple):
    kind: np.ndarray  # (N,) TIP, RIDGE, BOUNDARY, SMOOTH or UNFINISHED
    start_delta: np.ndarray  # (N,) inclination at the start
    side_delta: np.ndarray  # (N,) inclination across a ridge start (-pi/2 elsewhere)
    delta: np.ndarray  # (N,) the cell's own inclination
    length: np.ndarray  # (N,) running length from the start to the cell centre
    corners: np.ndarray  # (N, MAX_CORNERS, 2) compression corners, start first: (delta before, delta after)
    count: np.ndarray  # (N,) corners per cell
    start: np.ndarray  # (N, 3) where each trace stopped
    start_tip: np.ndarray  # (N,) at a tip start, the start cell's inclination to the tip's axis (NaN elsewhere)


@nb.njit(cache=True)
def _cell(cell0, nw, s, i, j):
    return cell0[s] + i * nw + (j % nw + nw) % nw


@nb.njit(cache=True)
def _point(nodes, node0, nw, s, i, j, ls, lt):
    """The point at local (ls, lt) of cell (i, j) of surface ``s`` (bilinear)."""
    a, b = node0[s] + i * nw + j % nw, node0[s] + (i + 1) * nw + j % nw
    c, d = node0[s] + (i + 1) * nw + (j + 1) % nw, node0[s] + i * nw + (j + 1) % nw
    return ((1.0 - ls) * (1.0 - lt) * nodes[a] + ls * (1.0 - lt) * nodes[b] + ls * lt * nodes[c]
            + (1.0 - ls) * lt * nodes[d])


@nb.njit(cache=True)
def _trace_one(c0, shape, cell0, nodes, node0, surf, ci, cj, U, speed, vlen, delta, edge_s, edge_t, ridge_s,
               ridge_t, pole_lo, pole_hi, corner_rate, threshold, max_steps, rec_d, rec_l, corners, keep, path):
    """One cell's trace upstream: (why it stopped, start delta, delta across a ridge, running length, corners, stop
    point); corners written into ``corners`` (MAX_CORNERS, 2), and with ``keep`` the path into ``path``."""
    s = surf[c0]
    nu, nw = shape[s, 0], shape[s, 1]
    i, j = ci[c0], cj[c0]
    cur = c0
    ls, lt = 0.5, 0.5
    k = 0
    sliding = False
    axis, fi, fj, pos = 0, 0, 0, 0.0  # sliding face: axis 0 between (fi, fj), (fi + 1, fj); axis 1 (fi, fj), (fi, fj + 1)
    why, own, side = UNFINISHED, delta[c0], -0.5 * np.pi
    first = c0  # the start cell, for tips
    while k < max_steps:
        if keep:
            path[k] = (_point(nodes, node0, nw, s, i, j, ls, lt) if not sliding else
                       _point(nodes, node0, nw, s, fi, fj, 1.0, pos) if axis == 0 else
                       _point(nodes, node0, nw, s, fi, fj, pos, 1.0))
        if not sliding:
            if speed[cur] < STAGNATION:
                why, own = SMOOTH, delta[cur]
                break
            ws, wt = U[cur, 0], U[cur, 1]
            ts = np.inf if ws == 0.0 else ((1.0 - ls) / ws if ws > 0.0 else -ls / ws)
            tt = np.inf if wt == 0.0 else ((1.0 - lt) / wt if wt > 0.0 else -lt / wt)
            tau = min(ts, tt)
            rec_d[k], rec_l[k] = delta[cur], tau * vlen[cur]
            k += 1
            if ts <= tt:
                lt = min(max(lt + tau * wt, 0.0), 1.0)
                up = ws > 0.0
                ni = i + 1 if up else i - 1
                if ni < 0 or ni > nu - 2:
                    why, own = (TIP if (pole_hi[cur] if up else pole_lo[cur]) else BOUNDARY), delta[cur]
                    first = cur
                    break
                nb_ = _cell(cell0, nw, s, ni, j)
                if (U[nb_, 0] < 0.0) if up else (U[nb_, 0] > 0.0):
                    fi = i if up else ni
                    if ridge_s[_cell(cell0, nw, s, fi, j)]:
                        why, own, side = RIDGE, delta[cur], delta[nb_]
                        break
                    sliding, axis, fj, pos = True, 0, j, lt
                    continue
                i, cur, ls = ni, nb_, 0.0 if up else 1.0
            else:
                ls = min(max(ls + tau * ws, 0.0), 1.0)
                up = wt > 0.0
                nj = (j + 1) % nw if up else (j - 1 + nw) % nw
                nb_ = _cell(cell0, nw, s, i, nj)
                if (U[nb_, 1] < 0.0) if up else (U[nb_, 1] > 0.0):
                    fj = j if up else nj
                    if ridge_t[_cell(cell0, nw, s, i, fj)]:
                        why, own, side = RIDGE, delta[cur], delta[nb_]
                        break
                    sliding, axis, fi, pos = True, 1, i, ls
                    continue
                j, cur, lt = nj, nb_, 0.0 if up else 1.0
        else:
            if axis == 0:
                a, b = _cell(cell0, nw, s, fi, fj), _cell(cell0, nw, s, fi + 1, fj)
                v = 0.5 * (U[a, 1] + U[b, 1])
                elen = edge_s[a]
            else:
                a, b = _cell(cell0, nw, s, fi, fj), _cell(cell0, nw, s, fi, fj + 1)
                v = 0.5 * (U[a, 0] + U[b, 0])
                elen = edge_t[a]
            if abs(v) * elen < STAGNATION:  # stagnation on the attachment line
                why, own = SMOOTH, 0.5 * (delta[a] + delta[b])
                break
            tau = (1.0 - pos) / v if v > 0.0 else pos / -v
            rec_d[k], rec_l[k] = 0.5 * (delta[a] + delta[b]), tau * abs(v) * elen
            k += 1
            step = 1 if v > 0.0 else -1
            pos = 0.0 if v > 0.0 else 1.0
            if axis == 0:
                fj = (fj + step + nw) % nw
                a2, b2 = _cell(cell0, nw, s, fi, fj), _cell(cell0, nw, s, fi + 1, fj)
                conv = U[a2, 0] > 0.0 and U[b2, 0] < 0.0
                v2 = 0.5 * (U[a2, 1] + U[b2, 1])
                if conv:
                    if ridge_s[a2]:
                        why, own = RIDGE, max(delta[a2], delta[b2])
                        side = own
                        break
                    if v2 * v <= 0.0:
                        why, own = SMOOTH, 0.5 * (delta[a2] + delta[b2])
                        break
                    continue
                sliding = False
                if U[a2, 0] <= 0.0 and (U[b2, 0] < 0.0 or -U[a2, 0] >= U[b2, 0]):
                    i, j, cur, ls, lt = fi, fj, a2, 1.0, pos
                else:
                    i, j, cur, ls, lt = fi + 1, fj, b2, 0.0, pos
            else:
                ni = fi + step
                if ni < 0 or ni > nu - 2:
                    why, own = BOUNDARY, 0.5 * (delta[a] + delta[b])
                    if (pole_hi[a] and pole_hi[b]) if step > 0 else (pole_lo[a] and pole_lo[b]):
                        why, first = TIP, a
                    break
                fi = ni
                a2, b2 = _cell(cell0, nw, s, fi, fj), _cell(cell0, nw, s, fi, fj + 1)
                conv = U[a2, 1] > 0.0 and U[b2, 1] < 0.0
                v2 = 0.5 * (U[a2, 0] + U[b2, 0])
                if conv:
                    if ridge_t[a2]:
                        why, own = RIDGE, max(delta[a2], delta[b2])
                        side = own
                        break
                    if v2 * v <= 0.0:
                        why, own = SMOOTH, 0.5 * (delta[a2] + delta[b2])
                        break
                    continue
                sliding = False
                if U[a2, 1] <= 0.0 and (U[b2, 1] < 0.0 or -U[a2, 1] >= U[b2, 1]):
                    i, j, cur, ls, lt = fi, fj, a2, pos, 1.0
                else:
                    i, j, cur, ls, lt = fi, (fj + 1) % nw, b2, pos, 0.0
    if k == 0:
        rec_d[0], rec_l[0] = delta[c0], 0.0
        k = 1
    # where the trace stopped, for checks: the last cell's point at (ls, lt), or along the sliding face
    stop = (_point(nodes, node0, nw, s, i, j, ls, lt) if not sliding else
            _point(nodes, node0, nw, s, fi, fj, 1.0, pos) if axis == 0 else _point(nodes, node0, nw, s, fi, fj, pos, 1.0))
    if keep:
        path[k] = stop
    total = 0.0
    for r in range(k):
        total += rec_l[r]
    # compression corners, from the start downstream: runs of turn > corner_rate per length
    inside = False
    before = 0.0
    nc = 0
    for r in range(k - 2, -1, -1):
        turn = rec_d[r] - rec_d[r + 1]
        dist = 0.5 * (rec_l[r] + rec_l[r + 1])
        now = turn > 0.0 and turn >= corner_rate * dist
        if now and not inside:
            before = rec_d[r + 1]
        elif inside and not now:
            if rec_d[r + 1] - before > threshold and nc < MAX_CORNERS:
                corners[nc, 0], corners[nc, 1] = before, rec_d[r + 1]
                nc += 1
        inside = now
    if inside and rec_d[0] - before > threshold and nc < MAX_CORNERS:
        corners[nc, 0], corners[nc, 1] = before, rec_d[0]
        nc += 1
    return why, own, side, total, nc, first, stop, k


@nb.njit(parallel=True, cache=True)
def _trace(shape, cell0, nodes, node0, surf, ci, cj, U, speed, vlen, delta, edge_s, edge_t, ridge_s, ridge_t,
           pole_lo, pole_hi, corner_rate, threshold, max_steps):
    n = surf.size
    kind = np.full(n, UNFINISHED, np.int8)
    start_delta, side_delta = np.empty(n), np.full(n, -0.5 * np.pi)
    length, count = np.zeros(n), np.zeros(n, np.int64)
    corners = np.zeros((n, MAX_CORNERS, 2))
    start = np.empty((n, 3))
    cell = np.empty(n, np.int64)
    path = np.empty((1, 3))
    for c0 in nb.prange(n):
        rec_d, rec_l = np.empty(max_steps + 1), np.empty(max_steps + 1)
        why, own, side, total, nc, cell[c0], stop, _ = _trace_one(
            np.int64(c0), shape, cell0, nodes, node0, surf, ci, cj, U, speed, vlen, delta, edge_s, edge_t, ridge_s,
            ridge_t, pole_lo, pole_hi, corner_rate, threshold, max_steps, rec_d, rec_l, corners[c0], False, path)
        kind[c0], start_delta[c0], side_delta[c0], length[c0], count[c0] = why, own, side, total, nc
        start[c0] = stop
    return kind, start_delta, side_delta, length, count, corners, start, cell


def _setup(g: Grid, direction, threshold_deg, corner_length, max_steps):
    """Kernel arguments for flow ``direction``: each cell's upstream velocity in index space (least squares of
    a tu + b tw = the surface velocity, negated), its surface speed and inclination."""
    V = np.asarray(direction, float)
    V = V / np.linalg.norm(V)
    dot = g.normal @ V
    delta = np.arcsin(np.clip(-dot, -1.0, 1.0))
    vt = V[None, :] - dot[:, None] * g.normal
    guu, guw, gww = np.sum(g.tu * g.tu, 1), np.sum(g.tu * g.tw, 1), np.sum(g.tw * g.tw, 1)
    ru, rw = np.sum(g.tu * vt, 1), np.sum(g.tw * vt, 1)
    det = guu * gww - guw * guw
    ok = det > 1e-24 * guu * gww
    a = np.where(ok, (gww * ru - guw * rw) / np.where(ok, det, 1.0), 0.0)
    b = np.where(ok, (guu * rw - guw * ru) / np.where(ok, det, 1.0), 0.0)
    U = -np.column_stack([a, b])
    vlen = np.linalg.norm(U[:, :1] * g.tu + U[:, 1:] * g.tw, axis=1)
    speed = np.where(ok, np.linalg.norm(vt, axis=1), 0.0)
    threshold = np.radians(threshold_deg)
    corner = 2.0 * g.size if corner_length is None else float(corner_length)
    if max_steps is None:
        max_steps = int(4 * (g.shape[:, 0].max() + g.shape[:, 1].max()) + 16)
    return (g.shape, g.cell0, g.nodes, g.node0, g.surf, g.i, g.j, U, speed, vlen, delta, g.edge_s, g.edge_t, g.ridge_s,
            g.ridge_t, g.pole_lo, g.pole_hi, threshold / corner, threshold, max_steps)


def trace(g: Grid, direction, threshold_deg=5.0, corner_length=None, max_steps=None):
    """Trace every cell's streamline upstream for unit freestream ``direction`` (grid axes). A compression run
    turning faster than ``threshold`` per ``corner_length`` (default 2 median edges) is a corner; it is a shock if it
    turns more than ``threshold`` in all."""
    args = _setup(g, direction, threshold_deg, corner_length, max_steps)
    kind, sd, side, length, count, corners, start, cell = _trace(*args)
    return Trace(kind, sd, side, args[10], length, corners, count, start,
                 np.where(kind == TIP, g.tip_delta[cell], np.nan))


def streamline(g: Grid, direction, cell, max_steps=None):
    """(points (k, 3) of ``cell``'s traced streamline from its centre upstream, why it stopped)."""
    args = _setup(g, direction, 5.0, None, max_steps)
    m = args[-1]
    path = np.empty((m + 1, 3))
    why, *_, k = _trace_one(np.int64(cell), *args, np.empty(m + 1), np.empty(m + 1), np.zeros((MAX_CORNERS, 2)), True,
                            path)
    return path[:k + 1].copy(), int(why)


# --- march (per Mach number)

@nb.njit(cache=True)
def _lookup(tab, row, d):
    x = (min(max(d, -0.5 * np.pi), 0.5 * np.pi) + 0.5 * np.pi) / np.pi * (TABLE - 1)
    k = min(int(x), TABLE - 2)
    return tab[row, k] + (x - k) * (tab[row, k + 1] - tab[row, k])


@nb.njit(parallel=True, cache=True)
def _march(kind, start_delta, side_delta, delta, count, corners, J, P, blunt_at, consts, leading, threshold, start_tip,
           yaw, incidence, conical_corners, cone):
    m, g, nu_inf, P_inf, j_blunt, p_blunt, match_delta, eps, sonic, floor = consts
    n = kind.size
    cp, mach = np.empty(n), np.empty(n)
    vac = -2.0 / (g * m * m)
    sep0, sep1 = np.radians(30.0), np.radians(60.0)
    for c in nb.prange(n):
        conical = kind[c] == TIP or kind[c] == SMOOTH or kind[c] == UNFINISHED
        row = 1 if (leading == 2 or (leading == 0 and conical)) else 0
        sd = start_delta[c]
        if kind[c] == RIDGE and side_delta[c] >= sonic and side_delta[c] > sd:
            sd = side_delta[c]  # a corner next to a blunt face starts on the blunt law
        blunt = sd >= blunt_at[row]
        if blunt and kind[c] == RIDGE and sd < sonic:
            blunt = False  # a sharp ridge past detachment is the sonic point: expand from it, past a normal shock
            Jc, Pc = sd, p_blunt
        elif blunt:
            Jc, Pc = j_blunt, p_blunt
        else:
            Jc, Pc = _lookup(J, row, sd), _lookup(P, row, sd)
            dv = start_tip[c]
            if incidence and kind[c] == TIP and row == 1 and dv > 0.0 and dv < blunt_at[1]:
                # cone at incidence (TR 1328 first order): the tangent cone's pressure change from the tip's own
                # inclination dv, scaled to the exact yawed cone's; total pressure uniform, the tip's at dv
                Pv = _lookup(P, 1, dv)
                pv = np.exp(Pv) * _state(_lookup(J, 1, dv) - dv, g)[1]
                ps = np.exp(Pc) * _state(Jc - sd, g)[1]
                pn = pv + _lookup(yaw, 0, dv) * (ps - pv)
                qn = min(max(pn / np.exp(Pv), 1e-12), 1.0)
                Jc, Pc = _ext_nu(_mach_from_q(qn, g), g) + sd, Pv
        if not blunt:
            for k in range(count[c]):
                d0, d1 = corners[c, k, 0], corners[c, k, 1]
                nu0 = Jc - d0
                if nu0 > 0.0 and d1 - d0 > threshold:
                    nu1, Pc = _corner(nu0, Pc, d1 - d0, g, conical_corners, cone)
                    Jc = nu1 + d1
        d = delta[c]
        if blunt and d >= match_delta:
            s2 = np.sin(d) ** 2
            q = s2 + eps * (1.0 - s2)
            mc = _mach_from_q(q, g)
        else:
            mc, q = _state(Jc - d, g)
        cpc = (np.exp(Pc) * q - 1.0) / (0.5 * g * m * m)
        t = min(max((-d - sep0) / (sep1 - sep0), 0.0), 1.0)
        fl = vac + (floor - vac) * t * t * (3.0 - 2.0 * t)
        if cpc < fl:
            cpc = fl
            mc = _mach_from_q(min((1.0 + 0.5 * g * m * m * fl) / np.exp(Pc), 1.0), g)
        cp[c], mach[c] = cpc, mc
    return cp, mach


def march(t: Trace, mach, gamma=1.4, leading="auto", separated="freestream", threshold_deg=5.0,
          tip_start="tangent_cone", corner_shock="oblique"):
    """(Cp, local Mach) of every cell at freestream ``mach`` along traces ``t``. ``tip_start``: a tip's streamlines
    start from the tangent cone of their own inclination, or (``cone_at_incidence``) from the cone at incidence:
    Stone's exact first-order yawed cone about the tip's axis, total pressure uniform (NACA TR 1328).
    ``corner_shock``: compression corners take the oblique shock, or (``conical``) the cone's (corner_cones)."""
    if tip_start not in TIP_STARTS:
        raise ValueError(f"tip_start = {tip_start}: expected one of {', '.join(TIP_STARTS)}")
    if corner_shock not in CORNER_SHOCKS:
        raise ValueError(f"corner_shock = {corner_shock}: expected one of {', '.join(CORNER_SHOCKS)}")
    lw = law(mach, gamma, separated)
    conical = corner_shock == "conical"
    return _march(t.kind, t.start_delta, t.side_delta, t.delta, t.count, t.corners, lw.J, lw.P, lw.blunt_at, lw.consts,
                  LEADING.index(leading), np.radians(threshold_deg), t.start_tip, lw.yaw[None, :],
                  tip_start == "cone_at_incidence", conical, corner_cones(gamma) if conical else _NO_CONES)


def coefficients(g: Grid, conds, axes, ref, gamma=1.4, leading="auto", separated="freestream", threshold_deg=5.0,
                 corner_length=None, faces=None, tip_start="tangent_cone", corner_shock="oblique", carry=None):
    """[CA, CY, CN, Cl, Cm, Cn] (k, 6) per condition (``conds``: Mach, AoA, Beta columns); one trace per flow
    direction, one march per Mach number in it. ``axes`` (x, y, z) of the body in grid axes, ``ref`` (Sref, bref,
    cref, moment point). ``faces`` (cell, centroids, outward vector areas) to sum instead of the cells: each face
    takes its cell's Cp. ``carry``: accounting.Carry over those faces, the fins' carry-over."""
    R = np.column_stack(axes)
    cell, centroid, area = (np.arange(len(g.surf)), g.centroid, g.area) if faces is None else faces
    centre = np.asarray(ref[3], float)
    G = np.zeros((len(g.surf), 6 + (carry.columns.shape[1] if carry else 0)))
    np.add.at(G, cell, np.hstack([area, np.cross(centroid - centre, area)] + ([carry.columns] if carry else [])))
    V, d_of = mk.directions(conds, R)
    machs = np.asarray(conds["Mach"], float)
    raw = np.empty((len(machs), G.shape[1]))
    for d in range(len(V)):
        t = trace(g, V[d], threshold_deg, corner_length)
        rows = np.nonzero(d_of == d)[0]
        for m in np.unique(machs[rows]):
            cp, _ = march(t, m, gamma, leading, separated, threshold_deg, tip_start, corner_shock)
            raw[rows[machs[rows] == m]] = cp @ G
    raw, extra = raw[:, :6], raw[:, 6:]
    if carry:
        carry.apply(raw, extra, machs, centre)
    return mk.to_coefficients(raw, R, ref)
