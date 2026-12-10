"""Local-inclination pressure laws for the mesh driver (``run_local_inclination``), after hypanel's ``methods.py``."""
from __future__ import annotations

import numba as nb
import numpy as np

SEPARATION = (np.radians(30.0), np.radians(60.0))


def _shock_x(mach, gamma):
    """x = M^2 sin^2(beta) - 1 of the detachment shock (closed form), and tan(theta) against x."""
    m2 = mach * mach
    s2 = ((gamma + 1.0) * m2 - 4.0 + np.sqrt((gamma + 1.0) * ((gamma + 1.0) * m2 * m2 + 8.0 * (gamma - 1.0) * m2 + 16.0)))         / (4.0 * gamma * m2)
    return m2 * s2 - 1.0, lambda x: 2.0 * x * np.sqrt((m2 - 1.0 - x) / (1.0 + x)) / (m2 * (gamma + 1.0) - 2.0 * x)


def max_deflection(mach, gamma=1.4):
    """Largest wedge angle with an attached shock (radians)."""
    x, tan_theta = _shock_x(mach, gamma)
    return float(np.arctan(tan_theta(x)))


def oblique_shock_cp(delta, mach, gamma=1.4):
    """Cp behind the weak oblique shock of deflection ``delta`` (array, radians, 0 <= delta <= delta_max): bisection
    on x = M^2 sin^2(beta) - 1 (tan theta rises with x up to detachment), Cp = 4 x / ((gamma + 1) M^2). Exact down to
    delta = 0, where the closed-form cubic root cancels."""
    x_max, tan_theta = _shock_x(mach, gamma)
    target = np.tan(np.clip(delta, 0.0, None))
    lo, hi = np.zeros_like(target), np.full_like(target, x_max)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        low = tan_theta(mid) < target
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return 4.0 * (0.5 * (lo + hi)) / ((gamma + 1.0) * mach * mach)


def prandtl_meyer(m, gamma=1.4):
    g = np.sqrt((gamma + 1.0) / (gamma - 1.0))
    r = np.sqrt(np.maximum(m * m - 1.0, 0.0))
    return g * np.arctan(r / g) - np.arctan(r)


def inverse_prandtl_meyer(nu, gamma=1.4):
    """Mach number with Prandtl-Meyer angle ``nu`` (array; at most nu_max), by bisection in log Mach."""
    lo = np.zeros_like(nu)
    hi = np.full_like(nu, np.log(1e4))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        low = prandtl_meyer(np.exp(mid), gamma) < nu
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return np.exp(0.5 * (lo + hi))


_TABLES = {}


def _expansion_table(mach, gamma):
    """Prandtl-Meyer Cp against turning angle, 0 to 90 degrees on 4001 points (interpolated per face)."""
    key = (round(mach, 9), gamma)
    if key not in _TABLES:
        turn = np.linspace(0.0, 0.5 * np.pi, 4001)
        nu_max = 0.5 * np.pi * (np.sqrt((gamma + 1.0) / (gamma - 1.0)) - 1.0)
        nu = np.minimum(float(prandtl_meyer(np.asarray(mach), gamma)) + turn, nu_max * (1.0 - 1e-9))
        m2 = inverse_prandtl_meyer(nu, gamma)
        ratio = ((1.0 + 0.5 * (gamma - 1.0) * mach**2) / (1.0 + 0.5 * (gamma - 1.0) * m2**2)) ** (gamma / (gamma - 1.0))
        _TABLES[key] = (turn, 2.0 / (gamma * mach**2) * (ratio - 1.0))
    return _TABLES[key]


def expansion_cp(delta, mach, gamma=1.4, separated="freestream"):
    """Leeward Cp (delta <= 0): Prandtl-Meyer from the freestream, limited at vacuum, blended to the separated value
    between 30 and 60 degrees of turning."""
    turn = np.maximum(-delta, 0.0)
    grid, table = _expansion_table(mach, gamma)
    cp = np.interp(turn, grid, table)
    floor = 0.0 if separated == "freestream" else -1.0 / mach**2
    s = np.clip((turn - SEPARATION[0]) / (SEPARATION[1] - SEPARATION[0]), 0.0, 1.0)
    w = s * s * (3.0 - 2.0 * s)
    return cp + (floor - cp) * w


@nb.njit(cache=True)
def normal_shock_total(mn, gamma):
    """p02 / p01 across a normal shock of upstream Mach ``mn`` (1 below Mach 1)."""
    m2 = max(mn, 1.0) ** 2
    a = (gamma + 1.0) * m2 / (2.0 + (gamma - 1.0) * m2)
    b = (gamma + 1.0) / (2.0 * gamma * m2 - (gamma - 1.0))
    return a ** (gamma / (gamma - 1.0)) * b ** (1.0 / (gamma - 1.0))


@nb.njit(cache=True)
def _tm_slope(theta, vr, t, vt0, gamma):
    """Taylor-Maccoll (d theta, d V_r) per unit of t, V_theta = vt0 (1 - s^2) with s = smoothstep(t)."""
    s = t * t * (3.0 - 2.0 * t)
    vt = vt0 * (1.0 - s * s)
    a2 = 0.5 * (gamma - 1.0) * (1.0 - vr * vr - vt * vt)
    dtheta = (a2 - vt * vt) / (vt * vt * vr - a2 * (2.0 * vr + vt / np.tan(theta)))
    k = -vt0 * 2.0 * s * 6.0 * t * (1.0 - t)
    return dtheta * k, vt * dtheta * k


@nb.njit(parallel=True, cache=True)
def _cones_from_shocks(beta, mach, gamma, steps=400):
    """(cone half angle, surface Cp) behind conical shocks of angle ``beta`` (array): the Taylor-Maccoll equation
    integrated from the shock to the cone surface by RK4 in V_theta (hypanel's ``conical.cone_from_shock``)."""
    theta_out, cp_out = np.empty(beta.size), np.empty(beta.size)
    h = 1.0 / steps
    p0 = lambda m: (1.0 + 0.5 * (gamma - 1.0) * m * m) ** (gamma / (gamma - 1.0))  # noqa: E731
    for k in nb.prange(beta.size):
        b = beta[k]
        sb = np.sin(b)
        mn = max(mach * sb, 1.0)
        delta = np.arctan2(2.0 * ((mach * sb) ** 2 - 1.0) / np.tan(b), mach**2 * (gamma + np.cos(2.0 * b)) + 2.0)
        mn2 = np.sqrt((1.0 + 0.5 * (gamma - 1.0) * mn**2) / (gamma * mn**2 - 0.5 * (gamma - 1.0)))
        m2 = mn2 / max(np.sin(b - delta), 1e-6)
        speed = (2.0 / ((gamma - 1.0) * m2**2) + 1.0) ** -0.5
        vt0 = -speed * np.sin(b - delta)
        theta, vr = b, speed * np.cos(b - delta)
        for i in range(steps):
            t = i * h
            a1, b1 = _tm_slope(theta, vr, t, vt0, gamma)
            a2, b2 = _tm_slope(theta + 0.5 * h * a1, vr + 0.5 * h * b1, t + 0.5 * h, vt0, gamma)
            a3, b3 = _tm_slope(theta + 0.5 * h * a2, vr + 0.5 * h * b2, t + 0.5 * h, vt0, gamma)
            a4, b4 = _tm_slope(theta + h * a3, vr + h * b3, t + h, vt0, gamma)
            theta += h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
            vr += h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        v2 = min(max(vr * vr, 1e-6), 1.0 - 1e-6)
        mach_c = np.sqrt(2.0 / (gamma - 1.0) * v2 / (1.0 - v2))
        theta_out[k] = theta
        cp_out[k] = 2.0 / (gamma * mach**2) * (p0(mach) * normal_shock_total(mn, gamma) / p0(mach_c) - 1.0)
    return theta_out, cp_out


def cone_table(mach, gamma=1.4, points=320, thin_points=64):
    """Weak-branch exact cone solutions from half angle 0 to the detachment angle: (theta, Cp), theta increasing."""
    key = ("cone", round(mach, 9), gamma)
    if key not in _TABLES:
        mu = np.arcsin(1.0 / mach)
        span = 0.5 * np.pi - 1e-3 - mu
        wide = span * np.linspace(0.0, 1.0, points + 1)[1:] ** 2
        thin = np.exp(np.linspace(np.log(1e-8), np.log(wide[0]), thin_points, endpoint=False))
        theta, cp = _cones_from_shocks(mu + np.concatenate([thin, wide]), mach, gamma)
        last = int(np.argmax(theta))  # detachment: the largest cone angle on the weak branch
        _TABLES[key] = (np.concatenate([[0.0], theta[:last + 1]]), np.concatenate([[0.0], cp[:last + 1]]))
    return _TABLES[key]


def cone_cp(delta, mach, gamma=1.4):
    """Surface Cp of the exact cone of half angle ``delta`` (array, clamped to 0..detachment); sqrt(Cp) is nearly
    linear in the angle, so it is what is interpolated."""
    theta, cp = cone_table(mach, gamma)
    return np.interp(np.clip(delta, 0.0, theta[-1]), theta, np.sqrt(np.maximum(cp, 0.0))) ** 2


@nb.njit(cache=True)
def _stone_rhs(th, y, s_a, s_b, g):
    """Taylor-Maccoll (y[0:2] = u0, v0, in V_max units) and Stone's first-order yaw terms (u1, v1, w1) of two
    shock-displacement solutions (y[2:5], y[5:8]; entropy perturbations s_a, s_b, constant behind the shock)."""
    u, v = y[0], y[1]
    a2 = 0.5 * (g - 1.0) * (1.0 - u * u - v * v)
    dv = (v * v * u - a2 * (2.0 * u + v / np.tan(th))) / (a2 - v * v)
    da2 = -(g - 1.0) * (u * v + v * dv)
    drho = da2 / ((g - 1.0) * a2)
    out = np.empty(8)
    out[0], out[1] = v, dv
    for k, s in ((2, s_a), (5, s_b)):
        u1, v1, w1 = y[k], y[k + 1], y[k + 2]
        e1 = u * u1 + v * v1
        r1 = -e1 / a2 - s  # rho1 / rho0
        # continuity, linear in v1': x (1 - v^2 / a^2) + rest = 0
        dr1 = -((v * u1 + u * v1 + dv * v1) / a2 - e1 * da2 / (a2 * a2))
        rest = dr1 * v + r1 * dv + (v1 + r1 * v) * (drho + 1.0 / np.tan(th)) + 2.0 * (u1 + r1 * u) + w1 / np.sin(th)
        out[k] = v1
        out[k + 1] = -rest / (1.0 - v * v / a2)
        out[k + 2] = (-(e1 + a2 * s / g) / np.sin(th) - (u + v / np.tan(th)) * w1) / v
    return out


@nb.njit(parallel=True, cache=True)
def _yawed_cones(beta, mach, gamma, steps=2000, stop=1e-4):
    """(cone half angle, dCN/dalpha at alpha 0 per radian on base area) behind conical shocks of angle ``beta``
    (array): Stone's first-order yawed cone, RK4 in theta from the shock to within ``stop`` V_theta of the body, then
    one linear step to it (w1 is log-singular in the entropy layer; u1 and v1 are not)."""
    g = gamma
    theta_out, cna_out = np.empty(beta.size), np.empty(beta.size)
    q = np.sqrt(1.0 / (1.0 + 2.0 / ((g - 1.0) * mach * mach)))
    ainf = np.sqrt(0.5 * (g - 1.0) * (1.0 - q * q))
    for k in nb.prange(beta.size):
        b = beta[k]
        mn = q * np.sin(b) / ainf
        chi = ((g - 1.0) * mn * mn + 2.0) / ((g + 1.0) * mn * mn)
        u0, v0 = q * np.cos(b), -q * np.sin(b) * chi
        a2s = 0.5 * (g - 1.0) * (1.0 - u0 * u0 - v0 * v0)
        dv0 = (v0 * v0 * u0 - a2s * (2.0 * u0 + v0 / np.tan(b))) / (a2s - v0 * v0)
        dchi = -4.0 / ((g + 1.0) * mn ** 3)
        hm = 1e-6
        sig_hi = (np.log(1.0 + 2.0 * g / (g + 1.0) * ((mn + hm) ** 2 - 1.0))
                  - g * np.log((g + 1.0) * (mn + hm) ** 2 / ((g - 1.0) * (mn + hm) ** 2 + 2.0))) / (g - 1.0)
        sig_lo = (np.log(1.0 + 2.0 * g / (g + 1.0) * ((mn - hm) ** 2 - 1.0))
                  - g * np.log((g + 1.0) * (mn - hm) ** 2 / ((g - 1.0) * (mn - hm) ** 2 + 2.0))) / (g - 1.0)
        dsig = (sig_hi - sig_lo) / (2.0 * hm)
        y = np.empty(8)
        y[0], y[1] = u0, v0
        s_ab = np.empty(2)
        for e in range(2):  # shock displacement eps = 0 and 1, transferred to the mean shock
            dvn1 = -q * (1.0 + e) * np.cos(b)
            y[2 + 3 * e] = -q * (1.0 + e) * np.sin(b) - v0 * e
            y[3 + 3 * e] = (chi + q * np.sin(b) * dchi / ainf) * dvn1 - dv0 * e
            y[4 + 3 * e] = e * v0 / np.sin(b) + q * (1.0 + e)
            s_ab[e] = -dsig * dvn1 / ainf
        h = -b / steps
        th = b
        for _ in range(4 * steps):
            if y[1] > -stop * q:
                break
            k1 = _stone_rhs(th, y, s_ab[0], s_ab[1], g)
            k2 = _stone_rhs(th + 0.5 * h, y + 0.5 * h * k1, s_ab[0], s_ab[1], g)
            k3 = _stone_rhs(th + 0.5 * h, y + 0.5 * h * k2, s_ab[0], s_ab[1], g)
            k4 = _stone_rhs(th + h, y + h * k3, s_ab[0], s_ab[1], g)
            y = y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            th += h
        d = _stone_rhs(th, y, s_ab[0], s_ab[1], g)
        step = -y[1] / d[1]
        yc = y + step * d
        thc = th + step
        eps = -yc[3] / (yc[6] - yc[3])
        u1 = yc[2] + eps * (yc[5] - yc[2])
        s1 = s_ab[0] + eps * (s_ab[1] - s_ab[0])
        a2c = 0.5 * (g - 1.0) * (1.0 - yc[0] * yc[0])
        p_ratio = (1.0 + 2.0 * g / (g + 1.0) * (mn * mn - 1.0)) * (a2c / a2s) ** (g / (g - 1.0))  # p_c / p_inf
        k_cp = (-g * yc[0] * u1 / a2c - s1) * p_ratio / (0.5 * g * mach * mach)  # dCp / dalpha, windward ray
        theta_out[k], cna_out[k] = thc, k_cp / (2.0 * np.tan(thc))
    return theta_out, cna_out


def yawed_cone_table(mach, gamma=1.4, points=160, thin_points=32):
    """(theta, dCN/dalpha exact, dCN/dalpha tangent cone) of attached cones, theta increasing from 0 (slender limit 2
    exact). Tangent cone: d Cp_c / d theta / (2 tan theta), from the Taylor-Maccoll table."""
    key = ("yawed", round(mach, 9), gamma)
    if key not in _TABLES:
        mu = np.arcsin(1.0 / mach)
        span = 0.5 * np.pi - 1e-3 - mu
        wide = span * np.linspace(0.0, 1.0, points + 1)[1:] ** 2
        thin = np.exp(np.linspace(np.log(1e-6), np.log(wide[0]), thin_points, endpoint=False))
        theta, cna = _yawed_cones(mu + np.concatenate([thin, wide]), mach, gamma)
        last = int(np.argmax(theta))  # detachment
        theta, cna = theta[:last + 1], cna[:last + 1]
        tab_t, tab_cp = cone_table(mach, gamma)
        tangent = np.gradient(np.interp(theta, tab_t, tab_cp), theta) / (2.0 * np.tan(theta))
        _TABLES[key] = (theta, cna, tangent)
    return _TABLES[key]


IMPACTS = ("wedge", "cone")


def tangent_wedge_cp(delta, mach, cp_max, gamma=1.4, expansion="prandtl_meyer", separated="freestream", limit=None,
                     impact="wedge"):
    """Face Cp from the impact angle ``delta`` (array, radians): windward the tangent wedge (``impact = wedge``, the
    oblique shock) or tangent cone (``cone``, the exact Taylor-Maccoll cone), bridged to ``cp_max`` above detachment.
    """
    if mach <= 1.0:
        raise ValueError("the tangent wedge and cone need a supersonic freestream (Mach > 1)")
    if impact not in IMPACTS:
        raise ValueError(f"impact = {impact}: expected one of {', '.join(IMPACTS)}")
    if impact == "cone":
        theta, _ = cone_table(mach, gamma)
        limit = float(theta[-1])
        surface = cone_cp
    else:
        if limit is None:
            key = ("limit", round(mach, 9), gamma)
            if key not in _TABLES:
                _TABLES[key] = max_deflection(mach, gamma)
            limit = _TABLES[key]
        surface = oblique_shock_cp
    wind = np.maximum(delta, 0.0)
    cp_lim = float(surface(np.asarray([limit * (1.0 - 1e-9)]), mach, gamma)[0])
    attached = surface(np.minimum(wind, limit * (1.0 - 1e-9)), mach, gamma)
    s2, s2l = np.sin(wind) ** 2, np.sin(limit) ** 2
    bridge = cp_lim + (cp_max - cp_lim) * np.clip((s2 - s2l) / max(1.0 - s2l, 1e-12), 0.0, 1.0)
    cp = np.where(wind <= limit, attached, bridge)
    cp = np.where(delta > 0.0, cp, 0.0)
    if expansion == "prandtl_meyer":
        cp = np.where(delta < 0.0, expansion_cp(delta, mach, gamma, separated), cp)
    return cp
