"""Shock-expansion on structured grids (built here, as OpenVSP lays them out) against exact solutions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analytic import (cone, cp, expand, normal_shock_total, oblique, p0_p, polyline_distance, shock_expansion_2d,
                      surface_streamline)
from vsp_ntop import local_methods as lm
from vsp_ntop import shock_expansion as se
from vsp_ntop.geometry import wind_axes

TC, CONE_ANGLE = 0.08, np.radians(15.0)


def diamond_wing(chord=1.0, span=4.0, n_side=12, n_span=21):
    """Diamond wing: rows along the span (flat caps first and last), columns TE -> lower -> LE -> upper."""
    corners = np.array([(chord, 0.0), (0.5 * chord, -0.5 * TC * chord), (0.0, 0.0), (0.5 * chord, 0.5 * TC * chord)])
    s = np.linspace(0.0, 1.0, n_side, endpoint=False)[:, None]
    sec = np.vstack([corners[k] + s * (corners[(k + 1) % 4] - corners[k]) for k in range(4)])
    ys = np.linspace(0.0, span, n_span)
    rows = [np.column_stack([sec[:, 0], np.full(len(sec), y), f * sec[:, 1]]) for y, f in
            zip([ys[0], *ys, ys[-1]], [0.0, *np.ones(n_span), 0.0])]
    return se.grid([np.array(rows)])


def body(stations, n_u, n_w=48):
    """Body of revolution about x through (x, r) stations (a point first), ``n_u`` rows per segment, flat base."""
    x, r = [0.0], [0.0]
    for (x0, r0), (x1, r1), n in zip(stations[:-1], stations[1:], n_u):
        t = np.linspace(0.0, 1.0, n + 1)[1:]
        x += list(x0 + t * (x1 - x0))
        r += list(r0 + t * (r1 - r0))
    x, r = np.array(x + [x[-1]]), np.array(r + [0.0])
    phi = np.linspace(0.0, 2.0 * np.pi, n_w, endpoint=False)
    return se.grid([np.stack([np.broadcast_to(x[:, None], (len(x), n_w)), r[:, None] * np.cos(phi),
                              r[:, None] * np.sin(phi)], axis=-1)])


@pytest.mark.parametrize("mach, alpha", [(2.0, 0.0), (3.0, 4.0), (8.0, 8.0)])
def test_diamond_wing_is_exact(mach, alpha):
    g = diamond_wing()
    c, _ = se.march(se.trace(g, wind_axes(alpha, 0.0)[0]), mach)
    th, a = np.arctan(TC), np.radians(alpha)
    face = np.abs(g.normal[:, 2]) > 0.5
    upper, front = g.normal[:, 2] > 0.0, g.centroid[:, 0] < 0.5
    for up in (True, False):
        le = th - a if up else th + a
        for fr in (True, False):
            want = cp(shock_expansion_2d(mach, le, le if fr else le - 2.0 * th), mach)
            np.testing.assert_allclose(c[face & (upper == up) & (front == fr)], want, atol=5e-7)


def test_detached_leading_edge_is_sonic_at_the_corner():
    """Mach 1.3, alpha 10: the lower leading edge (14.6 deg) is past detachment, so the lower surface expands from
    sonic at the edge, behind a normal shock."""
    mach, alpha = 1.3, 10.0
    g = diamond_wing()
    t = se.trace(g, wind_axes(alpha, 0.0)[0])
    c, _ = se.march(t, mach)
    th = np.arctan(TC)
    sd = th + np.radians(alpha)
    assert se.law(mach).blunt_at[0] <= sd < se.law(mach).consts[8]
    p_sonic = p0_p(mach) * normal_shock_total(mach) / p0_p(1.0)
    lower, front = (g.normal[:, 2] < -0.5), g.centroid[:, 0] < 0.5
    np.testing.assert_allclose(c[lower & front], cp(p_sonic, mach), atol=1e-6)
    np.testing.assert_allclose(c[lower & ~front], cp(expand(1.0, p_sonic, 2.0 * th)[1], mach), atol=1e-6)


@pytest.mark.parametrize("mach", [2.0, 5.0])
@pytest.mark.parametrize("corner_shock", se.CORNER_SHOCKS)
def test_cone_cylinder_flare(mach, corner_shock):
    """Cone (Taylor-Maccoll), Prandtl-Meyer around the shoulder, at the flare an oblique shock or the cone's of the
    flare angle; at the facets' own inclination (a 48-sided pyramid's faces are 0.03 deg flatter than the cone)."""
    t = np.tan(CONE_ANGLE)
    g = body([(0.0, 0.0), (0.3, 0.3 * t), (0.6, 0.3 * t), (0.8, 0.5 * t)], [30, 20, 20], n_w=48)
    c, _ = se.march(se.trace(g, [1.0, 0.0, 0.0]), mach, corner_shock=corner_shock)
    x, side = g.centroid[:, 0], np.abs(g.normal[:, 0]) < 0.99
    facet = np.arctan(t * np.cos(np.pi / 48))
    mc, pc = cone(mach, facet)
    my, py = expand(mc, pc, facet)
    p_flare = py * (oblique(my, facet) if corner_shock == "oblique" else cone(my, facet))[1]
    np.testing.assert_allclose(c[side & (x < 0.3)], cp(pc, mach), atol=2e-4)
    np.testing.assert_allclose(c[side & (x > 0.3) & (x < 0.6)], cp(py, mach), atol=2e-4)
    np.testing.assert_allclose(c[side & (x > 0.6)], cp(p_flare, mach), atol=2e-4)


@pytest.mark.parametrize("mach", [1.3, 2.0, 5.0, 12.0])
@pytest.mark.parametrize("deg", [5.0, 15.0, 22.0])
def test_conical_corner_is_taylor_maccoll(mach, deg):
    """A conical corner from the freestream is the exact cone of half angle the turn (subsonic surfaces included)."""
    g = 1.4
    nu, lp0 = se._corner(se._pm(mach, g), np.log(se._p0(mach, g)), np.radians(deg), g, True, se.corner_cones(g))
    got = (np.exp(lp0) * se._state(nu, g)[1] - 1.0) / (0.5 * g * mach * mach)
    np.testing.assert_allclose(got, lm.cone_cp(np.radians(deg), mach), rtol=2e-3, atol=2e-4)


def test_streamlines_on_a_cone_at_incidence():
    """Traced paths stay within a small fraction of a cell of the exact surface streamline."""
    t = np.tan(CONE_ANGLE)
    g = body([(0.0, 0.0), (0.3, 0.3 * t)], [40], n_w=64)
    v = wind_axes(10.0, 5.0)[0]
    grad = lambda p: np.array([-t, *(p[1:] / np.hypot(p[1], p[2]))])  # noqa: E731
    for cell in np.nonzero((np.abs(g.normal[:, 0]) < 0.99) & (g.centroid[:, 0] > 0.15))[0][::97]:
        path, _ = se.streamline(g, v, cell)
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        exact = surface_streamline(path[0], v, grad, 1.5 * length, stop=lambda p: p[0] - 0.01)
        clear = path[path[:, 0] > 0.02]  # clear of the apex, where the reference stops
        assert polyline_distance(clear, exact).max() < 0.1 * g.size


def test_coefficients_one_trace_per_direction():
    g = diamond_wing()
    conds = pd.DataFrame({"Mach": [3.0, 5.0, 3.0], "AoA": [4.0, 4.0, 0.0], "Beta": [0.0, 0.0, 0.0]})
    axes = (np.eye(3)[0], np.eye(3)[1], np.eye(3)[2])
    ref = (4.0, 4.0, 1.0, (0.25, 0.0, 0.0))
    out = se.coefficients(g, conds, axes, ref)
    G = np.hstack([g.area, np.cross(g.centroid - np.array(ref[3]), g.area)])
    for k, row in conds.iterrows():
        c, _ = se.march(se.trace(g, wind_axes(row.AoA, row.Beta)[0]), row.Mach)
        np.testing.assert_allclose(out[k], np.hstack([-(c @ G)[:3] / ref[0], -(c @ G)[3:] / (ref[0] * ref[2])]))
    # 2D: CN = c_n of the section, from the exact face pressures
    th, a, m = np.arctan(TC), np.radians(4.0), 3.0
    lo = [cp(shock_expansion_2d(m, th + a, d), m) for d in (th + a, -th + a)]
    up = [cp(shock_expansion_2d(m, th - a, d), m) for d in (th - a, -th - a)]
    cn = 0.5 * (lo[0] + lo[1] - up[0] - up[1])
    assert out[0, 2] == pytest.approx(cn, rel=1e-6)


# Kopal's exact yawed cones (NACA TR 1328 Figure 4): dCN/dalpha at alpha 0, per radian on base area
KOPAL = [(3.0, 10.0, 1.820), (3.0, 18.0, 1.720), (5.0, 6.0, 1.865), (5.0, 16.0, 1.800), (10.0, 2.0, 1.885),
         (10.0, 8.0, 1.925), (10.0, 20.0, 1.775)]


@pytest.mark.parametrize("mach, half, want", KOPAL)
def test_yawed_cone_matches_kopal(mach, half, want):
    theta, exact, _ = lm.yawed_cone_table(mach)
    assert np.interp(np.radians(half), theta, exact) == pytest.approx(want, abs=0.012)


@pytest.mark.parametrize("mach", [3.0, 6.0])
def test_cone_at_incidence_tip_start(mach):
    """A cone's streamlines all start at the tip: with the cone at incidence its dCN/dalpha is Stone's (the tangent
    cone's is higher); at alpha 0 both starts are the same."""
    g = body([(0.0, 0.0), (1.0, np.tan(CONE_ANGLE))], [24], n_w=64)
    side = np.abs(g.normal[:, 0]) < 0.99
    facet = np.arctan(np.tan(CONE_ANGLE) * np.cos(np.pi / 64))
    t0 = se.trace(g, wind_axes(0.0, 0.0)[0])
    np.testing.assert_allclose(se.march(t0, mach)[0], se.march(t0, mach, tip_start="cone_at_incidence")[0], atol=1e-12)
    alpha = 0.25
    t = se.trace(g, wind_axes(alpha, 0.0)[0])
    base = np.pi * np.tan(facet) ** 2
    slope = {s: -(se.march(t, mach, tip_start=s)[0][side] @ g.area[side, 2]) / base / np.radians(alpha)
             for s in se.TIP_STARTS}
    theta, exact, tangent = lm.yawed_cone_table(mach)
    assert slope["cone_at_incidence"] == pytest.approx(np.interp(facet, theta, exact), rel=0.01)
    assert slope["tangent_cone"] == pytest.approx(np.interp(facet, theta, tangent), rel=0.01)
