"""Shock-Expansion on Mesh (VSP) against exact solutions, through ntopcl (see conftest.py)."""
from __future__ import annotations

import numpy as np
import pytest

from analytic import cp, cone, shock_expansion_2d
from cases import CONE_HALF_ANGLE, CONE_LENGTH, DIAMOND, DIAMOND_EXACT, SREF
from test_newtonian_e2e import _flight_rows, _point_map, by_condition

pytestmark = pytest.mark.e2e
CHORD, SPAN, TC = DIAMOND


def diamond_cp(mach, alpha_deg, upper, front):
    """Exact 2D Cp on a facet of the diamond section."""
    th, a = np.arctan(TC), np.radians(alpha_deg)
    le = th - a if upper else th + a
    return cp(shock_expansion_2d(mach, le, le if front else le - 2.0 * th), mach)


@pytest.mark.parametrize("table", ["se_diamond"], indirect=True)
def test_diamond_wing_coefficients(table):
    """Away from the Newtonian blend, every facet carries the exact 2D pressure (the tip caps add no CA or CN)."""
    rows = {(r["Mach"], r["AoA"]): r for r in by_condition(table)}
    planform = CHORD * SPAN / SREF
    for m, a in DIAMOND_EXACT:
        c = {(u, f): diamond_cp(m, a, u, f) for u in (True, False) for f in (True, False)}
        cn = 0.5 * (c[False, True] + c[False, False] - c[True, True] - c[True, False]) * planform
        ca = 0.5 * TC * (c[False, True] + c[True, True] - c[False, False] - c[True, False]) * planform
        r = rows[(m, a)]
        assert r["CA"] == pytest.approx(ca, rel=1e-4), f"Mach {m} alpha {a}"
        assert r["CN"] == pytest.approx(cn, rel=1e-4, abs=1e-8), f"Mach {m} alpha {a}"


def test_diamond_wing_pressures(results):
    """Export Pressures: the exposed face centroids off the caps carry p_inf + q Cp of their facet."""
    from conftest import WORK
    for case, row in _flight_rows().items():
        if (row["Mach"], row["AoA"]) not in DIAMOND_EXACT:
            continue
        name = f"se_diamond.ntvsp.pressure.{case}.csv"
        assert name in results["_files"], name
        p = np.array(_point_map(f"{WORK}/{name}"))
        side = (p[:, 1] > 1e-6) & (p[:, 1] < SPAN - 1e-6)
        assert side.sum() > 100
        want = np.array([diamond_cp(row["Mach"], row["AoA"], z > 0.0, x < 0.5 * CHORD) for x, _, z, _ in p[side]])
        q = row["Dynamic_Pressure"]
        np.testing.assert_allclose((p[side, 3] - row["Pressure"]) / q, want, atol=1e-5, err_msg=f"case {case}")


@pytest.mark.parametrize("table", ["se_cone"], indirect=True)
def test_cone_at_zero_incidence(table):
    """Every streamline starts at the tip on the Taylor-Maccoll cone of the facets' inclination (65 points around:
    64 sides); the base carries none."""
    facet = np.arctan(np.tan(np.radians(CONE_HALF_ANGLE)) * np.cos(np.pi / 64))
    base = np.pi * (CONE_LENGTH * np.tan(np.radians(CONE_HALF_ANGLE))) ** 2 / SREF
    for r in by_condition(table):
        if r["AoA"] == 0.0:
            expected = cp(cone(r["Mach"], facet)[1], r["Mach"]) * base
            assert r["CA"] == pytest.approx(expected, rel=2e-3), f"Mach {r['Mach']}"
            assert abs(r["CN"]) < 1e-4 * expected
