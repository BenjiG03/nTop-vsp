"""Viscous Correction (VSP), Polar Plot (VSP) and Center of Pressure (VSP) through ntopcl (see conftest.py)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from analytic import skin_friction
from cases import CENTER_DATABASE, CREF, MACHS, PLOT_DATABASE, SREF, TRANSITION_RE, WALL_T
from conftest import WORK
from vsp_ntop import run_local_inclination as rm
from vsp_ntop.common import Settings
from vsp_ntop.geometry import wind_axes

pytestmark = pytest.mark.e2e
COLS = ["CA", "CY", "CN", "Cl", "Cm", "Cn"]


def mesh(case):
    """Per component of the case's faces: (centroids, vector areas, unit normals, vertices), in metres, as the driver
    reads them."""
    base = os.path.join(WORK, case)
    s = Settings(base + ".ntvsp.settings.txt")
    cen, va, n, _, parts = rm.model_mesh(s, base, False, lambda m: None)
    tri = rm.read_stl(base + ".ntvsp.mesh.stl")
    tri = tri[rm.faces_kept(tri)] * 1e-3
    return [(cen[k], va[k], n[k], np.unique(tri[k].reshape(-1, 3), axis=0))
            for k in (parts == p for p in range(parts.max() + 1))]


@pytest.mark.parametrize("case, inviscid, transition, wall_t", [
    ("visc_plate_laminar", "freestream", 1e300, None), ("visc_plate_turbulent", "freestream", 0.0, None),
    ("visc_cone_wall", "newtonian", TRANSITION_RE, WALL_T)])
def test_friction_is_the_ntop_graphs(results, case, inviscid, transition, wall_t):
    """Every condition (every altitude) against the removed nTop graph, face by face on the same faces."""
    if case not in results:
        pytest.fail(f"{case}: no coefficient table written")
    table = results[case]
    components = mesh(case)
    flight = pd.read_csv(os.path.join(WORK, "flight.ntvsp.flight.csv"))
    assert len(table) == len(flight)
    for r, c in zip(table, flight.to_dict("records")):
        assert (r["Mach"], r["Altitude"], r["AoA"], r["Beta"]) == (c["Mach"], c["Altitude"], c["AoA"], c["Beta"])
        v = wind_axes(c["AoA"], c["Beta"])[0]
        raw = 0.0
        for cen, va, n, verts in components:  # running lengths from each component's most upstream point
            cp = np.zeros(len(n))
            if inviscid == "newtonian":
                cp = rm.cp_max(c["Mach"], "modified") * np.maximum(-(n @ v), 0.0) ** 2
            raw = raw + skin_friction(cp, n, cen, np.linalg.norm(va, axis=1), v, (verts @ v).min(), c["Mach"],
                                      c["Pressure"], c["Temperature"], cen, transition, wall_t)
        want = np.concatenate([raw[:3] / SREF, raw[3:] / (SREF * CREF)])
        got = np.array([r[k] for k in COLS])
        assert np.abs(got - want).max() <= 1e-9 * np.abs(want).max(), f"Mach {c['Mach']} alpha {c['AoA']}"
    assert min(r["CA"] for r in table) > 0.0


def test_turbulent_plate_friction_exceeds_laminar(results):
    lam = {(r["Mach"], r["AoA"]): r["CA"] for r in results["visc_plate_laminar"]}
    for r in results["visc_plate_turbulent"]:
        assert r["CA"] > 2.0 * lam[(r["Mach"], r["AoA"])]


def test_friction_in_the_database(results):
    for case in ("visc_plate_laminar", "visc_cone_wall"):
        db = results["db_" + case]
        for r, d in zip(results[case], db):
            a = np.radians(r["AoA"])
            assert d["CD"] == pytest.approx(r["CA"] * np.cos(a) + r["CN"] * np.sin(a), rel=1e-9, abs=1e-15)


def test_polar_plot_image(results):
    path = os.path.join(WORK, "polar.png")
    assert os.path.isfile(path) and os.path.getsize(path) > 10_000
    with open(path, "rb") as f:
        assert f.read(8) == b"\x89PNG\r\n\x1a\n"


def _points(node):
    if node.get("type") == "point":
        return [[c["val"] for c in node["value"]]]
    return [p for c in node.get("components", []) for p in _points(c)]


def test_centers_of_pressure_and_aerodynamic_centers(results):
    """The two Center of Pressure (VSP) outputs, last in the notebook's group, are the database's tables."""
    groups = results["_json"][0]["components"]
    cp = pd.read_csv(os.path.join(WORK, CENTER_DATABASE + ".ntvsp.center_of_pressure.csv"))
    ac = pd.read_csv(os.path.join(WORK, CENTER_DATABASE + ".ntvsp.aerodynamic_center.csv"))
    assert len(ac) == len(MACHS)
    for node, want in zip(groups[-2:], (cp, ac)):
        got = np.array(_points(node))
        np.testing.assert_allclose(got, want[["X", "Y", "Z"]].to_numpy(), rtol=1e-6, atol=1e-9)
    db = pd.read_csv(os.path.join(WORK, CENTER_DATABASE + ".ntvsp.database.csv"))
    on = db.CN.abs() >= 1e-6
    np.testing.assert_allclose(cp.X[on], (-db.Cm * CREF / db.CN)[on], rtol=1e-9)
    assert PLOT_DATABASE in {os.path.splitext(f)[0].split(".")[0] for f in results["_files"]}
