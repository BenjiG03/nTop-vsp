"""Viscous Correction (VSP) on exported pressures, Polar Plot (VSP), Center of Pressure (VSP) through ntopcl."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from analytic import skin_friction
from cases import CENTER_DATABASE, CREF, MACHS, PLOT_DATABASE, SREF, TRANSITION_RE, WALL_T
from conftest import WORK
from vsp_ntop import pressure
from vsp_ntop.geometry import wind_axes

pytestmark = pytest.mark.e2e
COLS = ["CA", "CY", "CN", "Cl", "Cm", "Cn"]


def source(case):
    """The exported faces (centroids, vector areas, unit normals, components) of the case a viscous case reads, and
    its Cp at a flight condition case."""
    from cases import CASES
    base = os.path.join(WORK, next(body for name, _, body, _, _ in CASES if name == case))
    faces = pressure.read_faces(base)
    return faces, lambda n: pressure.read(base, n, len(faces[0]))[1]


@pytest.mark.parametrize("case, transition, wall_t", [
    ("visc_plate_laminar", 1e300, None), ("visc_plate_turbulent", 0.0, None), ("visc_cone_wall", TRANSITION_RE, WALL_T)])
def test_friction_on_the_exported_pressures(results, case, transition, wall_t):
    """Every condition (every altitude) against the friction face by face on the pressure case's faces, at its Cp."""
    if case not in results:
        pytest.fail(f"{case}: no coefficient table written")
    table = results[case]
    (cen, va, n, comp), cp_at = source(case)
    flight = pd.read_csv(os.path.join(WORK, "flight.ntvsp.flight.csv"))
    assert len(table) == len(flight)
    for r, c in zip(table, flight.to_dict("records")):
        assert (r["Mach"], r["Altitude"], r["AoA"], r["Beta"]) == (c["Mach"], c["Altitude"], c["AoA"], c["Beta"])
        v = wind_axes(c["AoA"], c["Beta"])[0]
        cp, raw = cp_at(c["Case"]), 0.0
        for name in np.unique(comp):  # running lengths from each component's most upstream face
            k = comp == name
            raw = raw + skin_friction(cp[k], n[k], cen[k], np.linalg.norm(va[k], axis=1), v, (cen[k] @ v).min(),
                                      c["Mach"], c["Pressure"], c["Temperature"], cen[k], transition, wall_t)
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
