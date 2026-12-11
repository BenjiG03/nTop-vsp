"""Modified Newtonian (VSP) and Local Inclination on Model and on Mesh (VSP) against analytic solutions, and the
pressure readers, through ntopcl (see conftest.py)."""
from __future__ import annotations

import csv
import os

import numpy as np
import pytest

from analytic import cone, cp, cp_max_rayleigh, oblique_shock_cp, prandtl_meyer_cp
from cases import ALPHAS, CP_MAX_FACTOR, FACTOR_CASE, MACHS, PLATE, SPHERE_R, SREF

pytestmark = pytest.mark.e2e


def wind(row):
    """(CD, CL) of a row from its body-axis CA, CN (zero sideslip)."""
    a = np.radians(row["AoA"])
    return (row["CA"] * np.cos(a) + row["CN"] * np.sin(a), row["CN"] * np.cos(a) - row["CA"] * np.sin(a))


def by_condition(rows):
    got = {(r["Mach"], r["AoA"]) for r in rows}
    want = {(m, a) for m in MACHS for a in ALPHAS}
    assert got == want, f"conditions {sorted(got)}, expected {sorted(want)}"
    return rows


SPHERE_AREA = np.pi * SPHERE_R**2 / SREF
CHORD, SPAN, THICK = PLATE
PLANFORM = CHORD * SPAN / SREF
EDGE = THICK * SPAN / SREF


# --- tests

@pytest.mark.parametrize("table, cp_max", [
    ("si_sphere_classical", lambda m: 2.0),
    ("mesh_sphere_modified", cp_max_rayleigh),
    (FACTOR_CASE, lambda m: CP_MAX_FACTOR * 2.0),
], indirect=["table"])
def test_sphere_drag(table, cp_max):
    for r in by_condition(table):
        cd, cl = wind(r)
        expected = 0.5 * cp_max(r["Mach"]) * SPHERE_AREA
        assert cd == pytest.approx(expected, rel=5e-3), f"Mach {r['Mach']} alpha {r['AoA']}"
        assert abs(cl) < 2e-3 * expected and abs(r["CY"]) < 2e-3 * expected


@pytest.mark.parametrize("table", ["on_mesh_sphere_modified"], indirect=True)
def test_sphere_drag_on_mesh(table):
    """Local Inclination on Mesh on nTop's mesh of the sphere, normals from the sphere: faceting costs under 1%."""
    for r in by_condition(table):
        cd, cl = wind(r)
        expected = 0.5 * cp_max_rayleigh(r["Mach"]) * SPHERE_AREA
        assert cd == pytest.approx(expected, rel=1e-2), f"Mach {r['Mach']} alpha {r['AoA']}"
        assert abs(cl) < 1e-2 * expected and abs(r["CY"]) < 1e-2 * expected


@pytest.mark.parametrize("table", ["mesh_plate_classical"], indirect=True)
def test_plate_newtonian(table):
    for r in by_condition(table):
        a = np.radians(r["AoA"])
        where = f"Mach {r['Mach']} alpha {r['AoA']}"
        assert r["CN"] == pytest.approx(2.0 * np.sin(a) ** 2 * PLANFORM, rel=1e-2, abs=1e-4), where
        assert r["CA"] == pytest.approx(2.0 * np.cos(a) ** 2 * EDGE, rel=1e-2, abs=1e-4), where


@pytest.mark.parametrize("table", ["tw_plate"], indirect=True)
def test_plate_tangent_wedge(table):
    for r in by_condition(table):
        a = np.radians(r["AoA"])
        expected = (oblique_shock_cp(r["Mach"], a) - prandtl_meyer_cp(r["Mach"], a)) * PLANFORM
        assert r["CN"] == pytest.approx(expected, rel=1e-2, abs=1e-4), f"Mach {r['Mach']} alpha {r['AoA']}"


def test_cp_max_factor_at_the_faces(results):
    """nTop evaluates the Cp Max Factor at every face: the default 1, or the case's own."""
    from conftest import WORK
    for case in ("mesh_sphere_modified", "mesh_plate_classical", "tw_plate", FACTOR_CASE):
        v = np.loadtxt(os.path.join(WORK, f"{case}.ntvsp.mesh_cp_max_factor.csv"), delimiter=",")
        assert np.allclose(v[:, 3], CP_MAX_FACTOR if case == FACTOR_CASE else 1.0), case


@pytest.mark.parametrize("case", ["si_sphere_classical", "mesh_sphere_modified", FACTOR_CASE,
                                  "mesh_plate_classical", "tw_plate", "tw_cone", "mesh_sphere_export", "se_diamond",
                                  "se_cone", "on_mesh_sphere_modified"])
def test_aero_database_matches_table(results, case):
    """Coefficients Contribution -> Aero Database on the same flight condition gives back the table's CL and CD."""
    for key in (case, "db_" + case):
        if key not in results:
            pytest.fail(f"{key}: no table written")
    table = {(r["Mach"], r["AoA"]): wind(r) for r in by_condition(results[case])}
    rows = results["db_" + case]
    assert len(rows) == len(table)
    for r in rows:
        cd, cl = table[(r["Mach"], r["AoA"])]
        where = f"Mach {r['Mach']} alpha {r['AoA']}"
        assert r["CD"] == pytest.approx(cd, rel=1e-6, abs=1e-9), where
        assert r["CL"] == pytest.approx(cl, rel=1e-6, abs=1e-9), where


def test_aero_database_sphere_drag(results):
    rows = results.get("db_mesh_sphere_modified")
    assert rows, "no database written"
    for r in rows:
        assert r["CD"] == pytest.approx(0.5 * cp_max_rayleigh(r["Mach"]) * SPHERE_AREA, rel=5e-3)


# --- tangent cone

@pytest.mark.parametrize("table", ["tw_cone"], indirect=True)
def test_tangent_cone_on_a_cone(table):
    """A sharp cone at zero incidence: the tangent cone gives the exact cone pressure on every face, the base none."""
    from cases import CONE_HALF_ANGLE, CONE_LENGTH
    base = np.pi * (CONE_LENGTH * np.tan(np.radians(CONE_HALF_ANGLE))) ** 2 / SREF
    rows = [r for r in by_condition(table) if r["AoA"] == 0.0]
    for r in rows:
        expected = cp(cone(r["Mach"], np.radians(CONE_HALF_ANGLE))[1], r["Mach"]) * base
        assert r["CA"] == pytest.approx(expected, rel=1e-2), f"Mach {r['Mach']}"
        assert abs(r["CN"]) < 1e-3 * expected


# --- pressure exports and readers

def _flight_rows():
    from conftest import WORK
    with open(f"{WORK}/flight.ntvsp.flight.csv", newline="") as f:
        return {int(float(r["Case"])): {k: float(v) for k, v in r.items()} for r in csv.DictReader(f)}


def _point_map(path):
    with open(path) as f:
        return [tuple(float(v) for v in line.split(",")) for line in f if line.strip()]


def test_pressure_export_newtonian_sphere(results):
    """Local Inclination on Model (Modified Newtonian) with Export Pressures: every face centroid of every flight
    condition case carries Cp = Cp_max max(-n.V, 0)^2, n the sphere's radial normal."""
    from conftest import WORK
    flight = _flight_rows()
    assert set(flight) == set(range(1, len(MACHS) * len(ALPHAS) + 1))
    for case, row in flight.items():
        name = f"mesh_sphere_export.ntvsp.cp.{case}.csv"
        assert name in results["_files"], name
        a = np.radians(row["AoA"])
        v = (np.cos(a), 0.0, np.sin(a))
        cp_max = cp_max_rayleigh(row["Mach"])
        worst = 0.0
        for x, y, z, c in _point_map(f"{WORK}/{name}"):
            r = np.sqrt(x * x + y * y + z * z)
            sine = max(-(x * v[0] + y * v[1] + z * v[2]) / r, 0.0)
            worst = max(worst, abs(c - cp_max * sine * sine))
        assert worst < 1e-5, f"case {case}: Cp off by {worst:.3g}"


def test_exported_faces_carry_the_body_normals(results):
    """The faces file's normals are the ones the method used: the sphere's radial ones from its Body, not the facets'."""
    from conftest import WORK
    from vsp_ntop import pressure
    c, S, n, _ = pressure.read_faces(f"{WORK}/mesh_sphere_export")
    np.testing.assert_allclose(n, c / np.linalg.norm(c, axis=1)[:, None], atol=1e-6)
    assert np.abs(n - S / np.linalg.norm(S, axis=1)[:, None]).max() > 1e-3


def test_cp_files_only_when_exported(results):
    exported = {f.split(".ntvsp.")[0] for f in results["_files"] if ".ntvsp.cp." in f or ".ntvsp.cp_jump." in f}
    assert exported == {"mesh_sphere_export", "mesh_plate_export", "se_diamond", "se_cone", "fake", "cp_fit_applied"}


def _reads(results):
    from cases import CASES
    out = results["_json"]
    assert out, "ntopcl wrote no output"
    comps = out[0]["components"][len(CASES):len(CASES) + 4]  # the four reads; the Aero Fit outputs follow

    def plain(c):
        v = c["value"]
        return [p["val"] for p in v] if isinstance(v, list) else v["val"]
    return [[plain(c) for c in group["components"]] if group["type"] == "group" else
            [x["val"] for x in group["value"]["value"]] for group in comps]


def test_surface_pressure_reader(results):
    """Surface Pressure (VSP): p_inf + q Cp of the exported Cp, with the case's flight condition row."""
    from cases import READ_CASE, READ_ROWS
    from conftest import WORK
    rows = _point_map(f"{WORK}/{READ_CASE[0]}.ntvsp.cp.{READ_CASE[1]}.csv")
    row = _flight_rows()[READ_CASE[1]]
    got = _reads(results)[0]
    n = len(READ_ROWS)
    for k, i in enumerate(READ_ROWS):
        assert got[k] == pytest.approx(row["Pressure"] + row["Dynamic_Pressure"] * rows[i][3], rel=1e-8)
        assert got[n + k] == pytest.approx(list(rows[i][:3]), abs=1e-9)


def test_surface_pressure_jump_reader(results):
    from cases import FAKE_JUMP, REFERENCE_PRESSURE
    q = _flight_rows()[1]["Dynamic_Pressure"]
    got = _reads(results)[1]
    n = len(FAKE_JUMP)
    for k, (x, y, z, dcp) in enumerate(FAKE_JUMP):
        assert got[k] == pytest.approx(REFERENCE_PRESSURE + q * dcp)
        assert got[n + k] == pytest.approx([x, y, z], abs=1e-12)


def test_newtonian_pressure_field(results):
    """Modified Newtonian Pressure (VSP), Classical Cp_max, at points on the sphere."""
    from cases import FIELD_CASE, FIELD_POINTS_MM
    row = _flight_rows()[FIELD_CASE]
    a = np.radians(row["AoA"])
    got = _reads(results)[2]
    for (x, y, z), p in zip(FIELD_POINTS_MM, got):
        r = np.sqrt(x * x + y * y + z * z)
        sine = max(-(x * np.cos(a) + z * np.sin(a)) / r, 0.0)
        assert p == pytest.approx(row["Pressure"] + row["Dynamic_Pressure"] * 2.0 * sine * sine, rel=1e-6)


def test_surface_cp_reader(results):
    """Surface Cp (VSP): the exported Cp as it is."""
    from cases import READ_CASE, READ_ROWS
    from conftest import WORK
    rows = _point_map(f"{WORK}/{READ_CASE[0]}.ntvsp.cp.{READ_CASE[1]}.csv")
    got = _reads(results)[3]
    n = len(READ_ROWS)
    for k, i in enumerate(READ_ROWS):
        assert got[k] == pytest.approx(rows[i][3], rel=1e-8, abs=1e-10)
        assert got[n + k] == pytest.approx(list(rows[i][:3]), abs=1e-9)
