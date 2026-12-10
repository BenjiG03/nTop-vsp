"""Reference Aero Table, Aero Fit Case, Aero Fit, Apply Aero Fit and Base Drag Contribution through ntopcl, on the
plate (see conftest.py and cases.py)."""
from __future__ import annotations

import csv
import json
import os

import numpy as np
import pytest

from cases import BASE_AREA, BASE_CENTER_MM, CP_WEIGHTS, CREF, FIT_WEIGHTS, MACHS, SPHERE_EXTENT, SREF
from conftest import WORK

pytestmark = pytest.mark.e2e


def _rows(name):
    path = os.path.join(WORK, name)
    if not os.path.exists(path):
        pytest.fail(f"{name} not written")
    with open(path, newline="") as f:
        return [{k: (v if k in ("Case", "Coefficient") else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def test_reference_table_aliases(results):
    """Body-axis columns under other names come out as CL and CD of the same force."""
    for r in _rows("plate_ref.ntvsp.coefficients.csv"):
        a = np.radians(r["AoA"])
        cn, ca = r["CL"] * np.cos(a) + r["CD"] * np.sin(a), r["CD"] * np.cos(a) - r["CL"] * np.sin(a)
        assert ca == pytest.approx(2.0 * np.cos(a) ** 2 * 0.1 * 0.002 / SREF, rel=1e-9)
        assert cn >= 0.0
    info = open(os.path.join(WORK, "plate_ref.ntvsp.reference.txt")).read()
    assert "coefficients = CL;CD" in info


def test_unused_case_input_is_empty(results):
    """Aero Fit Case inputs left at their `none` default reach the driver as empty, not as a file named none."""
    lines = open(os.path.join(WORK, "fit.ntvsp.settings.txt")).read().splitlines()
    cases = {}
    for line in lines:
        key, _, value = line.partition(" = ")
        if key == "case.name":
            name = value
        elif key in ("case.flight", "case.database"):
            cases.setdefault(name, {})[key] = value.strip()
    assert cases["plate"]["case.database"] == "" and cases["plate"]["case.flight"]
    assert cases["plate_db"]["case.flight"] == "" and cases["plate_db"]["case.database"]


def test_fit_recovers_the_mix(results):
    recipe = json.load(open(os.path.join(WORK, "fit.ntvsp.recipe.json")))
    assert [c["name"] for c in recipe["training"]["cases"]] == ["plate", "plate_db"]
    w = {t["method"]: t["weight"] for t in recipe["coefficients"]["CL"]["terms"]}
    for name, want in FIT_WEIGHTS.items():
        assert w.get(name, 0.0) == pytest.approx(want, abs=0.05), w
    e = recipe["coefficients"]["CL"]["errors"]
    assert e["cross_validated"]["rmse"] < 0.05 * e["sum_of_methods"]["rmse"]
    charts = os.listdir(os.path.join(WORK, "fit_charts"))
    for name in ("summary.png", "CL_parity.png", "CL_curves.png", "CL_terms.png", "CD_selection.png"):
        assert name in charts


def test_apply_reproduces_the_fit(results):
    """Apply Aero Fit on the training flight condition gives the fit's own values, and they reach a database."""
    points = {(r["Mach"], r["AoA"], r["Coefficient"]): r["Fit"] for r in _rows("fit.ntvsp.fit_points.csv")
              if r["Case"] == "plate"}
    applied = _rows("fit_applied.ntvsp.coefficients.csv")
    db = {(r["Mach"], r["AoA"]): r for r in _rows("db_fit_applied.ntvsp.database.csv")}
    assert len(applied) == len(db) == len(points) // 2
    for r in applied:
        for c in ("CL", "CD"):
            assert r[c] == pytest.approx(points[(r["Mach"], r["AoA"], c)], rel=1e-9, abs=1e-12)
            assert db[(r["Mach"], r["AoA"])][c] == pytest.approx(r[c], rel=1e-9, abs=1e-12)


def test_kriging_fit_and_apply(results):
    """Model Kriging through the blocks: the recipe holds a kriging model per coefficient, beats the methods' sum held
    out, and Apply Aero Fit reproduces its fitted values."""
    recipe = json.load(open(os.path.join(WORK, "fit_kriging.ntvsp.recipe.json")))
    assert recipe["settings"]["model"] == "kriging" and recipe["settings"]["inputs"] == "methods"
    for c in ("CL", "CD"):
        entry = recipe["coefficients"][c]
        assert entry["model"] == "kriging"
        assert entry["errors"]["cross_validated"]["rmse"] < 0.5 * entry["errors"]["sum_of_methods"]["rmse"]
    points = {(r["Mach"], r["AoA"], r["Coefficient"]): r["Fit"] for r in _rows("fit_kriging.ntvsp.fit_points.csv")
              if r["Case"] == "plate"}
    for r in _rows("fit_kriging_applied.ntvsp.coefficients.csv"):
        for c in ("CL", "CD"):
            assert r[c] == pytest.approx(points[(r["Mach"], r["AoA"], c)], rel=1e-9, abs=1e-12)


def test_bayes_fit_and_known_points(results):
    """Hierarchical Bayes through the blocks; Apply Aero Fit with the reference as Known Points gives the fit's own
    values (each configuration's posterior) and writes their standard deviations."""
    recipe = json.load(open(os.path.join(WORK, "fit_bayes.ntvsp.recipe.json")))
    assert all(recipe["coefficients"][c]["model"] == "bayes" for c in ("CL", "CD"))
    points = {(r["Mach"], r["AoA"], r["Coefficient"]): r["Fit"] for r in _rows("fit_bayes.ntvsp.fit_points.csv")
              if r["Case"] == "plate"}
    for r in _rows("fit_bayes_applied.ntvsp.coefficients.csv"):
        for c in ("CL", "CD"):
            assert r[c] == pytest.approx(points[(r["Mach"], r["AoA"], c)], rel=1e-6, abs=1e-9)
    sd = _rows("fit_bayes_applied.ntvsp.fit_sd.csv")
    assert all(np.isfinite(r["CL"]) and r["CL"] >= 0 for r in sd)
    assert "CL_configurations.png" in os.listdir(os.path.join(WORK, "fit_bayes_charts"))


def test_cp_max_calibration_feeds_newtonian(results):
    """Cp Max Calibration on the sphere's windward faces; Apply's factor, evaluated by nTop at the faces of a Newtonian
    run, is C0 + C1 u, u = (x - X_Min) / Length."""
    f = _rows("cp_max_applied.ntvsp.cp_max_factor.csv")[0]
    extent = dict(SPHERE_EXTENT)
    assert [f["X_Min"], f["Length"]] == pytest.approx([extent["Model.X_Min"], extent["Model.Length"]])
    assert 0.8 < f["C0"] < 1.3  # 0.9, plus the constant offset spread over Cp_max sin^2 delta
    v = np.loadtxt(os.path.join(WORK, "mesh_sphere_cp_max.ntvsp.mesh_cp_max_factor.csv"), delimiter=",")
    u = (v[:, 0] / 1000.0 - f["X_Min"]) / f["Length"]
    np.testing.assert_allclose(v[:, 3], f["C0"] + f["C1"] * u + f["C2"] * u * u, rtol=1e-6, atol=1e-9)
    assert os.path.isfile(os.path.join(WORK, "mesh_sphere_cp_max.ntvsp.coefficients.csv"))
    assert "Cp_max_factors.png" in os.listdir(os.path.join(WORK, "cp_max_charts"))


def test_cp_fit_and_apply(results):
    """Cp Fit on the sphere's exported Newtonian pressures against 0.9 x Newtonian + 0.03 (80/20 holdout): the weights
    come back, and Apply Cp Fit's loads are 0.9 x the method's (a constant Cp adds no force on a closed surface)."""
    recipe = json.load(open(os.path.join(WORK, "cp_fit.ntvsp.cp_recipe.json")))
    assert recipe["settings"]["validation"] == "holdout"
    w = {(t["method"], t["basis"]): t["weight"] for t in recipe["terms"]}
    assert w[("Newtonian", "1")] == pytest.approx(CP_WEIGHTS[0], abs=0.01)
    assert w[(None, "1")] == pytest.approx(CP_WEIGHTS[1], abs=0.005)
    held = [r for r in _rows("cp_fit.ntvsp.cp_fit_points.csv") if np.isfinite(r["Cross_Validated"])]
    assert 0.15 < len(held) / len(_rows("cp_fit.ntvsp.cp_fit_points.csv")) < 0.25
    method = {(r["Mach"], r["AoA"]): r for r in results["mesh_sphere_export"]}
    applied = _rows("cp_fit_applied.ntvsp.coefficients.csv")
    assert len(applied) == len(method)
    for r in applied:
        assert r["CA"] == pytest.approx(CP_WEIGHTS[0] * method[(r["Mach"], r["AoA"])]["CA"], rel=0.01)
    assert "cp_fit_applied.ntvsp.cp.1.csv" in results["_files"]


def test_base_drag(results):
    rows = _rows("db_base.ntvsp.database.csv")
    assert sorted({r["Mach"] for r in rows}) == list(MACHS)
    for r in rows:
        ca = BASE_AREA / (r["Mach"] ** 2 * SREF)  # Gabeaud: -Cp = 1/M^2
        assert r["CA"] == pytest.approx(ca, rel=1e-9)
        assert r["Cm"] == pytest.approx(BASE_CENTER_MM[2] * 1e-3 * ca / CREF, rel=1e-9)


def test_external_force(results):
    """The template's inlet force through External Force Contribution: CA = F / (q Sref) at the line's point."""
    import sys
    from cases import INLET_PARAMS, INLET_POINT_MM
    sys.path.insert(0, WORK)
    from inlet_tool import inlet_tool
    p = dict(INLET_PARAMS)
    q = {(r["Mach"], r["AoA"]): r["Dynamic_Pressure"] for r in _rows("flight.ntvsp.flight.csv")}
    rows = _rows("db_inlet.ntvsp.database.csv")
    assert len(rows) == len(q)
    for r in rows:
        qq = q[(r["Mach"], r["AoA"])]
        ca = inlet_tool(r["Mach"], r["AoA"], qq, p["capture_area_m2"], p["design_mach"]) / (qq * SREF)
        assert r["CA"] == pytest.approx(ca, rel=1e-9, abs=1e-15)
        assert r["Cm"] == pytest.approx(INLET_POINT_MM[2] * 1e-3 * ca / CREF, rel=1e-9, abs=1e-15)


def test_cp_max_calibration_on_loads(results):
    """Fit To Forces and Moments on the sphere's CD table (0.9 x Newtonian): the constant factor comes back."""
    from cases import SPHERE_LOADS
    r = json.load(open(os.path.join(WORK, "cp_max_loads.ntvsp.cp_max_recipe.json")))
    assert r["fit_to"] == "loads" and list(r["errors"]) == ["CD"]
    f = _rows("cp_max_loads.ntvsp.cp_max_fields.csv")[0]
    assert f["C0"] == pytest.approx(SPHERE_LOADS[1], abs=0.01)  # the model's faces against the exact sphere
    assert f["C1"] == 0.0 and f["C2"] == 0.0
