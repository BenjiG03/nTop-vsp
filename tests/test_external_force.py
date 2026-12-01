"""External Force Contribution's driver with the example template (no nTop)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

from test_aero_fit import REF, flight, settings
from vsp_ntop import run_database, run_external_force as ef
from vsp_ntop.common import DriverError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = os.path.join(ROOT, "examples", "external_force_template.py")
sys.path.insert(0, os.path.dirname(TEMPLATE))
import external_force_template as tpl  # noqa: E402

PARAMS = {"capture_area_m2": 0.002, "design_mach": 3.0}
POINT = (0.25, 0.0, -0.015)  # m


def run(work, frame, direction=(1.0, 0.0, 0.0), tool=TEMPLATE + ":force"):
    fl = flight(work, "fl", machs=(1.5, 2.0, 4.0), alphas=(0.0, 5.0, 10.0), betas=(0.0, 3.0))
    run_external_force = [("work_dir", work), ("case", "inlet"), ("flight", fl), ("tool", tool),
                          ("param_names", ";".join(PARAMS)), ("param_values", ";".join(map(str, PARAMS.values()))),
                          ("frame", frame)] + [(f"point_{c}", v) for c, v in zip("xyz", POINT)] + \
        [(f"dir_{c}", v) for c, v in zip("xyz", direction)]
    ef.main(settings(os.path.join(work, "ef.txt"), run_external_force))
    run_database.main(settings(os.path.join(work, "db.txt"), [
        ("work_dir", work), ("case", "db"), ("flight", fl), ("contribution.kind", "coefficients"),
        ("contribution.name", "Inlet"), ("contribution.results", os.path.join(work, "inlet"))]))
    return run_database.read_table(os.path.join(work, "db.ntvsp.database.csv")), run_database.Flight(fl)


def expected_force(rows, fl):
    """The template's force over q Sref at each database row."""
    q = {(c["Mach"], c["AoA"], c["Beta"]): c["Dynamic_Pressure"] for c in fl.conditions}
    keys = [(r["Mach"], r["AoA"], r["Beta"]) for r in rows]
    return np.array([tpl.inlet_tool(m, a, q[(m, a, b)], PARAMS["capture_area_m2"], PARAMS["design_mach"])
                     / (q[(m, a, b)] * REF[0]) for m, a, b in keys])


def test_body_frame_line_of_action(tmp_path):
    rows, fl = run(str(tmp_path), "body")
    ca = expected_force(rows, fl)
    assert ca.max() > 0
    for r, c in zip(rows, ca):
        assert r["CA"] == pytest.approx(c, rel=1e-9, abs=1e-15) and r["CN"] == pytest.approx(0.0, abs=1e-15)
        assert r["Cm"] == pytest.approx(POINT[2] * c / REF[2], rel=1e-9, abs=1e-15)  # (r x F)_y = dz Fx


def test_freestream_frame_is_drag(tmp_path):
    rows, fl = run(str(tmp_path), "freestream", direction=(0.0, 0.0, 1.0))
    for r, c in zip(rows, expected_force(rows, fl)):
        assert r["CD"] == pytest.approx(c, rel=1e-9, abs=1e-15)
        assert r["CL"] == pytest.approx(0.0, abs=1e-12) and r["CY"] == pytest.approx(0.0, abs=1e-12)


def test_tool_specs_and_errors(tmp_path):
    assert ef.load_tool(TEMPLATE + ":force").__name__ == ef.load_tool(TEMPLATE).__name__ == "force"
    assert ef.load_tool("external_force_template:inlet_tool") is tpl.inlet_tool
    with pytest.raises(DriverError, match="has no function nope"):
        ef.load_tool(TEMPLATE + ":nope")
    bad = tmp_path / "bad.py"
    bad.write_text("def force(flight, params):\n    return [1.0, 2.0]\n")
    with pytest.raises(DriverError, match="returned 2 values for 18"):
        run(str(tmp_path), "body", tool=str(bad))
