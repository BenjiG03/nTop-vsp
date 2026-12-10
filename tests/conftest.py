"""End-to-end tests: run the prebuilt notebook e2e.ntop (nTop_vsp blocks on bodies with analytic answers) with
ntopcl once per session, and read the coefficient tables the blocks write.

    python -m pytest tests            (about 2 minutes)
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from cases import *  # noqa: E402,F401,F403
from analytic import plate_reference, sphere_cp_reference, sphere_loads_reference  # noqa: E402
from cases import (ALPHAS, CASES, CP_TABLE, CP_WEIGHTS, SPHERE_LOADS, DIAMOND_MODEL, FAKE_JUMP, FIT_GRID, FIT_TABLE, FIT_WEIGHTS, INLET_TOOL,  # noqa: E402
                   MACHS, MODEL, PLATE, SPHERE_MODEL, SPHERE_R, SREF, model_script)
from vsp_ntop.ntopcl import NTOPCL, run_notebook  # noqa: E402

ROOT = os.path.dirname(HERE)
NOTEBOOK = os.path.join(HERE, "e2e.ntop")
WORK = os.path.join(ROOT, "runs", "tests").replace("\\", "/")
VSP = os.environ.get("VSP_PATH") or os.path.join(ROOT, "OpenVSP-3.56.0-win64")


def run():
    """Run the notebook on WORK."""
    env = dict(os.environ)
    env.setdefault("NTOP_PYTHON_PATH", sys.executable)
    env.setdefault("VSP_PATH", VSP)
    inputs = [{"name": "Working Directory", "type": "file_path", "value": WORK}]
    return run_notebook(NOTEBOOK, inputs, os.path.join(WORK, "e2e"), env=env)[0]


def _read(path):
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _clean():
    os.makedirs(WORK, exist_ok=True)
    for f in os.listdir(WORK):
        p = os.path.join(WORK, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)


@pytest.fixture(scope="session")
def results():
    """Case name -> rows of its coefficient table (dicts keyed by column), ``db_<case>`` -> rows of the Aero Database
    of that case alone, plus ``_files`` (the run folder's files) and ``_log``."""
    if not os.path.isfile(NTOPCL):
        pytest.skip(f"ntopcl not found at {NTOPCL}")
    _clean()
    with open(os.path.join(WORK, "fake.ntvsp.cp_jump.1.csv"), "w") as f:
        f.writelines(",".join(repr(v) for v in row) + "\n" for row in FAKE_JUMP)
    plate_reference(os.path.join(WORK, FIT_TABLE), FIT_WEIGHTS, FIT_GRID, PLATE[0] * PLATE[1] / SREF,
                    PLATE[1] * PLATE[2] / SREF)
    sphere_cp_reference(os.path.join(WORK, CP_TABLE), CP_WEIGHTS, SPHERE_R, MACHS, ALPHAS)
    sphere_loads_reference(os.path.join(WORK, SPHERE_LOADS[0]), SPHERE_LOADS[1], SPHERE_R, SREF, MACHS, ALPHAS)
    shutil.copy(os.path.join(ROOT, "examples", "external_force_template.py"), os.path.join(WORK, INLET_TOOL))
    script = os.path.join(WORK, "models.vspscript")
    with open(script, "w") as f:
        f.write(model_script(WORK))
    subprocess.run([os.path.join(VSP, "vspscript.exe"), "-script", script], cwd=WORK, capture_output=True, timeout=300)
    for model in (MODEL, SPHERE_MODEL, DIAMOND_MODEL):
        if not os.path.isfile(os.path.join(WORK, model)):
            pytest.fail(f"OpenVSP ({VSP}) did not write {model}")
    log = run()
    if "Could not login" in log:
        pytest.skip("ntopcl could not log in: sign in to the nTop app first")
    tables = {}
    for name, kind, *_ in CASES:
        for key, path in ((name, (f"flight_{name}" if kind == "si" else name) + ".ntvsp.coefficients.csv"),
                          ("db_" + name, f"db_{name}.ntvsp.database.csv")):
            if os.path.exists(os.path.join(WORK, path)):
                tables[key] = _read(os.path.join(WORK, path))
    tables["_files"] = set(os.listdir(WORK))
    res = os.path.join(WORK, "e2e.output.json")
    tables["_json"] = json.load(open(res)) if os.path.exists(res) else None
    tables["_log"] = log
    return tables


@pytest.fixture
def table(results, request):
    """The rows of one case (``@pytest.mark.parametrize('table', [...], indirect=True)``)."""
    name = request.param
    if name not in results:
        errs = "\n".join(l for l in results["_log"].splitlines() if "[E]" in l)[:2000]
        pytest.fail(f"{name}: no coefficient table written. ntopcl errors:\n{errs}")
    return results[name]
