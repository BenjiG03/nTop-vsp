"""vsp_ntop.lab without nTop: inputs from a given template, ntopcl output decoding, runs read back, Equations."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from vsp_ntop import lab

TEMPLATE = {"inputs": [
    {"name": "Fin Span", "type": "real", "units": "mm", "value": 190.0, "description": "span"},
    {"name": "Case Name", "type": "text", "value": "a"},
]}
OUTPUT = [
    {"name": "Path", "type": "text", "components": [], "value": {"string": "C:/runs/a"}},
    {"name": "CD", "type": "real", "components": [], "value": {"isFinite": True, "units": {}, "val": 0.25}},
    {"name": "Tip", "type": "point", "components": [], "value": [{"isFinite": True, "val": 1.0},
                                                               {"isFinite": True, "val": 2.0},
                                                               {"isFinite": True, "val": 3.0}]},
    {"name": "Loads", "type": "list<real>", "value": None,
     "components": [{"type": "real", "components": [], "value": {"val": 1.5}},
                    {"type": "real", "components": [], "value": {"val": 2.5}}]},
    {"name": "Table", "type": "table", "components": [],
     "value": {"table": {"columns": [{"name": "Mach", "rows": ["2.0", "3.0"]}, {"name": "Tag", "rows": ["x", "y"]}]}}},
]


@pytest.fixture
def notebook(tmp_path):
    nb = tmp_path / "study.ntop"
    nb.write_bytes(b"")
    template = tmp_path / "input_template.json"
    template.write_text(json.dumps(TEMPLATE))
    return lab.Notebook(str(nb), work=str(tmp_path / "runs"), template=str(template))


def test_inputs_and_entries(notebook):
    assert notebook.inputs["Fin Span"] == lab.Input("Fin Span", "real", 190.0, "mm", "span")
    assert notebook.entries({"Fin Span": np.float64(150.0), "Case Name": "b"}) == [
        {"name": "Fin Span", "type": "real", "value": 150.0, "units": "mm"},
        {"name": "Case Name", "type": "text", "value": "b"}]
    assert notebook.entries({"Fin Span": (0.15, "m")})[0]["units"] == "m"
    with pytest.raises(KeyError, match="Fin Span"):
        notebook.entries({"Fin Spn": 1.0})


def test_decode_outputs():
    out = lab.decode_outputs(OUTPUT)
    assert out["Path"] == "C:/runs/a" and out["CD"] == 0.25 and out["Tip"] == (1.0, 2.0, 3.0)
    assert out["Loads"] == [1.5, 2.5]
    assert out["Table"]["Mach"].tolist() == [2.0, 3.0] and out["Table"]["Tag"].tolist() == ["x", "y"]


def test_run_load_and_table(notebook, tmp_path):
    base = str(tmp_path / "runs" / "case_000")
    (tmp_path / "runs").mkdir()
    with open(base + ".input.json", "w") as f:
        json.dump({"inputs": notebook.entries({"Fin Span": 150.0})}, f)
    with open(base + ".output.json", "w") as f:
        json.dump(OUTPUT, f)
    with open(base + ".log", "w") as f:
        f.write("[I]: fine\n")
    r = lab.Run.load(base)
    assert r.ok and r.inputs == {"Fin Span": 150.0}
    assert notebook._unchanged(base, notebook.entries({"Fin Span": 150.0}))
    assert not notebook._unchanged(base, notebook.entries({"Fin Span": 151.0}))
    t = lab.table([r])
    assert t.loc[0, ["run", "Fin Span", "CD", "Path", "ok"]].tolist() == ["case_000", 150.0, 0.25, "C:/runs/a", True]
    with open(base + ".log", "w") as f:
        f.write("[E]: broken\n")
    with pytest.raises(RuntimeError, match="broken"):
        lab.Run.load(base).raise_for_errors()


def test_equation(tmp_path):
    front = [[1, 1.0, "0"], [3, 0.1, "Fin_Span"], [5, 0.0, "Fin_Span*Mach"]]
    eq = lab.Equation("Fin_Span*Mach", ["Fin_Span", "Mach"], ["Fin Span", "Mach"], 1.0, 2.0, front)
    X = pd.DataFrame({"Fin Span": [1.0, 2.0], "Mach": [3.0, 4.0]})
    assert eq.predict(X) == pytest.approx([7.0, 17.0])
    assert eq.at_complexity(3).predict(X) == pytest.approx([3.0, 5.0])
    with pytest.raises(KeyError):
        eq.at_complexity(4)
    back = lab.Equation.load(eq.save(str(tmp_path / "eq.json")))
    assert back == eq
    assert str(eq.formula) == "2.0*Fin_Span*Mach + 1.0"
    assert list(eq.front_table.columns) == ["complexity", "mse", "expression"]


def test_identifiers():
    assert lab._identifiers(["Model.Length", "1x", "a b", "a_b"]) == ["Model_Length", "x_1x", "a_b", "a_b_"]


def test_imports_only_this_package():
    """lab needs neither the notebook tooling (implicit_io) nor anything outside vsp_ntop's dependencies."""
    import subprocess
    import sys
    code = ("import sys, vsp_ntop.lab; bad = [m for m in sys.modules if m.split('.')[0] in "
            "('implicit_io', 'ntopfile', 'ntop_codec', 'build', 'pysr', 'sympy')]; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={
        k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"})
    assert out.stdout.strip() == "[]", out.stdout + out.stderr
