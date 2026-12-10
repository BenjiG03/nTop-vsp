"""Drive nTop notebooks (ntopcl) and PySR from Python: try new parameters in nTop, fit equations to your own data.

    from vsp_ntop import lab

    nb = lab.Notebook("study.ntop", work="runs/lab")     # any notebook with inputs
    nb.inputs                                            # its inputs: name -> Input (type, units, default)
    run = nb.run({"Fin Span": 190.0, "Case Name": "a"})  # numbers in the input's own units, or (value, "units")
    run.outputs["Results"]                               # the notebook's outputs as Python values
    runs = nb.sweep([{"Fin Span": s} for s in (150.0, 190.0, 230.0)])
    df = lab.table(runs)                                 # one row per run: inputs, scalar outputs, ok, seconds

    eq = lab.fit_equation(df[["Fin Span"]], df["CD"], max_complexity=12)
    eq.formula, eq.front                                 # sympy formula of y; the Pareto front (complexity, MSE)
    eq.predict(df), eq.at_complexity(5), eq.save("cd.json"), lab.Equation.load("cd.json")

Notebook inputs are read from ntopcl's template (``ntopcl -t``), which runs the notebook once with its defaults; pass
``template=`` (an ``input_template.json``) to skip that. Runs go to ``<work>/<name>.{input.json,output.json,log}``
at low priority with ntopcl.py's thread and memory caps. ntopcl needs a signed-in nTop app.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import ntopcl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- nTop notebooks through ntopcl

@dataclass(frozen=True)
class Input:
    """A notebook input as ntopcl's template lists it; ``value`` is the notebook's default."""

    name: str
    type: str
    value: object = None
    units: str | None = None
    description: str = ""


@dataclass
class Run:
    """One ntopcl run: the input values given (in the units sent), the decoded outputs, the log and its files."""

    name: str
    base: str
    inputs: dict
    outputs: dict
    log: str
    seconds: float = 0.0
    errors: list = field(default_factory=list)

    @property
    def ok(self):
        """Outputs were written and the log has no errors."""
        return bool(self.outputs) and not self.errors

    def raise_for_errors(self):
        if not self.ok:
            raise RuntimeError(f"ntopcl run {self.name} failed ({self.base}.log):\n" +
                               "\n".join(self.errors[:20] or ["no outputs written"]))
        return self

    @classmethod
    def load(cls, base):
        """A finished run from its files (``<base>.input.json``, ``.output.json``, ``.log``)."""
        given = _read_json(base + ".input.json") or {}
        out = _read_json(base + ".output.json") or []
        log = open(base + ".log", encoding="utf-8", errors="replace").read() if os.path.isfile(base + ".log") else ""
        inputs = {i["name"]: i["value"] for i in given.get("inputs", [])}
        return cls(os.path.basename(base), base, inputs, decode_outputs(out), log, errors=_errors(log))


class Notebook:
    """An nTop notebook run headlessly with ntopcl.

    Args:
        path: the ``.ntop`` file.
        work: folder for run files (default ``ntopcl_runs/<notebook name>`` under the current folder).
        template: an ``input_template.json`` for the inputs; default: ``ntopcl -t`` once, cached in ``work``.
        env: environment for ntopcl and the notebook's Run Command blocks. Default: this process's, with
            NTOP_PYTHON_PATH set to this Python and VSP_PATH to the repo's OpenVSP when they are unset.
        timeout: seconds before a run is stopped.
    """

    def __init__(self, path, work=None, template=None, env=None, timeout=3600):
        self.path = os.path.abspath(path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(self.path)
        stem = os.path.splitext(os.path.basename(self.path))[0]
        self.work = os.path.abspath(work or os.path.join("ntopcl_runs", stem))
        self.env = env if env is not None else default_env()
        self.timeout = timeout
        self._template = template
        self._inputs = None

    def __repr__(self):
        return f"Notebook({self.path!r}, work={self.work!r})"

    @property
    def inputs(self):
        """name -> Input, from the template."""
        if self._inputs is None:
            path = self._template or self._make_template()
            self._inputs = {i["name"]: Input(i["name"], i["type"], i.get("value"), i.get("units"),
                                             i.get("description", "")) for i in _read_json(path)["inputs"]}
        return self._inputs

    def entries(self, values):
        """ntopcl ``-j`` entries for ``values`` (name -> value, or (value, units) to give other units)."""
        out = []
        for name, value in (values or {}).items():
            spec = self.inputs.get(name)
            if spec is None:
                near = difflib.get_close_matches(name, list(self.inputs), 3)
                raise KeyError(f"{self.path} has no input {name!r}"
                               + (f"; did you mean {', '.join(map(repr, near))}?" if near else
                                  f"; inputs: {', '.join(self.inputs)}"))
            units = spec.units
            if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], str):
                value, units = value
            if isinstance(value, np.generic):
                value = value.item()
            entry = {"name": name, "type": spec.type, "value": value}
            if units is not None:
                entry["units"] = units
            out.append(entry)
        return out

    def run(self, values=None, name="run", reuse=False):
        """Run once with ``values`` (others keep their defaults); files under ``<work>/<name>``. ``reuse``: return
        the earlier run of that name instead when it had the same inputs and the notebook has not changed since."""
        os.makedirs(self.work, exist_ok=True)
        base = os.path.join(self.work, name)
        entries = self.entries(values)
        if reuse and self._unchanged(base, entries):
            return Run.load(base)
        log, seconds = ntopcl.run_notebook(self.path, entries, base, env=self.env, timeout=self.timeout)
        _check_login(log)
        out = _read_json(base + ".output.json") or []
        return Run(name, base, {e["name"]: e["value"] for e in entries}, decode_outputs(out), log, seconds,
                   _errors(log))

    def sweep(self, cases, prefix="case", reuse=False, stop_on_error=False):
        """Run each of ``cases`` (dicts of values) in turn, as ``<prefix>_000``, ...; returns the Runs."""
        runs = []
        for i, values in enumerate(cases):
            r = self.run(values, f"{prefix}_{i:03d}", reuse=reuse)
            print(f"{r.name}: {r.seconds:.0f} s, {'ok' if r.ok else 'FAILED'}", flush=True)
            runs.append(r)
            if stop_on_error and not r.ok:
                r.raise_for_errors()
        return runs

    def _make_template(self):
        folder = os.path.join(self.work, "template")
        path = os.path.join(folder, "input_template.json")
        if os.path.isfile(path) and os.path.getmtime(path) > os.path.getmtime(self.path):
            return path
        os.makedirs(folder, exist_ok=True)
        log, _ = ntopcl.run_notebook(self.path, [], os.path.join(folder, "template"), env=self.env,
                                     timeout=self.timeout, args=("-t",), cwd=folder)
        _check_login(log)
        if not os.path.isfile(path):
            raise RuntimeError(f"ntopcl -t wrote no input template for {self.path}; see {folder}/template.log")
        return path

    def _unchanged(self, base, entries):
        given = _read_json(base + ".input.json")
        out = base + ".output.json"
        return (given is not None and given.get("inputs") == entries and os.path.isfile(out)
                and os.path.getmtime(out) > os.path.getmtime(self.path))


def table(runs):
    """DataFrame with one row per run: its name, the inputs given, its scalar outputs, ok and seconds."""
    rows = []
    for r in runs:
        row = {"run": r.name}
        row.update(r.inputs)
        row.update({k: v for k, v in r.outputs.items() if isinstance(v, (int, float, str, bool))})
        row.update(ok=r.ok, seconds=r.seconds)
        rows.append(row)
    return pd.DataFrame(rows)


def decode_outputs(items):
    """ntopcl's output JSON (a list of named values) as name -> Python value."""
    return {i.get("name", f"output_{k}"): decode(i) for k, i in enumerate(items)}


def decode(node):
    """One ntopcl value: text -> str, real/integer -> number, point/vector -> tuple, list/group -> list,
    table -> DataFrame; anything else (bodies, meshes) as ntopcl gives it."""
    comps = node.get("components") or []
    if comps:
        return [decode(c) for c in comps]
    v = node.get("value")
    if isinstance(v, dict):
        if "string" in v:
            return v["string"]
        if "val" in v:
            return v["val"]
        if "table" in v:
            return pd.DataFrame({c["name"]: _numbers(c["rows"]) for c in v["table"].get("columns", [])})
    if isinstance(v, list) and v and all(isinstance(x, dict) and "val" in x for x in v):
        return tuple(x["val"] for x in v)
    return v


def _numbers(rows):
    try:
        return [float(r) for r in rows]
    except (TypeError, ValueError):
        return rows


def default_env():
    env = dict(os.environ)
    env.setdefault("NTOP_PYTHON_PATH", sys.executable)
    vsp = os.path.join(ROOT, "OpenVSP-3.56.0-win64")
    if os.path.isdir(vsp):
        env.setdefault("VSP_PATH", vsp)
    return env


def _read_json(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _errors(log):
    return [line.strip() for line in log.splitlines() if "[E]" in line]


def _check_login(log):
    if "Could not login" in log:
        raise RuntimeError("ntopcl could not log in: sign in to the nTop app, then run again")


# --- PySR equations

@dataclass
class Equation:
    """y = offset + scale * expression(variables): a PySR equation on standardized y.

    ``variables`` are the identifiers in ``expression``; ``columns`` the data columns they stand for. ``front``
    rows are [complexity, mean squared error in y's units, expression]."""

    expression: str
    variables: list
    columns: list
    offset: float = 0.0
    scale: float = 1.0
    front: list = field(default_factory=list)

    def predict(self, X):
        """y at ``X`` (DataFrame or name -> array, by column name)."""
        import sympy
        syms = [sympy.Symbol(v) for v in self.variables]
        f = sympy.lambdify(syms, sympy.sympify(self.expression, locals=dict(zip(self.variables, syms))), "numpy")
        cols = [np.asarray(X[c], float) for c in self.columns]
        n = len(cols[0]) if cols else len(X)
        with np.errstate(all="ignore"):
            v = np.broadcast_to(np.asarray(f(*cols), float), (n,))
        return self.offset + self.scale * v

    @property
    def formula(self):
        """sympy expression of y in ``variables``."""
        import sympy
        syms = {v: sympy.Symbol(v) for v in self.variables}
        return sympy.simplify(self.offset + self.scale * sympy.sympify(self.expression, locals=syms))

    def at_complexity(self, complexity):
        """The front's equation of that complexity, with this one's scaling."""
        for c, _, e in self.front:
            if c == complexity:
                return Equation(e, self.variables, self.columns, self.offset, self.scale, self.front)
        raise KeyError(f"no equation of complexity {complexity}; the front has {[c for c, _, _ in self.front]}")

    @property
    def front_table(self):
        return pd.DataFrame(self.front, columns=["complexity", "mse", "expression"])

    def __str__(self):
        return f"y = {self.offset:.6g} + {self.scale:.6g} * ({self.expression})"

    def to_dict(self):
        return {"equation": self.expression, "variables": list(self.variables), "columns": list(self.columns),
                "offset": self.offset, "scale": self.scale, "front": self.front}

    @classmethod
    def from_dict(cls, d):
        return cls(d["equation"], list(d["variables"]), list(d.get("columns", d["variables"])), float(d["offset"]),
                   float(d["scale"]), [list(r) for r in d.get("front", [])])

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1)
        return path

    @classmethod
    def load(cls, path):
        return cls.from_dict(_read_json(path))


PYSR_DEFAULTS = dict(binary_operators=["+", "-", "*", "/"], populations=8, population_size=40,
                     model_selection="best", progress=False, verbosity=0, parallelism="serial")


def fit_equation(X, y, max_complexity=20, iterations=40, seed=0, weights=None, **options):
    """A PySR equation for ``y`` over the columns of ``X`` (DataFrame, or name -> array).

    y is standardized for the search (the Equation undoes it). Serial and seeded, so reruns give the same equation.
    ``options`` go to PySRRegressor over PYSR_DEFAULTS, e.g. ``unary_operators=["sin", "exp"]``,
    ``parallelism="multithreading"`` (faster, not repeatable)."""
    try:
        from pysr import PySRRegressor
    except ImportError:
        raise ImportError("PySR is not installed in this Python: pip install pysr") from None
    X = pd.DataFrame(X)
    columns = [str(c) for c in X.columns]
    variables = _identifiers(columns)
    y = np.asarray(y, float)
    offset, scale = float(np.mean(y)), float(np.std(y)) or 1.0
    opts = {**PYSR_DEFAULTS, "maxsize": int(max_complexity), "niterations": int(iterations), "random_state": seed,
            **options}
    opts.setdefault("deterministic", opts["parallelism"] == "serial")
    out = tempfile.mkdtemp(prefix="ntvsp_pysr_")
    try:
        r = PySRRegressor(output_directory=out, **opts)
        r.fit(X.to_numpy(float), (y - offset) / scale, variable_names=variables,
              **({} if weights is None else {"weights": np.asarray(weights, float)}))
        eqs = r.equations_
        front = [[int(c), float(l) * scale * scale, str(e)]
                 for c, l, e in zip(eqs["complexity"], eqs["loss"], eqs["sympy_format"])]
        return Equation(str(r.sympy()), variables, columns, offset, scale, front)
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _identifiers(names):
    """Valid, distinct Python identifiers for column names (others become _)."""
    out = []
    for n in names:
        v = re.sub(r"\W", "_", n)
        v = "x_" + v if not v or v[0].isdigit() else v
        while v in out:
            v += "_"
        out.append(v)
    return out
