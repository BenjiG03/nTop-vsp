"""Aero Fit on synthetic data: four finned bodies (A, B, C to train, D held out), five methods each, and "CFD" tables
made from a known recipe of those methods plus an unmodelled term and noise.

    sh build/py.sh validation/aero_fit/study.py            (truth run, synthesis, example notebook run, report)

1. Truth notebook: every method on the CFD grid -> runs/aero_fit/cfd_<X>.ntvsp.database.csv.
2. Synthesis: examples/aero_fit/<X>_cfd.csv (own column names, Cm about the nose tip).
3. examples/Aero Fit.ntop: the workflow on the user's grid: Reference Aero Table, Aero Fit Case (A, B, C), Aero Fit,
   Apply Aero Fit on D.
4. REPORT.md: recovered terms against the truth; D's error by the recipe and by the plain sum.
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "build"), ROOT]

import aero_blocks as a  # noqa: E402
import buildup_blocks as bb  # noqa: E402
import drag_blocks as d  # noqa: E402
import fit_blocks as fb  # noqa: E402
import model_blocks as mb  # noqa: E402
from ntopfile import Graph, InputSpec, ModelInput, save_host  # noqa: E402
from vsp_ntop.ntopcl import run_notebook  # noqa: E402

LENGTH, AREA, ANGLE = {"length": 1}, {"length": 2}, {"angle": 1}
DEG = math.radians(1.0)
RUNS = os.path.join(ROOT, "runs", "aero_fit").replace("\\", "/")
EXAMPLES = os.path.join(ROOT, "examples")
TABLES = os.path.join(EXAMPLES, "aero_fit").replace("\\", "/")
NOTEBOOK = os.path.join(EXAMPLES, "Aero Fit.ntop")
TRUTH_NOTEBOOK = os.path.join(RUNS, "truth.ntop")

R = 0.010  # body radius (m)
BODY = 0.10  # cylinder length (m)
THICK = 0.0015  # fin thickness (m)
FIN_AXES = ((0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0))
CONFIGS = {"A": (12.0, 0.020, 0.030), "B": (15.0, 0.026, 0.024), "C": (10.0, 0.015, 0.036), "D": (13.0, 0.022, 0.028)}
TRAIN = ("A", "B", "C")
CFD_GRID = ((1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0), tuple(range(-2, 18, 2)))
USER_GRID = ((2.0, 3.0, 4.5), (0.0, 3.0, 6.0, 9.0, 12.0, 15.0))
METHODS = ("Body_Cone", "Body_Slender", "Fin_Wedge", "Fin_Newtonian", "Base")
# The synthetic truth: coefficient -> (method or None, basis, weight)
TRUTH = {
    "CL": [("Fin_Wedge", "1", 0.70), ("Fin_Wedge", "Mach", 0.06), ("Body_Slender", "1", 1.10), ("Body_Cone", "1", 0.25)],
    "CD": [("Fin_Wedge", "1", 1.0), ("Body_Cone", "1", 0.95), ("Base", "1", 0.9), (None, "1", 0.12)],
    "Cm": [("Fin_Wedge", "1", 0.70), ("Fin_Wedge", "Mach", 0.06), ("Body_Slender", "1", 1.10), ("Body_Cone", "1", 0.25)],
}
UNMODELLED_CL = 0.03  # x sin(2 alpha): a lift no method has
NOISE = 0.005  # of each coefficient's RMS
COLUMNS = {"Mach": "MACH", "AoA": "ALPHA", "CL": "CLIFT", "CD": "CDRAG", "Cm": "CMNOSE"}
FIT = {"basis": ("Constant", "Alpha", "Mach"), "regression": 3, "coefficients": ("CL", "CD", "Cm")}


def dims(name):
    nose_deg, span, chord = CONFIGS[name]
    nose = R / math.tan(math.radians(nose_deg))
    length = nose + BODY
    return nose, length, span, chord


def reference(name):
    """Sref (body section), bref = cref (diameter), moment point at 60% length."""
    _, length, _, _ = dims(name)
    return math.pi * R * R, 2 * R, 2 * R, (0.6 * length, 0.0, 0.0)


# --- notebook pieces

class Builder:
    def __init__(self):
        self.g = Graph()
        self.blocks = {k: f() for k, f in (
            ("flight", a.flight_block), ("li", a.local_inclination_model_block),
            ("fuselage", mb.fuselage_block), ("wing", mb.wing_block), ("model", mb.model_block),
            ("lift", d.body_lift_block),
            ("contribution", bb.coefficients_contribution_block), ("base", fb.base_drag_block),
            ("database", bb.database_block), ("reference", fb.reference_block), ("case", fb.fit_case_block),
            ("fit", fb.fit_block), ("apply", fb.apply_block))}

    def call(self, key, given, name):
        g, block = self.g, self.blocks[key]
        inputs = []
        for spec in block.inputs:
            v = given.get(spec.name, spec.default)
            inputs.append(v(g) if callable(v) else v)
        return g.block(block.signature, block.output_type, inputs, name)

    def lst(self, typ, items):
        return self.g.block(f"core.list<{typ}>", f"list<{typ}>", items, top=False)

    def text(self, s):
        return self.g.text(s)

    def union(self, items, name):
        return self.g.block("boolean_union<blend_enum,real_field,list<implicit>>[5.44.0]", "implicit",
                            [self.g.enum("blend_enum", 0), self.g.real(0.0, LENGTH), self.lst("implicit", items)], name,
                            top=False)

    def geometry(self, name):
        """(fuselage, [fins]) implicits: cone nose + cylinder, four plate fins at the tail along FIN_AXES (root 1 mm
        into the body)."""
        g = self.g
        nose, length, span, chord = dims(name)
        mm = 1000.0
        cone = g.block("cone<point,point,real,real>", "cone", [g.point(0, 0, 0), g.point(nose * mm, 0, 0),
                                                                g.real(0.0, LENGTH), g.real(R, LENGTH)], top=False)
        tube = g.block("cone<point,point,real,real>", "cone", [g.point(nose * mm, 0, 0), g.point(length * mm, 0, 0),
                                                                g.real(R, LENGTH), g.real(R, LENGTH)], top=False)
        fus = self.union([cone, tube], f"{name} Fuselage")
        reach = span + 0.001
        mid = (R - 0.001 + reach / 2) * mm
        xc = (length - chord / 2) * mm
        fins = []
        for _, sy, sz in FIN_AXES:
            size = (chord, reach, THICK) if sy else (chord, THICK, reach)
            fins.append(g.block("box<point,real,real,real>", "box", [g.point(xc, sy * mid, sz * mid)]
                                + [g.real(v, LENGTH) for v in size], top=False))
        return fus, fins

    def flight(self, name, grid, wd, tag):
        g = self.g
        s, b, c, p = reference(name)
        return self.call("flight", {
            "Mach": self.lst("real", [g.real(m) for m in grid[0]]),
            "Altitude": self.lst("real", [g.real(0.0, LENGTH)]),
            "Angle of Attack": self.lst("real", [g.real(x * DEG, ANGLE) for x in grid[1]]),
            "Sideslip": self.lst("real", [g.real(0.0, ANGLE)]),
            "Reference Area": g.real(s, AREA), "Reference Span": g.real(b, LENGTH),
            "Reference Chord": g.real(c, LENGTH), "Moment Reference Point": g.point(*(v * 1000.0 for v in p)),
            "Working Directory": wd, "Case Name": self.text(f"{tag}_{name}_flight")}, f"{name} {tag} flight")

    def methods(self, name, fl, wd, tag, shapes):
        """The five contributions of one configuration on flight condition ``fl``."""
        g = self.g
        fus, fins, model = shapes
        run = lambda m: {"Working Directory": wd, "Case Name": self.text(f"{tag}_{name}_{m}")}  # noqa: E731
        part = lambda i: lambda g: g.choice(list(a.MESH_COMPONENTS), i)  # noqa: E731  (1 wings, 2 bodies)
        law = lambda i: lambda g: g.choice(list(a.LI_METHODS), i)  # noqa: E731  (0 Newtonian, 1 wedge, 2 cone)
        cone = self.call("li", {"OpenVSP Model": model, "Components": part(2), "Body": fus, "Flight Condition": fl,
                                "Method": law(2), **run("cone")},
                         f"{name} {tag} tangent cone")
        on_fins = {"OpenVSP Model": model, "Components": part(1), "Body": fins, "Flight Condition": fl}
        wedge = self.call("li", {**on_fins, "Method": law(1), **run("wedge")}, f"{name} {tag} tangent wedge")
        newton = self.call("li", {**on_fins, "Method": law(0), **run("newtonian")}, f"{name} {tag} Newtonian")
        lift = self.call("lift", {"OpenVSP Model": model, "Flight Condition": fl, **run("slender")},
                         f"{name} {tag} slender body")
        _, length, _, _ = dims(name)
        out = [self.call("contribution", {"Results": r, "Name": self.text(m)}, f"{name} {tag} {m}")
               for r, m in ((cone, "Body_Cone"), (lift, "Body_Slender"), (wedge, "Fin_Wedge"), (newton, "Fin_Newtonian"))]
        out.append(self.call("base", {"Flight Condition": fl, "Base Area": g.real(math.pi * R * R, AREA),
                                      "Base Center": g.point(length * 1000.0, 0, 0), "Name": self.text("Base"),
                                      **run("base")}, f"{name} {tag} Base"))
        return out

    def shapes(self, name, wd):
        fus, fins = self.geometry(name)
        component = self.call("fuselage", {"Bodies": self.lst("implicit", [fus]), "Names": self.lst("text", [self.text(
            "Body")]), "Working Directory": wd, "Case Name": self.text(f"{name}_fuselage")}, f"{name} OpenVSP Fuselage")
        g = self.g
        wing = self.call("wing", {  # box sections kept blunt; fine chordwise points at the ends keep the flat LE
            "Bodies": self.lst("implicit", fins), "Names": self.lst("text", [self.text("Fin")]),
            "Set": lambda g: g.choice(list(mb.SETS), 2),
            "Span Axes": self.lst("vector", [g.vector(*v) for v in FIN_AXES]),
            "Symmetry": lambda g: g.choice(list(mb.SYMMETRY), 0),
            "Trailing Edge": lambda g: g.choice(["Sharp", "As sliced"], 1),
            "Tess W": g.integer(65), "LE Clustering": g.real(0.1), "TE Clustering": g.real(0.1),
            "Working Directory": wd, "Case Name": self.text(f"{name}_fins")}, f"{name} OpenVSP Fins")
        model = self.call("model", {"Components": self.lst("text", [component, wing]), "Working Directory": wd,
                                    "Case Name": self.text(f"{name}_model")}, f"{name} OpenVSP Model")
        return fus, self.union(fins, f"{name} Fins"), model

    def save(self, path, outputs, inputs):
        out = self.g.block("core.group<any>", "group", outputs, "Results")
        save_host(self.g, list(self.blocks.values()), path, output=out, output_type="group", name="Aero Fit",
                  inputs=inputs)


WORK_INPUT = InputSpec("Working Directory", "file_path", "Folder for the run files.",
                       default=lambda g: g.file_path(RUNS))
TABLES_INPUT = InputSpec("Reference Folder", "file_path", "Folder holding the reference tables <X>_cfd.csv.",
                         default=lambda g: g.file_path(TABLES))


def truth_notebook():
    b = Builder()
    wd = b.g.block("core.var<file_path>", "file_path", [ModelInput(0)], "Working Directory")
    outs = []
    for name in CONFIGS:
        shapes = b.shapes(name, wd)
        fl = b.flight(name, CFD_GRID, wd, "cfd")
        outs.append(b.call("database", {"Flight Condition": fl, "Contributions": b.lst("text", b.methods(
            name, fl, wd, "cfd", shapes)), "Working Directory": wd, "Case Name": b.text(f"cfd_{name}")},
            f"{name} CFD-grid database"))
    os.makedirs(RUNS, exist_ok=True)
    b.save(TRUTH_NOTEBOOK, outs, (WORK_INPUT,))


def example_notebook():
    b = Builder()
    g = b.g
    g.comment("# Aero Fit on synthetic data\nFour finned bodies. A, B and C train a recipe against their reference "
              "tables (`examples/aero_fit/<X>_cfd.csv`, made by `validation/aero_fit/study.py` from a known recipe "
              "of these methods plus an unmodelled lift and noise; Cm about the nose tip). D is held out: the recipe "
              "is applied to its methods.\n\nMethods (contribution Names are the recipe's): Body_Cone (Tangent "
              "Wedge on Mesh, tangent cone, the model's bodies), Body_Slender (Body Lift), Fin_Wedge (Tangent Wedge on "
              "Mesh, the model's wings), Fin_Newtonian (Modified Newtonian on Mesh, wings), Base (Base Drag Contribution, Fleeman).")
    wd = g.block("core.var<file_path>", "file_path", [ModelInput(0)], "Working Directory")
    tables = g.block("core.var<file_path>", "file_path", [ModelInput(1)], "Reference Folder")
    cases, held = [], None
    for name in CONFIGS:
        g.comment(f"**{name}.**")
        shapes = b.shapes(name, wd)
        fl = b.flight(name, USER_GRID, wd, "user")
        methods = b.lst("text", b.methods(name, fl, wd, "user", shapes))
        if name not in TRAIN:
            held = (fl, methods)
            continue
        s, bref, c, _ = reference(name)
        ref = b.call("reference", {
            "Table File": g.concat([tables, g.text(f"/{name}_cfd.csv")]),
            "Aliases": b.lst("text", [g.text(f"{k} = {v}") for k, v in COLUMNS.items()]),
            "Reference Area": g.real(s, AREA), "Reference Span": g.real(bref, LENGTH), "Reference Chord": g.real(c, LENGTH),
            "Moment Reference Point": g.point(0, 0, 0), "Working Directory": wd,
            "Case Name": b.text(f"{name}_reference")}, f"{name} Reference")
        cases.append(b.call("case", {"Name": b.text(name), "Reference": ref, "Flight Condition": fl,
                                     "Contributions": methods}, f"{name} Fit Case"))
    g.comment("**Fit**: CL, CD, Cm; basis constant, alpha, Mach; offset terms; forward stepwise, leaving one "
              "configuration out. Charts: `<Working Directory>/aero_fit_charts`.")
    on = lambda g: g.choice(list(fb.ON_OFF), 1)  # noqa: E731
    fit = b.call("fit", {"Cases": b.lst("text", cases),
                         "Coefficients": b.lst("text", [g.text(c) for c in FIT["coefficients"]]),
                         **{n: on for n in FIT["basis"]}, "Offset Terms": on,
                         "Regression": lambda g: g.choice(list(fb.REGRESSIONS), FIT["regression"]),
                         "Working Directory": wd, "Case Name": b.text("aero_fit")}, "Aero Fit")
    g.comment("**D** by the recipe, then as a contribution to its aero database.")
    applied = b.call("apply", {"Recipe": fit, "Flight Condition": held[0], "Contributions": held[1],
                               "Working Directory": wd, "Case Name": b.text("D_recipe")}, "Apply Aero Fit to D")
    db = b.call("database", {"Flight Condition": held[0], "Contributions": b.lst("text", [b.call(
        "contribution", {"Results": applied, "Name": b.text("Recipe")}, "D recipe contribution")]),
        "Working Directory": wd, "Case Name": b.text("D_database")}, "D Aero Database")
    methods_db = b.call("database", {"Flight Condition": held[0], "Contributions": held[1], "Working Directory": wd,
                                     "Case Name": b.text("D_methods")}, "D methods (sum)")
    b.save(NOTEBOOK, [fit, db, methods_db], (WORK_INPUT, TABLES_INPUT))


# --- synthesis and report (numpy)

def read(path):
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def truth_of(rows, j):
    """The truth recipe's coefficient ``j`` (CL, CD or Cm) on database rows, about the moment point."""
    out = np.zeros(len(rows))
    for m, b, w in TRUTH[j]:
        for i, r in enumerate(rows):
            basis = {"1": 1.0, "alpha": r["AoA"], "Mach": r["Mach"]}[b]
            out[i] += w * basis * (1.0 if m is None else r[f"{j}_{m}"])
    if j == "CL":
        out += UNMODELLED_CL * np.sin(2 * np.radians([r["AoA"] for r in rows]))
    return out


def synthesize():
    os.makedirs(TABLES, exist_ok=True)
    rng = np.random.default_rng(7)
    for name in CONFIGS:
        rows = read(os.path.join(RUNS, f"cfd_{name}.ntvsp.database.csv"))
        v = {j: truth_of(rows, j) for j in TRUTH}
        for j in v:
            v[j] = v[j] + NOISE * np.sqrt(np.mean(v[j] ** 2)) * rng.standard_normal(len(rows))
        a_ = np.radians([r["AoA"] for r in rows])
        cn = v["CL"] * np.cos(a_) + v["CD"] * np.sin(a_)
        xcg = reference(name)[3][0]
        cm_nose = v["Cm"] - xcg * cn / reference(name)[2]  # about the nose tip
        with open(os.path.join(TABLES, f"{name}_cfd.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([COLUMNS[k] for k in ("Mach", "AoA", "CL", "CD", "Cm")])
            for r, cl, cd, cm in zip(rows, v["CL"], v["CD"], cm_nose):
                w.writerow([r["Mach"], r["AoA"], f"{cl:.6g}", f"{cd:.6g}", f"{cm:.6g}"])
    print("reference tables in", TABLES)


def report(seconds):
    recipe = json.load(open(os.path.join(RUNS, "aero_fit.ntvsp.recipe.json")))
    d_rows = read(os.path.join(RUNS, "D_methods.ntvsp.database.csv"))
    fitted = {(r["Mach"], r["AoA"]): r for r in read(os.path.join(RUNS, "D_database.ntvsp.database.csv"))}
    lines = ["# Aero Fit on synthetic data", "",
             "Four finned bodies (cone nose, 20 mm tube, four plate fins). A, B, C train, D is held out. Methods: "
             "Body_Cone (tangent cone on the fuselage), Body_Slender (Body Lift), Fin_Wedge, Fin_Newtonian, Base "
             "(Fleeman). Reference tables: the truth recipe below on its own grid (Mach 1.5 to 5, alpha -2 to 16), "
             f"plus {UNMODELLED_CL:g} sin(2 alpha) in CL that no method has, plus {100 * NOISE:g}% noise; Cm about the "
             "nose tip. The fit runs on Mach 2, 3, 4.5 and alpha 0 to 15 (the reference is interpolated there): basis "
             "1, alpha, Mach, offsets, forward stepwise, leave one configuration out.", "",
             f"`sh build/py.sh validation/aero_fit/study.py` ({seconds / 60:.0f} min). Notebook: "
             "`examples/Aero Fit.ntop`. Charts: `charts/`.", "",
             "| Coefficient | Truth | Recipe | CV RMS | Sum-of-methods RMS |", "|---|---|---|---|---|"]
    for c, terms in TRUTH.items():
        e = recipe["coefficients"][c]["errors"]
        t = ", ".join(f"{w:g} {m or 'offset'}" + ("" if b == "1" else f" x {b}") for m, b, w in terms)
        got = ", ".join(f"{x['weight']:.3g} {x['method'] or 'offset'}" + ("" if x["basis"] == "1" else f" x {x['basis']}")
                        for x in recipe["coefficients"][c]["terms"])
        lines.append(f"| {c} | {t} | {got} | {e['cross_validated']['rmse']:.3g} | {e['sum_of_methods']['rmse']:.3g} |")
    lines += ["", "Held-out D (truth without noise, Mach 2 to 4.5, alpha 0 to 15): RMS error", "",
              "| Coefficient | Recipe | Sum of methods | Best method alone |", "|---|---|---|---|"]
    for c in TRUTH:
        truth = truth_of(d_rows, c)
        rec = np.array([fitted[(r["Mach"], r["AoA"])][c] for r in d_rows])
        total = np.array([r[c] for r in d_rows])
        alone = min(np.sqrt(np.mean((np.array([r[f"{c}_{m}"] for r in d_rows]) - truth) ** 2)) for m in METHODS)
        rms = lambda x: np.sqrt(np.mean((x - truth) ** 2))  # noqa: E731
        lines.append(f"| {c} | {rms(rec):.3g} | {rms(total):.3g} | {alone:.3g} |")
    lines += ["", "The predictions are recovered, not always the terms: where terms are collinear the data cannot "
              "tell them apart. Fleeman's supersonic base CD is 0.25/M on a base area equal to Sref, so Base x Mach "
              "is a constant, interchangeable with the CD offset; the tangent cone's and slender body's CL are nearly "
              "proportional on these bodies, and the unmodelled lift lands on them (Body_Slender x alpha). Cm, where "
              "the methods differ in centre of pressure, comes back close to the truth. Read weights as a recipe, "
              "not as physics, unless the terms are independent (`<case>.ntvsp.log` notes collinearity for least "
              "squares)."]
    with open(os.path.join(HERE, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    charts = os.path.join(HERE, "charts")
    shutil.rmtree(charts, ignore_errors=True)
    shutil.copytree(os.path.join(RUNS, "aero_fit_charts"), charts)
    print("\n".join(lines))


def run(path, inputs, label):
    env = dict(os.environ, NTOP_PYTHON_PATH=os.path.join(ROOT, ".venv", "Scripts", "python.exe"),
               VSP_PATH=os.path.join(ROOT, "OpenVSP-3.56.0-win64"))
    log, dt = run_notebook(path, inputs, os.path.join(RUNS, label), env=env, timeout=5400)
    errs = [l for l in log.splitlines() if "[E]" in l]
    print(f"{label}: {dt:.0f} s" + ("\n" + "\n".join(errs[:20]) if errs else ""))
    if errs:
        sys.exit(1)
    return dt


def main():
    os.makedirs(RUNS, exist_ok=True)
    work = [{"name": "Working Directory", "type": "file_path", "value": RUNS}]
    truth_notebook()
    t = run(TRUTH_NOTEBOOK, work, "truth")
    synthesize()
    example_notebook()
    t += run(NOTEBOOK, work + [{"name": "Reference Folder", "type": "file_path", "value": TABLES}], "example")
    report(t)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report(0.0)
    else:
        main()
