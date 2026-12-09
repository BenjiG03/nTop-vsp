"""Aero Fit: a model of reference tables over several configurations, from the methods' coefficients or from Mach,
alpha and beta alone, written as a recipe. Linear regression (weights of each method times basis functions of Mach and
alpha), kriging or PySR.

    python -m vsp_ntop.run_fit SETTINGS_FILE
"""
from __future__ import annotations

import os

import numpy as np

from . import aerofit as af
from .common import DriverError, Log, Settings, main_wrapper, write_csv
from .flight import Flight
from .reference import Reference
from .run_database import COEFFICIENTS, contributions, evaluate, frame

VALIDATIONS = ("configuration", "points")


def parse_cases(path):
    """``case.*`` lines start and describe a configuration; the ``contribution.*`` lines after one are its methods."""
    cases = []
    for line in open(path, encoding="utf-8"):
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if key.startswith("case."):
            field = key[len("case."):]
            if field == "name":
                cases.append({"name": value, "contributions": []})
            elif not cases:
                raise DriverError(f"'{line.strip()}' comes before any case.name line")
            else:
                cases[-1][field] = value
        elif key.startswith("contribution."):
            if not cases:
                raise DriverError(f"'{line.strip()}' comes before any case.name line")
            field = key[len("contribution."):]
            if field == "kind":
                cases[-1]["contributions"].append({"kind": value})
            elif not cases[-1]["contributions"]:
                raise DriverError(f"'{line.strip()}' comes before any contribution.kind line")
            else:
                cases[-1]["contributions"][-1][field] = value
        elif cases and not sep and key:
            raise DriverError(f"case {cases[-1]['name']}: '{key}' is not a contribution: connect outputs of the "
                              "contribution blocks to Contributions, not the analyses themselves")
    return cases


def read_database(base):
    """(flight, conditions, {method: (n, 6)}) of a pre-run Aero Database (VSP)."""
    base = base.strip()
    flight = Flight(Settings(base + ".ntvsp.settings.txt").text("flight"))
    rows = frame(base + ".ntvsp.database.csv")
    header = list(rows.columns)
    start = header.index("CN") + 1
    names = [h[len("CL_"):] for h in header[start::6]]
    for i, n in enumerate(names):
        want = [f"{c}_{n}" for c in COEFFICIENTS]
        if header[start + 6 * i:start + 6 * i + 6] != want:
            raise DriverError(f"{base}.ntvsp.database.csv: columns after CN are not six per contribution")
    conds = rows[["Mach", "Altitude", "AoA", "Beta"]].to_dict("records")
    values = {n: rows[[f"{c}_{n}" for c in COEFFICIENTS]].to_numpy(float) for n in names}
    return flight, conds, values


def method_values(case, log):
    """(flight, conditions, {method: (n, 6)}) of a case: its pre-run database, or its contributions on its flight
    condition."""
    if case.get("database", "").strip():
        flight, conds, values = read_database(case["database"])
        log(f"{case['name']}: database {case['database']} ({len(conds)} conditions, methods {', '.join(values)})")
        return flight, conds, values
    if not case.get("flight", "").strip():
        raise DriverError(f"case {case['name']}: give a Database, or a Flight Condition (and Contributions)")
    flight = Flight(case["flight"])
    parts, names = contributions(case["contributions"], log) if case["contributions"] else ([], [])
    rows, values = evaluate(flight, parts, names, log)
    conds = rows[["Mach", "Altitude", "AoA", "Beta"]].to_dict("records")
    log(f"{case['name']}: {flight.describe()}; methods {', '.join(names) or 'none'}")
    return flight, conds, values


def gather(cases, log):
    """Every case's conditions, method values and reference values on one long table."""
    data = {k: [] for k in ("Mach", "Altitude", "AoA", "Beta", "group", "reference")}
    per_case, sizes, methods, training = [], [], [], []
    for i, c in enumerate(cases):
        if not c.get("reference", "").strip():
            raise DriverError(f"case {c['name']}: no Reference connected")
        ref = Reference(c["reference"])
        flight, conds, values = method_values(c, log)
        target = ref.at(conds, flight.ref)
        covered = int(np.sum(~np.isnan(target).all(axis=1)))
        log(f"{c['name']}: {ref.describe()}; {covered} of {len(conds)} conditions inside it")
        if not covered:
            raise DriverError(f"case {c['name']}: none of its flight conditions is inside its reference table's grid")
        for k in ("Mach", "Altitude", "AoA", "Beta"):
            data[k] += [d[k] for d in conds]
        data["group"] += [i] * len(conds)
        data["reference"].append(target)
        per_case.append(values)
        sizes.append(len(conds))
        methods += [m for m in values if m not in methods]
        training.append({"name": c["name"], "reference": ref.base, "methods": list(values),
                         "Sref": flight.ref[0], "Bref": flight.ref[1], "Cref": flight.ref[2],
                         "moment_point": list(flight.ref[3]), "points": covered})
    values = {}
    for m in methods:
        missing = [c["name"] for c, v in zip(cases, per_case) if m not in v]
        if missing:
            log(f"note: {m} is not in {', '.join(missing)}; taken as zero there")
        values[m] = np.vstack([v.get(m, np.zeros((k, 6))) for v, k in zip(per_case, sizes)])
    out = {k: np.asarray(v, float) for k, v in data.items() if k != "reference"}
    out["group"] = out["group"].astype(int)
    out["reference"] = np.vstack(data["reference"])
    return out, values, methods, training


def fit_coefficient(c, data, values, methods, settings, splits_mode, log):
    j = COEFFICIENTS.index(c)
    ok = np.isfinite(data["reference"][:, j])
    if not ok.any():
        return None
    rows = np.flatnonzero(ok)
    d = {k: data[k][rows] for k in ("Mach", "Altitude", "AoA", "Beta")}
    sub = {m: v[rows] for m, v in values.items()}
    y, group = data["reference"][rows, j], data["group"][rows]
    splits = af.folds(group, splits_mode)
    used = [m for m in methods if np.any(sub[m][:, j])] if settings["inputs"] == "methods" else []
    if settings["model"] == "linear":
        X, terms, w0 = af.design(sub, j, d["Mach"], d["AoA"], used, settings["basis"],
                                 settings["offsets"] or settings["inputs"] == "reference", settings["prior"])
        if not terms:
            log(f"{c}: no method gives {c}; not fitted")
            return None
        f = af.fit(X, y, terms, splits, settings["regression"], settings["strength"], settings["max_terms"],
                   settings["positive"], w0 if settings["prior"] else None)
    else:
        missing = [m for m in settings["prior"] if m not in used]
        if missing:
            log(f"{c}: prior method {', '.join(missing)} gives no {c}; left out")
        f = af.fit_surrogate(settings["model"], {"Mach": d["Mach"], "AoA": d["AoA"], "Beta": d["Beta"]},
                             {m: sub[m][:, j] for m in used}, [m for m in settings["prior"] if m in used], y, splits,
                             settings["pysr_complexity"], settings["pysr_iterations"])
    total = sum((sub[m][:, j] for m in methods), np.zeros(len(rows)))
    errors = {"fit": af.metrics(y, f.fitted), "cross_validated": af.metrics(y, f.cross_validated),
              "sum_of_methods": af.metrics(y, total)}
    for m in methods:
        if np.any(sub[m][:, j]):
            errors["method: " + m] = af.metrics(y, sub[m][:, j])
    _log_fit(c, f, errors, len(rows), len(splits), log)
    return {"fit": f, "errors": errors, "y": y, "group": group, "data": d, "rows": rows, "sum": total,
            "methods": {m: sub[m][:, j] for m in methods}}


def _log_fit(c, f, errors, n, folds, log):
    p = f.path
    if p.get("kind") == "terms":
        for x, e, lab in zip(p["x"][1:], p["cv"][1:], p["added"][1:]):
            log(f"{c} stepwise {x}: + {lab} (cross-validated RMS {e:.4g})")
        log(f"{c}: kept {p['chosen']} terms (the fewest within {100 * af.PARSIMONY:g}% of the best)")
    elif p.get("kind") == "strength":
        log(f"{c}: strength {p['chosen']:.3g} chosen of {len(p['x'])} by cross-validation")
    if f.note:
        log(f"{c}: note: {f.note}")
    for t in f.terms:
        log(f"{c} term {t.label()}: weight {t.weight:.6g}")
    if f.kind != "linear":
        log(f"{c} {f.kind}: {af.describe(f)}")
    e = errors
    log(f"{c}: {n} points, {folds} folds; RMS fit {e['fit']['rmse']:.4g} (R2 {e['fit']['r2']:.5f}), cross-validated "
        f"{e['cross_validated']['rmse']:.4g}, sum of methods {e['sum_of_methods']['rmse']:.4g}")


def main(settings_path):
    s = Settings(settings_path)
    work, case = os.path.abspath(s.text("work_dir")), s.text("case")
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    cases = parse_cases(settings_path)
    if not cases:
        raise DriverError("no cases connected: connect outputs of Aero Fit Case (VSP) to Cases")
    names = [c["name"] for c in cases]
    if len(set(names)) != len(names):
        raise DriverError(f"case names must differ: {', '.join(names)}")
    bases = [b for b in s.text("basis", "1").split(";") if b.strip()]
    if not bases:
        raise DriverError("switch on at least one basis function")
    settings = {"basis": bases, "offsets": s.flag("offsets", 0), "regression": s.text("regression", "least_squares"),
                "strength": s.real("strength", 0.0), "max_terms": s.integer("max_terms", 0),
                "positive": s.flag("positive", 0), "validation": s.text("validation", "configuration"),
                "prior": [m.strip() for m in s.text("prior_methods", "").split(";") if m.strip()]
                if s.text("prior", "zero") == "methods" else [],
                "model": s.text("model", "linear"), "inputs": s.text("inputs", "methods"),
                "pysr_complexity": s.integer("pysr_complexity", 20), "pysr_iterations": s.integer("pysr_iterations", 40)}
    if settings["model"] not in af.MODELS:
        raise DriverError(f"model = {settings['model']}: expected one of {', '.join(af.MODELS)}")
    if settings["inputs"] not in af.INPUTS:
        raise DriverError(f"inputs = {settings['inputs']}: expected one of {', '.join(af.INPUTS)}")
    if settings["prior"] and settings["inputs"] == "reference":
        raise DriverError("Shrink Toward Prior Methods needs Fit Inputs Reference + Methods")
    if settings["validation"] not in VALIDATIONS:
        raise DriverError(f"validation = {settings['validation']}: expected one of {', '.join(VALIDATIONS)}")
    if s.text("prior", "zero") == "methods" and not settings["prior"]:
        raise DriverError("Shrink Toward is Prior Methods: name at least one in Prior Methods")
    model = (f"linear, basis {', '.join(bases)}" + (" with offsets" if settings["offsets"] else "")
             + f"; {settings['regression']}" + ("; nonnegative weights" if settings["positive"] else "")
             if settings["model"] == "linear" else settings["model"]
             + (f" (complexity {settings['pysr_complexity']}, {settings['pysr_iterations']} iterations)"
                if settings["model"] == "pysr" else ""))
    log(f"fit: {len(cases)} configurations; {model}; "
        + ("reference only" if settings["inputs"] == "reference" else "reference and methods")
        + (f"; prior: {', '.join(settings['prior'])}" if settings["prior"] else ""))
    data, values, methods, training = gather(cases, log)
    unknown = [m for m in settings["prior"] if m not in methods]
    if unknown:
        raise DriverError(f"prior method {unknown[0]} is not a contribution Name: expected some of {', '.join(methods)}")
    wanted = [c.strip() for c in s.text("coefficients", "").split(";") if c.strip()]
    bad = [c for c in wanted if c not in COEFFICIENTS]
    if bad:
        raise DriverError(f"coefficient {bad[0]}: expected some of {', '.join(COEFFICIENTS)}")
    fits = {}
    for c in wanted or COEFFICIENTS:
        f = fit_coefficient(c, data, values, methods, settings, settings["validation"], log)
        if f is not None:
            fits[c] = f
        elif c in wanted:
            raise DriverError(f"{c}: no reference table gives it, or no method does")
    if not fits:
        raise DriverError("nothing to fit: no coefficient is in both the references and the methods")
    base = os.path.join(work, case)
    span = {k: [float(data[k].min()), float(data[k].max())] for k in ("Mach", "AoA", "Beta")}
    recipe = af.recipe(fits, methods, {"cases": training, "range": span}, settings)
    af.save_recipe(base + ".ntvsp.recipe.json", recipe)
    write_csv(base + ".ntvsp.fit_terms.csv", ["Coefficient", "Method", "Basis", "Weight"],
              [[c, t.method or "", t.basis, t.weight] for c, f in fits.items() for t in f["fit"].terms])
    write_csv(base + ".ntvsp.fit_metrics.csv", ["Coefficient", "Model", "RMSE", "R2", "Max_Error"],
              [[c, k, e["rmse"], e["r2"], e["max_error"]] for c, f in fits.items() for k, e in f["errors"].items()])
    header = ["Case", "Mach", "Altitude", "AoA", "Beta", "Coefficient", "Reference", "Fit", "Cross_Validated",
              "Sum_of_Methods"] + methods
    rows = []
    for c, f in fits.items():
        d = f["data"]
        for i in range(len(f["y"])):
            rows.append([names[f["group"][i]], d["Mach"][i], d["Altitude"][i], d["AoA"][i], d["Beta"][i], c, f["y"][i],
                         f["fit"].fitted[i], f["fit"].cross_validated[i], f["sum"][i]]
                        + [f["methods"][m][i] for m in methods])
    write_csv(base + ".ntvsp.fit_points.csv", header, rows)
    if s.flag("charts", 1):
        from .fit_charts import write_all
        charts = write_all(base + "_charts", fits, names, methods)
        log(f"{len(charts)} charts in {base}_charts")
    log(f"recipe: {base}.ntvsp.recipe.json")
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
