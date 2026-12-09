"""Cp Fit: a model of reference surface Cp over several configurations from the methods' per-face Cp (or local flow
variables alone), written as a recipe. Loads: Cp integrated over the first method's faces.

    python -m vsp_ntop.run_cp_fit SETTINGS_FILE
"""
from __future__ import annotations

import os

import numpy as np
from scipy.spatial import cKDTree

from . import aerofit as af
from . import cpfit as cf
from . import geometry_params as GP
from .common import DriverError, Log, Settings, main_wrapper, write_csv
from .run_fit import case_parameters, check_baseline, describe_settings, fit_settings, parse_cases


def gather(cases, log):
    """One block per configuration and reference condition the methods were exported at, and the method names."""
    blocks, methods = [], []
    for gi, c in enumerate(cases):
        ms = [cf.Method(x) for x in c["contributions"]]
        names = [m.name for m in ms]
        if len(set(names)) != len(names):
            raise DriverError(f"{c['name']}: contribution Names must differ: {', '.join(names)}")
        methods += [n for n in names if n not in methods]
        surf = cf.Surface(ms, log, c["name"])
        table = cf.reference_table(c.get("table", ""), [c.get("aliases", "")], c.get("unit", "m"))
        skipped, far = [], []
        for cond, points, cp in table:
            values = surf.values(cond)
            if values is None:
                skipped.append(cond)
                continue
            d, at = cKDTree(points).query(surf.centroids)
            near = d <= cf.FAR * surf.length
            far.append(1.0 - near.mean())
            blocks.append({"case": gi, "cond": cond, "surface": surf, "y": cp[at], "values": values,
                           "loc": surf.local(cond), "near": near})
        if len(skipped) == len(table):
            raise DriverError(f"{c['name']}: the methods have no exported pressures at any reference condition (Mach, "
                              "AoA, Beta): run them on a flight condition with those conditions, Export Pressures on")
        log(f"{c['name']}: {len(table) - len(skipped)} of {len(table)} reference conditions, {len(surf.area)} faces of "
            f"{names[0]}" + (f"; up to {max(far):.1%} of them farther than {cf.FAR:.0%} of the length from any "
                             "reference point (left out of the fit)" if max(far) > 0 else "")
            + (f"; no pressures at {', '.join(_cond(c) for c in skipped)}" if skipped else ""))
    for b in blocks:
        n = len(b["y"])
        b["values"] = {m: b["values"].get(m, np.zeros(n)) for m in methods}
    return blocks, methods


def _cond(c):
    return f"Mach {c['Mach']:g} AoA {c['AoA']:g} Beta {c['Beta']:g}"


def _quiet(*_):
    pass


def main(settings_path):
    s = Settings(settings_path)
    work, case = os.path.abspath(s.text("work_dir")), s.text("case")
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    cases = parse_cases(settings_path)
    if not cases:
        raise DriverError("no cases connected: connect outputs of Cp Fit Case (VSP) to Cases")
    names = [c["name"] for c in cases]
    if len(set(names)) != len(names):
        raise DriverError(f"case names must differ: {', '.join(names)}")
    settings = fit_settings(s, cf.CP_BASIS)
    settings["max_points"] = s.integer("max_points", 2000)
    if settings["max_points"] < 10:
        raise DriverError(f"Max Points = {settings['max_points']}: expected at least 10")
    kind, mode = settings["model"], settings["validation"]
    log(describe_settings(settings, len(cases)).replace("fit:", "Cp fit:", 1))
    blocks, methods = gather(cases, log)
    check_baseline(settings, methods)
    configs = [case_parameters(c) for c in cases]
    scale = GP.scaling(configs, settings["parameters"], names)
    scaled = [GP.scaled(c, scale, n) for c, n in zip(configs, names)]
    for b in blocks:
        b["params"] = {p: np.full(len(b["y"]), scaled[b["case"]][p]) for p in scale}

    def cat(get):
        return np.concatenate([get(b) for b in blocks])
    Y, G, A, near = cat(lambda b: b["y"]), cat(lambda b: np.full(len(b["y"]), b["case"])), \
        cat(lambda b: b["surface"].area), cat(lambda b: b["near"])
    V = {m: cat(lambda b: b["values"][m]) for m in methods}
    L = {k: cat(lambda b: b["loc"][k]) for k in blocks[0]["loc"]}
    P = {p: cat(lambda b: b["params"][p]) for p in scale}
    pool = np.flatnonzero(near)
    take = min(settings["max_points"], len(pool))
    sample = np.sort(np.random.default_rng(0).choice(pool, take, replace=False, p=A[pool] / A[pool].sum()))
    log(f"{take} of {len(Y)} faces sampled (area-weighted) over {len(blocks)} conditions")

    def at(rows):
        return {m: V[m][rows] for m in methods}, {k: L[k][rows] for k in L}, {p: P[p][rows] for p in P}

    def train(rows, cv, quiet=False):
        values, loc, params = at(rows)
        splits = af.folds(G[rows], mode) if cv or kind == "linear" else []
        f = af.fit_model(Y[rows], values, cf.columns(loc), cf.inputs(kind, loc, params), splits, settings,
                         _quiet if quiet else log, "Cp", G[rows], params)
        if f is None:
            raise DriverError("no method gives a nonzero Cp: connect methods, or use Fit Inputs Reference Only")
        return f

    def model(f):
        return f.kind, (f.terms if f.kind == "linear" else f.state)

    def predict(f, values, loc, params):
        return cf.evaluate(*model(f), values, loc, params)

    groups = np.unique(G[sample])
    outer = mode == "configuration" and len(groups) >= 2
    f = train(sample, not outer)
    cv_loads = {}
    if outer:
        cv = np.zeros(len(sample))
        for g in groups:
            held = G[sample] == g
            ff = train(sample[~held], False, quiet=True)
            cv[held] = predict(ff, *at(sample[held]))
            for i, b in enumerate(blocks):
                if b["case"] == g:
                    cv_loads[i] = b["surface"].loads(predict(ff, b["values"], b["loc"], b["params"]))
        f.cross_validated = cv
    elif len(groups) < 2 and mode == "configuration":
        log("one configuration: cross-validated over 5 folds of points; loads not cross-validated")
    y = Y[sample]
    total = sum((V[m][sample] for m in methods), np.zeros(len(sample)))
    errors = {"Cp": {"fit": af.metrics(y, f.fitted), "cross_validated": af.metrics(y, f.cross_validated),
                     "sum_of_methods": af.metrics(y, total),
                     **{"method: " + m: af.metrics(y, V[m][sample]) for m in methods if np.any(V[m][sample])}}}
    loads = []
    for i, b in enumerate(blocks):
        surf = b["surface"]
        loads.append({"reference": surf.loads(b["y"]), "fit": surf.loads(predict(f, b["values"], b["loc"], b["params"])),
                      "cross_validated": cv_loads.get(i, np.full(6, np.nan)),
                      "sum_of_methods": surf.loads(sum(b["values"].values())),
                      **{"method: " + m: surf.loads(b["values"][m]) for m in methods}})
    for j, c in enumerate(cf.LOADS):
        ref = np.array([x["reference"][j] for x in loads])
        if c not in cf.significant(loads):
            continue
        errors[c] = {k: af.metrics(ref, np.array([x[k][j] for x in loads])) for k in loads[0]
                     if k != "reference" and np.isfinite(loads[0][k][j])}
    e = errors["Cp"]
    if f.kind in ("linear", "bayes"):
        for t in f.terms:
            log(f"Cp term {t.label()}: weight {t.weight:.6g}")
    else:
        log(f"Cp {f.kind}: {af.describe(f)}")
    if f.note:
        log(f"Cp: note: {f.note}")
    log(f"Cp: {len(sample)} points; RMS fit {e['fit']['rmse']:.4g}, cross-validated {e['cross_validated']['rmse']:.4g}, "
        f"sum of methods {e['sum_of_methods']['rmse']:.4g}")
    for c in cf.LOADS:
        if c in errors:
            r = errors[c]
            log(f"{c} (integrated, RMS over {len(loads)} conditions): fit {r['fit']['rmse']:.4g}"
                + (f", cross-validated {r['cross_validated']['rmse']:.4g}" if "cross_validated" in r else "")
                + f", sum of methods {r['sum_of_methods']['rmse']:.4g}")
    base = os.path.join(work, case)
    span = {k: [min(b["cond"][k] for b in blocks), max(b["cond"][k] for b in blocks)] for k in ("Mach", "AoA", "Beta")}
    training = {"cases": names, "range": span, "parameters": [{p: c[p] for p in scale} for c in configs]}
    cf.save_recipe(base + ".ntvsp.cp_recipe.json", f, methods, errors, training, settings, scale)
    write_csv(base + ".ntvsp.cp_fit_terms.csv", ["Method", "Basis", "Parameter", "Weight"],
              [[t.method or "", t.basis, t.parameter or "", t.weight] for t in f.terms])
    write_csv(base + ".ntvsp.cp_fit_metrics.csv", ["Target", "Model", "RMSE", "R2", "Max_Error"],
              [[c, k, v["rmse"], v["r2"], v["max_error"]] for c, r in errors.items() for k, v in r.items()])
    keys = ["fit", "cross_validated", "sum_of_methods"] + ["method: " + m for m in methods]
    write_csv(base + ".ntvsp.cp_fit_loads.csv",
              ["Case", "Mach", "AoA", "Beta", "Coefficient", "Reference", "Fit", "Cross_Validated", "Sum_of_Methods"]
              + methods,
              [[names[b["case"]], b["cond"]["Mach"], b["cond"]["AoA"], b["cond"]["Beta"], c, x["reference"][j]]
               + [x[k][j] for k in keys] for b, x in zip(blocks, loads) for j, c in enumerate(cf.LOADS)])
    C = cat(lambda b: b["surface"].centroids)
    local = list(L)
    write_csv(base + ".ntvsp.cp_fit_points.csv",
              ["Case", "x", "y", "z"] + local + ["Reference", "Fit", "Cross_Validated", "Sum_of_Methods"] + methods,
              [[names[G[r]], *C[r], *(L[k][r] for k in local), Y[r], f.fitted[i], f.cross_validated[i], total[i]]
               + [V[m][r] for m in methods] for i, r in enumerate(sample)])
    if s.flag("charts", 1):
        from .fit_charts import write_cp
        values, loc, params = at(sample)
        paths = write_cp(base + "_charts", f, y, G[sample], names, errors, loads, values, cf.columns(loc), params,
                         cf.LOADS)
        log(f"{len(paths)} charts in {base}_charts")
    log(f"recipe: {base}.ntvsp.cp_recipe.json")
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
