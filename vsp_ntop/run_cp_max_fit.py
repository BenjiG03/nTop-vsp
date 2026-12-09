"""Cp Max Calibration: a User Defined Cp_max field for Modified Newtonian, fitted to reference surface Cp.

On windward faces Newtonian gives Cp = Cp_max sin^2(delta), linear in Cp_max, so Cp_max(x) = sum of w x basis(x/L)
(each term also times the chosen geometry parameters) is a linear regression on the columns basis x sin^2(delta).
x/L = (x - Model.X_Min) / Model.Length, from the configuration's OpenVSP Model. Leeward faces (Cp = 0 whatever
Cp_max) are left out. Cp_max does not depend on Mach: the solver's field is one per body.

    python -m vsp_ntop.run_cp_max_fit SETTINGS_FILE
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import aerofit as af
from . import cpfit as cf
from . import geometry_params as GP
from .common import DriverError, Log, Settings, main_wrapper, write_csv
from .run_cp_fit import gather
from .run_fit import case_parameters, fit_settings, parse_cases

BASIS = ("1", "x/L", "(x/L)^2")
SHAPE = "sin^2(delta)"
FORMAT = "ntvsp-cp-max"
EXTENT = ("Model.X_Min", "Model.Length")


def columns(u):
    return {"1": np.ones_like(u), "x/L": u, "(x/L)^2": u * u}


def extent(cfg, label):
    missing = [p for p in EXTENT if p not in cfg]
    if missing:
        raise DriverError(f"{label}: {' and '.join(missing)} not given: connect its OpenVSP Model (VSP), or give them "
                          "as Parameter Names and Values (metres)")
    return cfg["Model.X_Min"], cfg["Model.Length"]


def field_coefficients(kind, model, params):
    """(c0, c1, c2) of Cp_max = c0 + c1 u + c2 u^2 for one configuration's scaled ``params`` (Hierarchical Bayes:
    the family's mean)."""
    terms = model if kind == "linear" else af.bayes_terms(model)[0]
    c = dict.fromkeys(BASIS, 0.0)
    for t in terms:
        c[t.basis] += t.weight * (params[t.parameter] if t.parameter else 1.0)
    return [c[b] for b in BASIS]


def load_recipe(path):
    try:
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
    except (OSError, ValueError) as e:
        raise DriverError(f"recipe {path}: {e}")
    if r.get("format") != FORMAT:
        raise DriverError(f"{path} is not a Cp Max Calibration recipe")
    r["fitted"] = (r["model"], [af.Term(**t) for t in r["terms"]] if r["model"] == "linear" else r["state"])
    return r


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
    settings = fit_settings(s, BASIS)
    if settings["model"] not in ("linear", "bayes"):
        raise DriverError("Cp Max Calibration takes Linear Regression or Hierarchical Bayes (the field is linear)")
    settings.update({"inputs": "methods", "offsets": False, "shrink": False, "baseline": []})
    max_points = s.integer("max_points", 2000)
    blocks, methods = gather(cases, log)
    configs = [case_parameters(c) for c in cases]
    frames = [extent(c, n) for c, n in zip(configs, names)]
    scale = GP.scaling(configs, settings["parameters"], names)
    scaled = [GP.scaled(c, scale, n) for c, n in zip(configs, names)]
    for b in blocks:
        x0, length = frames[b["case"]]
        delta = b["loc"]["delta"]
        b["shape"] = np.sin(np.maximum(delta, 0.0)) ** 2
        b["u"] = (b["surface"].centroids[:, 0] - x0) / length
        b["windward"] = (delta > 0.0) & b["near"]
        b["params"] = {p: np.full(len(delta), scaled[b["case"]][p]) for p in scale}

    def cat(get):
        return np.concatenate([get(b) for b in blocks])
    Y, G, A, U, shape = (cat(lambda b: b["y"]), cat(lambda b: np.full(len(b["y"]), b["case"])),
                         cat(lambda b: b["surface"].area), cat(lambda b: b["u"]), cat(lambda b: b["shape"]))
    P = {p: cat(lambda b: b["params"][p]) for p in scale}
    pool = np.flatnonzero(cat(lambda b: b["windward"]))
    if not len(pool):
        raise DriverError("no windward faces near the reference points")
    take = min(max_points, len(pool))
    rows = np.sort(np.random.default_rng(0).choice(pool, take, replace=False, p=A[pool] / A[pool].sum()))
    log(f"Cp max calibration: {take} of {len(pool)} windward faces sampled (area-weighted) over {len(blocks)} "
        f"conditions of {len(cases)} configurations; basis {', '.join(settings['basis'])}"
        + (f"; geometry parameters {', '.join(scale)}" if scale else "") + f"; {settings['model']}")
    splits = af.folds(G[rows], settings["validation"])
    f = af.fit_model(Y[rows], {SHAPE: shape[rows]}, columns(U[rows]), {}, splits, settings, log, "Cp_max", G[rows],
                     {p: v[rows] for p, v in P.items()})
    kind, model = f.kind, (f.terms if f.kind == "linear" else f.state)
    y = Y[rows]
    errors = {"Cp": {"fit": af.metrics(y, f.fitted), "cross_validated": af.metrics(y, f.cross_validated),
                     **{"method: " + m: af.metrics(y, cat(lambda b: b["values"][m])[rows]) for m in methods}}}
    loads, fields = [], []
    for g, n in enumerate(names):
        c = field_coefficients(kind, model, scaled[g])
        u = np.linspace(0.0, 1.0, 101)
        cpm = c[0] + c[1] * u + c[2] * u * u
        fields.append([n, *frames[g], *c, cpm.min(), cpm.max()])
        log(f"{n}: Cp_max = {c[0]:.4g} + {c[1]:.4g} x/L + {c[2]:.4g} (x/L)^2, from {cpm.min():.4g} to {cpm.max():.4g}")
        if cpm.min() <= 0.0:
            log(f"warning: {n}: the fitted Cp_max is not positive everywhere along the body")
    for b in blocks:
        c = field_coefficients(kind, model, scaled[b["case"]])
        cp = (c[0] + c[1] * b["u"] + c[2] * b["u"] ** 2) * b["shape"]
        surf = b["surface"]
        loads.append({"reference": surf.loads(b["y"]), "fit": surf.loads(cp),
                      **{"method: " + m: surf.loads(b["values"][m]) for m in methods}})
    for j, c in enumerate(cf.LOADS):
        ref = np.array([x["reference"][j] for x in loads])
        if c in cf.significant(loads):
            errors[c] = {k: af.metrics(ref, np.array([x[k][j] for x in loads])) for k in loads[0] if k != "reference"}
    for t in f.terms:
        log(f"Cp_max term {t.label()}: weight {t.weight:.6g}")
    if f.note:
        log(f"Cp_max: note: {f.note}")
    e = errors["Cp"]
    log(f"windward Cp: RMS fit {e['fit']['rmse']:.4g}, cross-validated {e['cross_validated']['rmse']:.4g}; "
        + ", ".join(f"{k[8:]} {v['rmse']:.4g}" for k, v in e.items() if k.startswith("method: ")))
    for c in cf.LOADS:
        if c in errors:
            log(f"{c} with the field (Newtonian, leeward 0), RMS over {len(loads)} conditions: "
                f"{errors[c]['fit']['rmse']:.4g}; " + ", ".join(f"{k[8:]} {v['rmse']:.4g}" for k, v in errors[c].items()
                                                                  if k.startswith("method: ")))
    base = os.path.join(work, case)
    recipe = {"format": FORMAT, "version": 1, "basis": list(BASIS), "model": kind,
              **({"terms": [vars(t) for t in f.terms]} if kind == "linear" else {"state": f.state}),
              "parameters": scale, "errors": errors, "settings": settings,
              "training": {"cases": names, "parameters": [{p: c[p] for p in scale} for c in configs]}}
    af.save_recipe(base + ".ntvsp.cp_max_recipe.json", recipe)
    write_csv(base + ".ntvsp.cp_max_terms.csv", ["Basis", "Parameter", "Weight"],
              [[t.basis, t.parameter or "", t.weight] for t in f.terms])
    write_csv(base + ".ntvsp.cp_max_fields.csv", ["Case", "X_Min", "Length", "C0", "C1", "C2", "Cp_max_Min",
                                                  "Cp_max_Max"], fields)
    write_csv(base + ".ntvsp.cp_max_metrics.csv", ["Target", "Model", "RMSE", "R2", "Max_Error"],
              [[c, k, v["rmse"], v["r2"], v["max_error"]] for c, r in errors.items() for k, v in r.items()])
    keys = ["fit"] + ["method: " + m for m in methods]
    write_csv(base + ".ntvsp.cp_max_loads.csv",
              ["Case", "Mach", "AoA", "Beta", "Coefficient", "Reference", "Fit"] + methods,
              [[names[b["case"]], b["cond"]["Mach"], b["cond"]["AoA"], b["cond"]["Beta"], c, x["reference"][j]]
               + [x[k][j] for k in keys] for b, x in zip(blocks, loads) for j, c in enumerate(cf.LOADS)])
    X, delta = cat(lambda b: b["surface"].centroids[:, 0]), cat(lambda b: b["loc"]["delta"])
    write_csv(base + ".ntvsp.cp_max_points.csv", ["Case", "x", "x_L", "delta_deg", "Reference", "Fit",
                                                  "Cross_Validated"],
              [[names[G[r]], X[r], U[r], np.degrees(delta[r]), Y[r], f.fitted[i], f.cross_validated[i]]
               for i, r in enumerate(rows)])
    if s.flag("charts", 1):
        from .fit_charts import write_cp_max
        paths = write_cp_max(base + "_charts", f, Y[rows], G[rows], names, fields, errors, loads, {SHAPE: shape[rows]},
                             columns(U[rows]), {p: v[rows] for p, v in P.items()}, cf.LOADS)
        log(f"{len(paths)} charts in {base}_charts")
    log(f"recipe: {base}.ntvsp.cp_max_recipe.json")
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
