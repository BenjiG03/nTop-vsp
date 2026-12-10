"""Cp Max Calibration: a Cp Max Factor field for Modified Newtonian, fitted to reference surface Cp.

Windward, Newtonian gives Cp = k Cp_max(M) sin^2(delta), Cp_max the Stagnation Pressure's value and k the factor, so
k(x) = sum of w x basis(x/L) (each term also times the chosen geometry parameters) is a linear regression on the columns
basis x Cp_max(M) sin^2(delta). x/L = (x - Model.X_Min) / Model.Length, from the configuration's OpenVSP Model.
The factor is one field per body, not per Mach.

Fit To pressures (Cp Fit Cases): reference surface Cp on the first method's windward faces (leeward Cp is 0 whatever
the factor). Fit To loads (Aero Fit Cases): reference CL, CD, CY, Cl, Cm, Cn, each column integrated over the first
method's faces (Export Pressures on), so the factor's Newtonian loads match the reference table.

    python -m vsp_ntop.run_cp_max_fit SETTINGS_FILE
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import aerofit as af
from . import cpfit as cf
from . import geometry_params as GP
from . import mesh_kernels as mk
from .common import DriverError, Log, Settings, main_wrapper, write_csv
from .flight import Flight
from .reference import Reference
from .run_cp_fit import gather
from .run_database import COEFFICIENTS, coefficients
from .run_local_inclination import CP_MAX_MODES, cp_max
from .run_fit import case_parameters, fit_settings, parse_cases

BASIS = ("1", "x/L", "(x/L)^2")
SHAPE = "Cp_max sin^2(delta)"
FORMAT = "ntvsp-cp-max-factor"
FIT_TO = ("pressures", "loads")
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
    """(c0, c1, c2) of the factor c0 + c1 u + c2 u^2 for one configuration's scaled ``params`` (Hierarchical Bayes:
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


def wind_loads(surf, cp, cond):
    """CL, CD, CY, Cl, Cm, Cn (k, 6) of Cp columns ``cp`` (faces, k) on the surface's reference: Cl, Cn over Sref
    bref, Cm over Sref cref, as reference tables give them."""
    arm = surf.centroids - np.asarray(surf.ref[3], float)
    raw = np.hstack([cp.T @ surf.S, cp.T @ np.cross(arm, surf.S)])
    body = mk.to_coefficients(raw, surf.R, surf.ref)
    c_over_b = surf.ref[2] / surf.ref[1]
    return coefficients(body[:, :3], body[:, 3:] * [c_over_b, 1.0, c_over_b], cond["AoA"], cond["Beta"])


def load_rows(cases, frames, scaled, scale, mode, wanted, log):
    """One row per configuration, condition and reference coefficient: y the reference, each basis column the
    coefficient of basis(x/L) Cp_max sin^2(delta) integrated over the first method's faces."""
    rows = {k: [] for k in ("y", "group", "cond", "coefficient", "newtonian")}
    cols = {b: [] for b in BASIS}
    for gi, c in enumerate(cases):
        if not c.get("reference", "").strip():
            raise DriverError(f"{c['name']}: Fit To Forces and Moments takes Aero Fit Cases (VSP) with a Reference")
        if not c["contributions"]:
            raise DriverError(f"{c['name']}: connect the Newtonian method's contribution (run with Export Pressures "
                              "on): its faces carry the factor")
        method = cf.Method(c["contributions"][0])
        surf = cf.Surface([method], log, c["name"])
        flight = Flight(c["flight"]) if c.get("flight", "").strip() else method.flight
        conds = flight.table[["Mach", "AoA", "Beta"]].drop_duplicates().to_dict("records")
        ref = Reference(c["reference"])
        target = ref.at(conds, surf.ref)
        x0, length = frames[gi]
        u = (surf.centroids[:, 0] - x0) / length
        used = 0
        for cond, r in zip(conds, target):
            fit = [j for j, k in enumerate(COEFFICIENTS) if k in wanted and np.isfinite(r[j])]
            if not fit:
                continue
            used += 1
            shape = cp_max(cond["Mach"], mode) * np.sin(np.maximum(surf.local(cond)["delta"], 0.0)) ** 2
            basis = columns(u)
            loads = wind_loads(surf, np.column_stack([basis[b] * shape for b in BASIS]), cond)
            for j in fit:
                rows["y"].append(r[j])
                rows["group"].append(gi)
                rows["cond"].append(cond)
                rows["coefficient"].append(COEFFICIENTS[j])
                rows["newtonian"].append(loads[0, j])
                for i, b in enumerate(BASIS):
                    cols[b].append(loads[i, j])
        log(f"{c['name']}: {ref.describe()}; {used} of {len(conds)} conditions inside it; {len(surf.area)} faces of "
            f"{method.name}")
        if not used:
            raise DriverError(f"{c['name']}: no condition of its flight condition is inside its reference table")
    out = {k: np.asarray(v, float) if k in ("y", "newtonian") else v for k, v in rows.items()}
    out["group"] = np.asarray(rows["group"], int)
    out["cols"] = {b: np.asarray(v, float) for b, v in cols.items()}
    out["params"] = {p: np.array([scaled[g][p] for g in out["group"]]) for p in scale}
    return out


def main(settings_path):
    s = Settings(settings_path)
    work, case = os.path.abspath(s.text("work_dir")), s.text("case")
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    cases = parse_cases(settings_path)
    fit_to = s.text("fit_to", "pressures").strip().lower()
    if fit_to not in FIT_TO:
        raise DriverError(f"fit_to = {fit_to}: expected one of {', '.join(FIT_TO)}")
    if not cases:
        raise DriverError("no cases connected: connect outputs of Cp Fit Case (VSP) (Fit To Surface Pressures) or "
                          "Aero Fit Case (VSP) (Forces and Moments) to Cases")
    names = [c["name"] for c in cases]
    if len(set(names)) != len(names):
        raise DriverError(f"case names must differ: {', '.join(names)}")
    settings = fit_settings(s, BASIS)
    if settings["model"] not in ("linear", "bayes"):
        raise DriverError("Cp Max Calibration takes Linear Regression or Hierarchical Bayes (the field is linear)")
    settings.update({"inputs": "methods", "offsets": False, "shrink": False, "baseline": []})
    mode = s.text("stagnation", "modified").strip().lower()
    if mode not in CP_MAX_MODES:
        raise DriverError(f"stagnation = {mode}: expected one of {', '.join(CP_MAX_MODES)}")
    configs = [case_parameters(c) for c in cases]
    frames = [extent(c, n) for c, n in zip(configs, names)]
    scale = GP.scaling(configs, settings["parameters"], names)
    scaled = [GP.scaled(c, scale, n) for c, n in zip(configs, names)]
    base = os.path.join(work, case)
    if fit_to == "pressures":
        f, kind, model, errors, extra = fit_pressures(s, cases, names, frames, scale, scaled, settings, mode, base, log)
    else:
        wanted = [c.strip() for c in s.text("coefficients", "").replace(",", ";").split(";") if c.strip()]
        bad = [c for c in wanted if c not in COEFFICIENTS]
        if bad:
            raise DriverError(f"coefficients {', '.join(bad)}: expected some of {', '.join(COEFFICIENTS)}")
        f, kind, model, errors, extra = fit_loads(cases, names, frames, scale, scaled, settings, mode,
                                                  wanted or list(COEFFICIENTS), base, log)
    fields = []
    for g, n in enumerate(names):
        c = field_coefficients(kind, model, scaled[g])
        u = np.linspace(0.0, 1.0, 101)
        cpm = c[0] + c[1] * u + c[2] * u * u
        fields.append([n, *frames[g], *c, cpm.min(), cpm.max()])
        log(f"{n}: factor = {c[0]:.4g} + {c[1]:.4g} x/L + {c[2]:.4g} (x/L)^2, from {cpm.min():.4g} to {cpm.max():.4g}")
        if cpm.min() <= 0.0:
            log(f"warning: {n}: the fitted factor is not positive everywhere along the body")
    for t in f.terms:
        log(f"factor term {t.label()}: weight {t.weight:.6g}")
    if f.note:
        log(f"factor: note: {f.note}")
    for c, e in errors.items():
        cv = f", cross-validated {e['cross_validated']['rmse']:.4g}" if "cross_validated" in e else ""
        log(f"{c}: RMS fit {e['fit']['rmse']:.4g}{cv}; "
            + ", ".join(f"{k[8:]} {v['rmse']:.4g}" for k, v in e.items() if k.startswith("method: ")))
    recipe = {"format": FORMAT, "version": 1, "stagnation": mode, "fit_to": fit_to, "basis": list(BASIS),
              "model": kind, **({"terms": [vars(t) for t in f.terms]} if kind == "linear" else {"state": f.state}),
              "parameters": scale, "errors": errors, "settings": settings,
              "training": {"cases": names, "parameters": [{p: c[p] for p in scale} for c in configs]}}
    af.save_recipe(base + ".ntvsp.cp_max_recipe.json", recipe)
    write_csv(base + ".ntvsp.cp_max_terms.csv", ["Basis", "Parameter", "Weight"],
              [[t.basis, t.parameter or "", t.weight] for t in f.terms])
    write_csv(base + ".ntvsp.cp_max_fields.csv", ["Case", "X_Min", "Length", "C0", "C1", "C2", "Factor_Min",
                                                  "Factor_Max"], fields)
    write_csv(base + ".ntvsp.cp_max_metrics.csv", ["Target", "Model", "RMSE", "R2", "Max_Error"],
              [[c, k, v["rmse"], v["r2"], v["max_error"]] for c, r in errors.items() for k, v in r.items()])
    if s.flag("charts", 1):
        from .fit_charts import write_cp_max
        paths = write_cp_max(base + "_charts", f, names, fields, errors, **extra)
        log(f"{len(paths)} charts in {base}_charts")
    log(f"recipe: {base}.ntvsp.cp_max_recipe.json")
    log("done")
    log.close()


def fit_pressures(s, cases, names, frames, scale, scaled, settings, mode, base, log):
    """The factor fitted to reference surface Cp on windward faces; writes the loads and points tables."""
    max_points = s.integer("max_points", 2000)
    blocks, methods = gather(cases, log)
    for b in blocks:
        x0, length = frames[b["case"]]
        delta = b["loc"]["delta"]
        b["shape"] = cp_max(b["cond"]["Mach"], mode) * np.sin(np.maximum(delta, 0.0)) ** 2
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
    log(f"Cp max calibration on surface Cp: {take} of {len(pool)} windward faces sampled (area-weighted) over "
        f"{len(blocks)} conditions of {len(cases)} configurations; basis {', '.join(settings['basis'])}"
        + (f"; geometry parameters {', '.join(scale)}" if scale else "") + f"; {settings['model']}; factor on "
        f"{mode} Cp_max")
    splits = af.folds(G[rows], settings["validation"])
    params = {p: v[rows] for p, v in P.items()}
    f = af.fit_model(Y[rows], {SHAPE: shape[rows]}, columns(U[rows]), {}, splits, settings, log, "Cp_max_factor",
                     G[rows], params)
    kind, model = f.kind, (f.terms if f.kind == "linear" else f.state)
    y = Y[rows]
    errors = {"Cp": {"fit": af.metrics(y, f.fitted), "cross_validated": af.metrics(y, f.cross_validated),
                     **{"method: " + m: af.metrics(y, cat(lambda b: b["values"][m])[rows]) for m in methods}}}
    loads = []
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
    extra = dict(y=y, group=G[rows], label="windward Cp", parity_errors=errors["Cp"], loads=loads,
                 values={SHAPE: shape[rows]}, columns=columns(U[rows]), params=params, coefficients=cf.LOADS)
    return f, kind, model, errors, extra


def fit_loads(cases, names, frames, scale, scaled, settings, mode, wanted, base, log):
    """The factor fitted to reference force and moment coefficients; writes the loads table."""
    d = load_rows(cases, frames, scaled, scale, mode, wanted, log)
    y, group, coef = d["y"], d["group"], np.array(d["coefficient"])
    log(f"Cp max calibration on loads: {len(y)} reference values ({', '.join(dict.fromkeys(coef.tolist()))}) of "
        f"{len(cases)} configurations; basis {', '.join(settings['basis'])}"
        + (f"; geometry parameters {', '.join(scale)}" if scale else "") + f"; {settings['model']}; factor on "
        f"{mode} Cp_max")
    splits = af.folds(group, settings["validation"])
    ones = {SHAPE: np.ones(len(y))}
    f = af.fit_model(y, ones, d["cols"], {}, splits, settings, log, "Cp_max_factor", group, d["params"])
    kind, model = f.kind, (f.terms if f.kind == "linear" else f.state)

    def metrics(k):
        return {"fit": af.metrics(y[k], f.fitted[k]), "cross_validated": af.metrics(y[k], f.cross_validated[k]),
                "method: Newtonian": af.metrics(y[k], d["newtonian"][k])}
    shown = [c for c in COEFFICIENTS if c in coef]
    errors = {c: metrics(coef == c) for c in shown}
    key = [(g, tuple(cond.values())) for g, cond in zip(group, d["cond"])]
    order = list(dict.fromkeys(key))
    loads = []
    for at in order:
        k = [i for i, x in enumerate(key) if x == at]
        if len(k) == len(shown):  # every fitted coefficient given here
            by = {d["coefficient"][i]: i for i in k}
            loads.append({n: np.array([v[by[c]] for c in shown]) for n, v in
                          (("reference", y), ("fit", f.fitted), ("cross_validated", f.cross_validated),
                           ("method: Newtonian", d["newtonian"]))})
    write_csv(base + ".ntvsp.cp_max_loads.csv",
              ["Case", "Mach", "AoA", "Beta", "Coefficient", "Reference", "Fit", "Cross_Validated", "Newtonian"],
              [[names[g], c["Mach"], c["AoA"], c["Beta"], k, r, fi, cv, nw] for g, c, k, r, fi, cv, nw in
               zip(group, d["cond"], coef, y, f.fitted, f.cross_validated, d["newtonian"])])
    extra = dict(y=y, group=group, label=f"reference {', '.join(shown)}",
                 parity_errors={"fit": af.metrics(y, f.fitted), "cross_validated": af.metrics(y, f.cross_validated)},
                 loads=loads, values=ones, columns=d["cols"], params=d["params"], coefficients=shown)
    return f, kind, model, errors, extra


if __name__ == "__main__":
    main_wrapper(main)
