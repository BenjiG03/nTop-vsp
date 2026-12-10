"""Learning curve on the geometry DoE: do the nTop_vsp methods let a fit reach SU2 with fewer SU2 points per vehicle?

    sh build/py.sh validation/geometry_doe/learning.py [ridge bayes kriging pysr pysr:residual ...]   # results/learning.*

Named model families (or family:inputs) are rerun and merged into results/learning.json (default: all).

Hold out one vehicle, reveal k of its 8 SU2 points (k = 0: none; SEEDS random draws), train on the other vehicles plus
those k, score the rest. Targets CN, CA, Cm (SU2, no base). Error: RMSE / std over the pool, median over vehicles and
draws. Inputs: reference (basis x geometry parameters only), residual (SU2 minus BASELINE, modelled the same way),
methods (CASES, Newtonian shadow variants included, as inputs). Models: ridge (strength by leave-one-vehicle-out inside
the training rows), Hierarchical Bayes (bayes.py; random effects the terms without a parameter; revealed points update
the vehicle), kriging (surrogates.py; inputs Mach, alpha, parameters), PySR (Aero Fit's features: Mach, alpha,
sin alpha, crossflow sin a |sin a|, compressibility; geometry GEOMETRY, r/(r+s) the fin-body interference ratio; with
methods, PYSR_METHODS). Baseline alone: the methods' sum with no SU2 at all.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from vsp_ntop import aerofit as af  # noqa: E402
from vsp_ntop import bayes  # noqa: E402
from vsp_ntop import surrogates as sg  # noqa: E402

sys.path.insert(0, HERE)
import vehicles as vh  # noqa: E402

METHODS = os.path.join(ROOT, "runs", "rocket_methods", "methods")
OUT = os.path.join(HERE, "results", "learning")
TARGETS = ("CN", "CA", "Cm")
BASIS = ["1", "alpha", "Mach"]
CASES = {"Body_TW": "tw_body", "Body_TC": "tc_body", "Body_Newt": "newt_body", "Body_SE": "se_body",
         "Body_SBT": "sbt_body", "Body_TWS": "tws_body", "Body_TCS": "tcs_body", "Fin_TW": "tw_fins",
         "Fin_TC": "tc_fins", "Fin_Newt": "newt_fins", "Fin_SE": "se_fins", "Fin_TWS": "tws_fins", "Fin_TCS": "tcs_fins"}
PYSR_METHODS = ("Body_TCS", "Body_SE", "Body_SBT", "Fin_TW", "Fin_SE")
GEOMETRY = ("S_fin/Sref", "fin_span/d", "L/d", "L_nose/d", "sweep_deg", "width/height")
PYSR_COMPLEXITY, PYSR_ITERATIONS, PYSR_SEEDS = 20, 40, 3
BASELINE = ("Body_SE", "Fin_SE")
REVEAL = (0, 1, 2, 3, 5)
SEEDS = 10


def load():
    """Rows (vehicle, Mach, alpha), targets, method values, standardized geometry parameters and PySR's inputs."""
    runs = json.load(open(os.path.join(HERE, "results", "su2.json")))["runs"]
    vehicles = {v["name"]: v for v in json.load(open(os.path.join(HERE, "results", "vehicles.json")))}
    keys = sorted(runs)
    group = np.array([runs[k]["vehicle"] for k in keys])
    mach = np.array([runs[k]["mach"] for k in keys])
    alpha = np.array([runs[k]["alpha"] for k in keys])
    y = {t: np.array([runs[k][t] for k in keys]) for t in TARGETS}
    values = {t: {m: np.zeros(len(keys)) for m in CASES} for t in TARGETS}
    for m, case in CASES.items():
        for v in np.unique(group):
            with open(os.path.join(METHODS, v, case + ".ntvsp.coefficients.csv")) as f:
                tab = {(float(r["Mach"]), float(r["AoA"])): r for r in csv.DictReader(f)}
            for i in np.flatnonzero(group == v):
                for t in TARGETS:
                    values[t][m][i] = float(tab[(mach[i], alpha[i])][t])
    raw = {"fin_scale": lambda v: v["fin_scale"], "sweep": lambda v: v["sweep_deg"],
           "nose_fineness": lambda v: v["nose_fineness"], "L/d": lambda v: v["length"] / v["diameter"],
           "trapezoid": lambda v: float(v["section"] == "trapezoid"),
           "rectangle": lambda v: float(v["section"] == "rectangle")}
    params = {}
    for p, f in raw.items():
        a = np.array([f(vehicles[g]) for g in group])
        params[p] = (a - a.mean()) / (a.std() or 1.0)
    q = {v.name: vh.quantities(v) for v in vh.load()}
    geo = {k: np.array([q[n][k] for n in group]) for k in GEOMETRY}
    geo["r/(r+s)"] = 0.5 / (0.5 + geo["fin_span/d"])
    pysr = af.aero_inputs("pysr", {"Mach": mach, "AoA": alpha, "Beta": np.zeros(len(group))}, geo)
    return group, mach, alpha, y, values, params, pysr


def design(inputs, values, columns, params):
    if inputs == "methods":
        return af.design(values, columns, list(CASES), BASIS, True, params=params)[:2]
    return af.design({}, columns, [], BASIS, True, params=params)[:2]


def _solves(X, y):
    """Ridge weights for every af.STRENGTHS (Aero Fit's objective |y - Xw|^2 + strength n |w|^2), from one SVD."""
    U, sv, Vt = np.linalg.svd(X, full_matrices=False)
    uy = U.T @ y
    return [Vt.T @ (sv / (sv**2 + s * len(y)) * uy) for s in af.STRENGTHS]


def ridge(X, y, groups):
    """Aero Fit's ridge on RMS-scaled columns, strength by leave-one-vehicle-out: unscaled weights."""
    scale = np.sqrt(np.mean(X**2, axis=0))
    scale[scale == 0] = 1.0
    ys = float(np.sqrt(np.mean(y**2))) or 1.0
    Xs, yy = X / scale, y / ys
    err = np.zeros(len(af.STRENGTHS))
    for tr, te in af.folds(groups, "configuration"):
        for i, w in enumerate(_solves(Xs[tr], yy[tr])):
            err[i] += np.sum((Xs[te] @ w - yy[te]) ** 2)
    return _solves(Xs, yy)[int(np.argmin(err))] / scale * ys


def predict(model, inputs, tr, te, y, values, columns, params, group, mach, alpha, pysr):
    """Predictions at ``te`` from a model trained on ``tr`` (``te``'s vehicle may have rows in ``tr``)."""
    base = sum((values[m] for m in BASELINE), np.zeros(len(y))) if inputs == "residual" else np.zeros(len(y))
    r = y - base
    sl = lambda d, rows: {k: v[rows] for k, v in d.items()}  # noqa: E731
    if model == "pysr":
        used = {m: values[m] for m in PYSR_METHODS} if inputs == "methods" else {}
        state = sg.pysr_fit(sl(pysr, tr), sl(used, tr), r[tr], PYSR_COMPLEXITY, PYSR_ITERATIONS)
        return base[te] + sg.pysr_predict(state, sl(pysr, te), sl(used, te))
    if model == "kriging":
        cond = {"Mach": mach, "alpha": alpha, **params}
        state = sg.kriging_fit(sl(cond, tr), {}, r[tr])
        return base[te] + sg.kriging_predict(state, sl(cond, te), {})
    X, terms = design(inputs, values, columns, params)
    if model == "ridge":
        return base[te] + X[te] @ ridge(X[tr], r[tr], group[tr])
    z = [i for i, t in enumerate(terms) if t.parameter is None]
    st = bayes.fit(X[tr], X[tr][:, z], r[tr], group[tr])
    known = tr[group[tr] == group[te[0]]]
    return base[te] + bayes.posterior(st, X[te], X[te][:, z], X[known], X[known][:, z], r[known])[0]


MODELS = [("baseline", "methods"), ("ridge", "reference"), ("ridge", "residual"), ("ridge", "methods"),
          ("bayes", "reference"), ("bayes", "residual"), ("kriging", "reference"), ("kriging", "residual"),
          ("pysr", "reference"), ("pysr", "residual"), ("pysr", "methods")]


def run(families):
    group, mach, alpha, y, values, params, pysr = load()
    columns = af.aero_columns(BASIS, mach, alpha)
    labels = list(dict.fromkeys(group.tolist()))
    out = {"vehicles": labels, "points": len(group), "reveal": list(REVEAL), "baseline": list(BASELINE),
           "basis": BASIS, "parameters": list(params), "methods": list(CASES), "pysr_methods": list(PYSR_METHODS),
           "pysr_inputs": list(pysr), "errors": {}}
    if os.path.isfile(OUT + ".json"):
        out["errors"] = json.load(open(OUT + ".json"))["errors"]
    models = [m for m in MODELS if m[0] in families or f"{m[0]}:{m[1]}" in families]
    for t in TARGETS:
        spread = float(np.std(y[t]))
        for model, inputs in models:
            name = f"{model} {inputs}"
            curve = []
            for k in REVEAL:
                errs = []
                for v in labels:
                    rows = np.flatnonzero(group == v)
                    for s in range((PYSR_SEEDS if model == "pysr" else SEEDS) if k else 1):
                        shown = np.random.default_rng(s).choice(rows, k, replace=False) if k else rows[:0]
                        te = np.setdiff1d(rows, shown)
                        tr = np.concatenate([np.flatnonzero(group != v), shown])
                        if model == "baseline":
                            p = sum(values[t][m][te] for m in BASELINE)
                        else:
                            p = predict(model, inputs, tr, te, y[t], values[t], columns, params, group, mach, alpha,
                                        pysr)
                        errs.append(float(np.sqrt(np.mean((p - y[t][te]) ** 2))) / spread)
                curve.append(float(np.median(errs)))
            out["errors"].setdefault(t, {})[name] = curve
            print(f"{t:3s} {name:20s} " + " ".join(f"{e:6.3f}" for e in curve), flush=True)
            os.makedirs(os.path.dirname(OUT), exist_ok=True)
            json.dump(out, open(OUT + ".json", "w"), indent=1)
    order = [f"{m} {i}" for m, i in MODELS]
    out["errors"] = {t: {n: rows[n] for n in order if n in rows} for t, rows in out["errors"].items()}
    json.dump(out, open(OUT + ".json", "w"), indent=1)
    return out


def report(res):
    lines = [f"{res['points']} SU2 points on {len(res['vehicles'])} vehicles ({', '.join(res['vehicles'])}). "
             f"Median RMSE / std(pool) on a held-out vehicle's unrevealed points; k revealed of 8.",
             f"Baseline: {' + '.join(res['baseline'])}. Basis {', '.join(res['basis'])}; parameters "
             f"{', '.join(res['parameters'])} (standardized).", ""]
    for t, rows in res["errors"].items():
        lines.append(f"{t:22s}" + "".join(f"  k={k:<4d}" for k in res["reveal"]))
        for name, curve in rows.items():
            lines.append(f"  {name:20s}" + "".join(f"  {e:6.3f}" for e in curve))
        lines.append("")
    open(OUT + ".txt", "w").write("\n".join(lines))


def plot(res):
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rocket_methods"))
    from vsp_ntop.fit_charts import CATEGORICAL
    fig, axes = plt.subplots(1, len(res["errors"]), figsize=(13, 5), sharey=False)
    style = {"reference": "--", "residual": "-", "methods": ":"}
    color = {"ridge": CATEGORICAL[0], "bayes": CATEGORICAL[1], "kriging": CATEGORICAL[2], "pysr": CATEGORICAL[3], "cp-fit": CATEGORICAL[4],
             "baseline": "#555555"}
    for ax, (t, rows) in zip(axes, res["errors"].items()):
        for name, curve in rows.items():
            model, inputs = name.split()
            if model == "baseline":
                ax.axhline(curve[0], color=color[model], lw=1.4, label="methods' sum, no SU2")
                continue
            ax.plot(res["reveal"], curve, style[inputs], color=color[model], lw=2, marker="o", ms=5, label=name)
        ax.set_title(t)
        ax.set_xlabel("SU2 points revealed on the held-out vehicle")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("RMSE / std over the pool")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9, frameon=False,
               handlelength=3.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(OUT + ".png", dpi=150)


if __name__ == "__main__":
    res = run(set(sys.argv[1:]) or {m for m, _ in MODELS})
    report(res)
    plot(res)
