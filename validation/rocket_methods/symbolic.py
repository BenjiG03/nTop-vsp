"""Do the nTop_vsp methods cut the SU2 points a meta model needs? Paired models, same inputs but the methods.

    sh build/py.sh validation/rocket_methods/symbolic.py [--sizes 4,6,8,12,16,24,32] [--repeats 20] [--pysr-repeats 4]
        [--no-pysr] [--plot]

Pool: both rockets' SU2 (round 30, trapezoid 12 points). Every model sees Mach, alpha and the vehicle's geometry
(GEOMETRY); "+ methods" models also see the method outputs. Fit CL, CD, Cm (nose tip) on N random pool points,
score the rest. Error: RMSE / std of the pool, on held-out points inside Mach 2-5, alpha 0-8 (interior) and on all.
  linear (Aero Fit engine, forward stepwise, 5 folds): data = offsets and geometry x basis; methods = + every method
         x basis; prior = methods, starting from Body Newt + Fin TW at weight 1
  pysr:  data = f(Mach, alpha, geometry); methods = + body Newt, TCS, SE, SBT and fin TW, SE, VLM;
         residual = Body Newt + Fin TW + f(Mach, alpha, geometry)
  prior alone: Body Newt + Fin TW, no SU2.
Transfer: trained on one rocket, scored on the other, without geometry (constant within a rocket: its columns would
only duplicate the offsets, then extrapolate).
Outputs: results/symbolic.{json,txt,png}.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import cfd  # noqa: E402
import compare as cp  # noqa: E402
import fit  # noqa: E402
import methods as mt  # noqa: E402
from vsp_ntop import aerofit as af  # noqa: E402

OUT = os.path.join(HERE, "results")
VARIANTS = ("round", "trapezoid")
TARGETS = ("CL", "CD", "Cm")
COL = {"CL": 0, "CD": 1, "Cm": 4}  # Aero Fit's coefficient columns
LINEAR_METHODS = [("body", k) for k in ("tw", "tc", "tws", "tcs", "newt", "se", "sbt")] + \
                 [("fins", k) for k in ("tw", "tc", "tws", "tcs", "newt", "se", "vlm")]
PYSR_METHODS = [("body", k) for k in ("newt", "tcs", "se", "sbt")] + [("fins", k) for k in ("tw", "se", "vlm")]
PRIOR = (("body", "newt"), ("fins", "tw"))
GEOMETRY = ("A_max/Sref", "S_wet/Sref", "S_fin/Sref", "L/d", "L_nose/d", "V^(2/3)/Sref")
PYSR_GEOMETRY = ("A_max/Sref", "S_wet/Sref", "S_fin/Sref")
INTERIOR = ((2.0, 5.0), (0.0, 8.0))
FAMILIES = {"linear": ("data", "methods", "prior"), "pysr": ("data", "methods", "residual")}
LABELS = {"data": "Mach, alpha, geometry only", "methods": "+ method outputs", "prior": "+ methods, from Newt + TW",
          "residual": "Newt + TW + correction"}


def name(pk):
    return f"{'B' if pk[0] == 'body' else 'F'}_{pk[1]}"


def wind(c, alpha):
    a = np.radians(alpha)
    return {"CL": c["CN"] * np.cos(a) - c["CA"] * np.sin(a), "CD": c["CN"] * np.sin(a) + c["CA"] * np.cos(a),
            "Cm": c["Cm"]}


def geometry(variant):
    """Dimensionless vehicle quantities from the OpenVSP model's body sections and the exposed wetted areas."""
    wd = mt.work(variant)
    sec = np.genfromtxt(f"{wd}/sbt_body.ntvsp.body_sections.csv", delimiter=",", names=True)
    x, area = sec["x"], sec["Area"]
    wet = {}
    for part in ("body", "fins"):
        log = open(f"{wd}/se_{part}.ntvsp.log").read()
        wet[part] = float(re.search(r"wetted area ([\d.eE+-]+) m\^2", log).group(1))
    sref = np.pi * (cfd.D * 1e-3) ** 2 / 4.0
    d_eq = np.sqrt(4.0 * area.max() / np.pi)
    length = x[-1] - x[0]
    nose = x[np.argmax(area >= 0.98 * area.max())] - x[0]
    volume = float(np.sum(0.5 * (area[1:] + area[:-1]) * np.diff(x)))
    return {"A_max/Sref": area.max() / sref, "S_wet/Sref": wet["body"] / sref, "S_fin/Sref": 0.5 * wet["fins"] / sref,
            "L/d": length / d_eq, "L_nose/d": nose / d_eq, "V^(2/3)/Sref": volume ** (2 / 3) / sref}


def pool():
    """Every SU2 point of both rockets: Mach, alpha, vehicle index, geometry, methods and SU2 (wind axes)."""
    rows, vehicle, geo, lowfi, hifi = [], [], {g: [] for g in GEOMETRY}, {}, {q: [] for q in TARGETS}
    for v, variant in enumerate(VARIANTS):
        ref, _ = fit.reference_rows(variant)
        ref = np.array(ref, float)
        g = geometry(variant)
        res = {pk: (cp.vlm(variant) if pk[1] == "vlm" else cp.coefficients(f"{pk[1]}_{pk[0]}", variant))
               for pk in LINEAR_METHODS}
        for m, a, cn, ca, cm in ref:
            rows.append((m, a))
            vehicle.append(v)
            for k in GEOMETRY:
                geo[k].append(g[k])
            for pk, r in res.items():
                w = wind(r[cp.key(m, a)], a)
                for q in TARGETS:
                    lowfi.setdefault(pk, {}).setdefault(q, []).append(w[q])
            for q, val in wind({"CN": cn, "CA": ca, "Cm": cm}, a).items():
                hifi[q].append(val)
    rows = np.array(rows)
    arr = lambda d: {k: np.array(v) for k, v in d.items()}  # noqa: E731
    return {"mach": rows[:, 0], "alpha": rows[:, 1], "vehicle": np.array(vehicle), "geo": arr(geo),
            "lowfi": {pk: arr(d) for pk, d in lowfi.items()}, "y": arr(hifi)}


def prior_sum(P, q):
    return sum(P["lowfi"][pk][q] for pk in PRIOR)


# --- linear: the Aero Fit engine

def linear(P, family_model, q, train, geo=True):
    """Predictions on every pool point of the stepwise recipe fitted on ``train``."""
    j = COL[q]
    n = len(P["mach"])
    values = {}
    for k in GEOMETRY if geo else ():  # a geometry quantity acts as a method constant over a vehicle
        values[k] = np.zeros((n, 6))
        values[k][:, j] = P["geo"][k]
    if family_model != "data":
        for pk in LINEAR_METHODS:
            values[name(pk)] = np.zeros((n, 6))
            values[name(pk)][:, j] = P["lowfi"][pk][q]
    prior = [name(pk) for pk in PRIOR] if family_model == "prior" else []
    columns = af.aero_columns(af.BASIS, P["mach"], P["alpha"])
    values = {k: v[:, j] for k, v in values.items()}
    X, terms, w0 = af.design(values, columns, list(values), list(af.BASIS), True, prior)
    f = af.fit(X[train], P["y"][q][train], terms, af.folds(np.zeros(len(train)), "points"), "stepwise",
               prior=w0 if prior else None)
    return af.evaluate("linear", f.terms, values, columns, {})


# --- PySR

def pysr_inputs(P, model, q, geo):
    cols = {"M": P["mach"], "a": np.radians(P["alpha"])}
    cols |= {f"g{i}": P["geo"][k] for i, k in enumerate(PYSR_GEOMETRY) if geo}
    if model == "methods":
        cols |= {name(pk): P["lowfi"][pk][q] for pk in PYSR_METHODS}
    return np.column_stack(list(cols.values())), list(cols)


def pysr(P, model, q, train, seed, geo=True):
    from pysr import PySRRegressor
    X, names = pysr_inputs(P, model, q, geo)
    target = P["y"][q] - (prior_sum(P, q) if model == "residual" else 0.0)
    r = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["sin", "cos", "sqrt"], maxsize=20,
                      niterations=60, populations=8, population_size=40, model_selection="best", random_state=seed,
                      deterministic=True, parallelism="serial", progress=False, verbosity=0, temp_equation_file=True,
                      delete_tempfiles=True)
    r.fit(X[train], target[train], variable_names=names)
    p = r.predict(X) + (prior_sum(P, q) if model == "residual" else 0.0)
    return p, str(r.sympy())


# --- scoring

def nrmse(p, y, std):
    e = float(np.sqrt(np.mean((p - y) ** 2)) / std)
    return e if np.isfinite(e) else None


def score(P, q, p, test):
    std = float(np.std(P["y"][q]))
    (m0, m1), (a0, a1) = INTERIOR
    inner = test[(P["mach"][test] >= m0) & (P["mach"][test] <= m1) & (P["alpha"][test] >= a0)
                 & (P["alpha"][test] <= a1)]
    return {"interior": nrmse(p[inner], P["y"][q][inner], std), "all": nrmse(p[test], P["y"][q][test], std)}


def median(xs):
    ok = [x for x in xs if x is not None]
    return (float(np.median(ok)) if ok else None), len(xs) - len(ok)


def run(P, sizes, repeats, families):
    n = len(P["mach"])
    curve, transfer = {}, {}
    for fam, (models, reps) in families.items():
        for q in TARGETS:
            for model in models:
                pts = []
                for size in sizes:
                    got = []
                    for rep in range(reps):
                        rng = np.random.default_rng(1000 * size + rep)
                        train = np.sort(rng.choice(n, size, replace=False))
                        test = np.setdiff1d(np.arange(n), train)
                        t0 = time.time()
                        p = linear(P, model, q, train) if fam == "linear" else pysr(P, model, q, train, rep)[0]
                        got.append(score(P, q, p, test))
                        if fam == "pysr":
                            print(f"{fam} {q} {model} N={size} rep {rep}: {got[-1]['interior']} "
                                  f"({time.time() - t0:.0f} s)", flush=True)
                    pt = {"size": size}
                    for where in ("interior", "all"):
                        pt[where], pt[where + "_failed"] = median([g[where] for g in got])
                    pts.append(pt)
                curve.setdefault(fam, {}).setdefault(q, {})[model] = pts
                for v, variant in enumerate(VARIANTS):  # train on the other rocket, score this one
                    train, test = np.flatnonzero(P["vehicle"] != v), np.flatnonzero(P["vehicle"] == v)
                    p = linear(P, model, q, train, False) if fam == "linear" else                         pysr(P, model, q, train, 0, False)[0]
                    transfer.setdefault(fam, {}).setdefault(q, {}).setdefault(model, {})[variant] = \
                        score(P, q, p, test)["all"]
                print(f"{fam} {q} {model} done", flush=True)
    return curve, transfer


def report(res):
    lines = [f"pool: {res['points']} SU2 points (round 30, trapezoid 12). Median RMSE / std(pool) of held-out points "
             f"(interior: Mach 2-5, alpha 0-8 | all); * = draws with a singular formula. Geometry:"]
    for v, g in res["geometry"].items():
        lines.append(f"  {v:9s} " + ", ".join(f"{k} {x:.3g}" for k, x in g.items()))
    for fam in res["curve"]:
        lines.append(f"\n=== {fam}")
        for q in TARGETS:
            p = res["prior"][q]
            lines.append(f"{q}: Newt + TW alone {p['interior']:.3f} | {p['all']:.3f}")
            lines.append("  model     " + "".join(f"N={s:<11d}" for s in res["sizes"]) + "transfer to round, trapezoid")
            for model, pts in res["curve"][fam][q].items():
                f = lambda x: "  -  " if x is None else f"{x:.3f}"  # noqa: E731
                cells = "".join(f"{f(c['interior'])}|{f(c['all'])}{'*' * c['all_failed']:<1s} " for c in pts)
                t = res["transfer"][fam][q][model]
                lines.append(f"  {model:9s} {cells} {f(t['round'])}, {f(t['trapezoid'])}")
    return "\n".join(lines)


def plot(res):
    import importlib.util
    spec = importlib.util.spec_from_file_location("rocket_plots", os.path.join(HERE, "plots.py"))  # not build/plots
    plots = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plots)
    plt = plots.plt
    fams = list(res["curve"])
    fig, axes = plt.subplots(len(fams), len(TARGETS), figsize=(11.5, 3.3 * len(fams)), squeeze=False)
    for i, fam in enumerate(fams):
        for ax, q in zip(axes[i], TARGETS):
            plots.style(ax)
            for model, c, mk in zip(FAMILIES[fam], plots.SLOTS, plots.MARKS):
                pts = res["curve"][fam][q][model]
                ax.plot([p["size"] for p in pts], [p["interior"] or float("nan") for p in pts], color=c, lw=2,
                        marker=mk, ms=6, label=LABELS[model])
            ax.axhline(res["prior"][q]["interior"], color=plots.MUTED, lw=1.2, ls="--", label="Newt + TW, no SU2")
            ax.set_yscale("log")
            ax.set_title(f"{fam}: {q}", fontsize=10, color=plots.INK)
            if i == len(fams) - 1:
                ax.set_xlabel("SU2 training points", fontsize=9, color=plots.MUTED)
        axes[i, 0].set_ylabel("interior RMSE / std (median)", fontsize=9, color=plots.INK)
        axes[i, -1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "symbolic.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="4,6,8,12,16,24,32")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--pysr-repeats", type=int, default=4)
    ap.add_argument("--no-pysr", action="store_true")
    ap.add_argument("--plot", action="store_true", help="redraw the png from results/symbolic.json")
    opt = ap.parse_args()
    path = os.path.join(OUT, "symbolic.json")
    if opt.plot:
        return plot(json.load(open(path)))
    P = pool()
    sizes = [int(s) for s in opt.sizes.split(",")]
    families = {"linear": (FAMILIES["linear"], opt.repeats)}
    if not opt.no_pysr:
        families["pysr"] = (FAMILIES["pysr"], opt.pysr_repeats)
    curve, transfer = run(P, sizes, opt.repeats, families)
    res = {"points": len(P["mach"]), "sizes": sizes, "geometry": {v: geometry(v) for v in VARIANTS},
           "prior": {q: score(P, q, prior_sum(P, q), np.arange(len(P["mach"]))) for q in TARGETS},
           "curve": curve, "transfer": transfer}
    json.dump(res, open(path, "w"), indent=1)
    text = report(res)
    open(os.path.join(OUT, "symbolic.txt"), "w").write(text + "\n")
    print(text)
    plot(res)


if __name__ == "__main__":
    main()
