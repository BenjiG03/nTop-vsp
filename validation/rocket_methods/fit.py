"""Aero Fit (VSP): a recipe of the nTop_vsp methods that best reproduces inviscid SU2's CL, CD and Cm.

    sh build/py.sh validation/rocket_methods/fit.py [round] [trapezoid] [--basis Constant,Mach] [--max-terms N]
        [--nonnegative] [--no-offsets] [--name aero_fit]          # default: every complete reference, settings below

References (results/fit_<variant>.csv, Mach x alpha, CN CA Cm about the nose tip, no base):
  round      cfd.py's DoE (results/su2.json), the Mach numbers with every alpha done
  trapezoid  the noncircular study's SU2 (Mach 2, 3, 5 x alpha -4..8)
Methods (contribution Names): Body_/Fin_ TW, TC, TWS, TCS (wedge, cone; Prandtl-Meyer or Newtonian Shadow leeward),
Newt, SE (shock-expansion, worktree prototype); Body_SBT (slender body); Fin_VLM (VSPAERO, inviscid). Default
basis 1, alpha, Mach, plus offsets; forward stepwise; leave one configuration out with two references, else 5
folds over points.
Outputs: runs/rocket_methods/fit/<name>.ntvsp.{recipe.json,fit_terms.csv,fit_metrics.csv}, <name>_charts/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import cfd  # noqa: E402
import methods as mt  # noqa: E402

import buildup_blocks as bb  # noqa: E402
import fit_blocks as fb  # noqa: E402
from ntopfile import Graph  # noqa: E402

rk = mt.rk
WORK = os.path.join(mt.ROOT, "runs", "rocket_methods", "fit").replace("\\", "/")
TRAP_SU2 = os.path.join(os.path.dirname(HERE), "noncircular", "results", "su2.json")
TRAP_XREF = 700.0
NAMES = {"tw": "TW", "tc": "TC", "tws": "TWS", "tcs": "TCS", "newt": "Newt", "se": "SE", "sbt": "SBT"}
BASIS = ("Constant", "Alpha", "Mach")


def complete_grid(points):
    """{(mach, alpha): row} -> rows on the Mach numbers that have every alpha of the fullest one."""
    alphas = sorted({a for _, a in points})
    machs = sorted(m for m in {m for m, _ in points} if all((m, a) in points for a in alphas))
    return [points[(m, a)] for m in machs for a in alphas], machs


def reference_rows(variant):
    if variant == "round":
        if not os.path.exists(cfd.OUT):
            return [], []
        runs = json.load(open(cfd.OUT))["runs"].values()
        pts = {(s["mach"], s["alpha"]): (s["mach"], s["alpha"], s["CN"], s["CA"], s["Cm"]) for s in runs}
    else:
        pts = {}
        for k, s in json.load(open(TRAP_SU2))["runs"].items():
            m, a = float(k.split("_")[0][1:]), float(k.split("_a")[1])
            pts[(m, a)] = (m, a, s["CN"], s["CA"], s["Cm"] - TRAP_XREF * s["CN"] / cfd.D)
    return complete_grid(pts)


def write_reference(variant):
    rows, machs = reference_rows(variant)
    if len(machs) < 2:
        return None
    path = os.path.join(HERE, "results", f"fit_{variant}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Mach", "AoA", "CN", "CA", "Cm"])
        w.writerows(rows)
    return path, machs


def build(variants, opt):
    B = {**mt.blocks(), "coef": bb.coefficients_contribution_block(), "vspc": bb.vspaero_contribution_block(),
         "reference": fb.reference_block(), "case": fb.fit_case_block(), "fit": fb.fit_block()}
    g = Graph()
    cases = []
    for variant, (table, machs) in variants.items():
        tag = f"{variant}_"
        _, _, _, alphas = mt.VARIANTS[variant]
        # the methods on the reference's own Mach numbers
        mt.VARIANTS[variant] = mt.VARIANTS[variant][:2] + (tuple(machs), alphas)
        vsp, fc, res = mt.analyses(g, B, variant, WORK, tag)
        contribs = [rk.call(g, B["coef"], {"Results": node, "Name": g.text(
            f"{'Body' if case.endswith('body') else 'Fin'}_{NAMES[case.split('_')[0]]}")}, f"{tag}{case} contribution")
            for case, node in res.items()]
        contribs.append(rk.call(g, B["vspc"], {"Results": mt.vlm(g, B, vsp, fc, WORK, f"{tag}vlm_fins"),
                                              "Name": g.text("Fin_VLM")}, f"{tag}VLM contribution"))
        r = rk.R
        ref = rk.call(g, B["reference"], {
            "Table File": g.file_path(table.replace("\\", "/")),
            "Reference Area": g.real(r.reference_area_mm2 * 1e-6, rk.AREA),
            "Reference Span": g.real(r.diameter * 1e-3, rk.LENGTH),
            "Reference Chord": g.real(r.diameter * 1e-3, rk.LENGTH),
            "Moment Reference Point": g.point(0, 0, 0), "Working Directory": g.file_path(WORK),
            "Case Name": g.text(f"{tag}reference")}, f"{tag}Reference")
        cases.append(rk.call(g, B["case"], {"Name": g.text(variant), "Reference": ref, "Flight Condition": fc,
                                            "Contributions": mt.lst(g, "text", contribs)}, f"{tag}Fit Case"))
    sw = lambda on: g.choice(list(fb.ON_OFF), int(on))  # noqa: E731
    fit = rk.call(g, B["fit"], {
        "Cases": mt.lst(g, "text", cases),
        "Coefficients": mt.lst(g, "text", [g.text(c) for c in ("CL", "CD", "Cm")]),
        **{n: sw(n in opt.basis) for n, _, _, _ in fb.BASIS}, "Offset Terms": sw(opt.offsets),
        "Regression": g.choice(list(fb.REGRESSIONS), 3), "Max Terms": g.integer(opt.max_terms),
        "Nonnegative Weights": sw(opt.nonnegative),
        "Cross-Validation": g.choice(list(fb.VALIDATIONS), 0 if len(cases) > 1 else 1),
        "Working Directory": g.file_path(WORK), "Case Name": g.text(opt.name)}, "Aero Fit")
    return g, list(B.values()), fit


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="*")
    ap.add_argument("--basis", default=",".join(BASIS))
    ap.add_argument("--max-terms", type=int, default=0)
    ap.add_argument("--nonnegative", action="store_true")
    ap.add_argument("--no-offsets", dest="offsets", action="store_false")
    ap.add_argument("--name", default="aero_fit")
    opt = ap.parse_args(argv)
    opt.basis = opt.basis.split(",")
    names = opt.variants
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    variants = {}
    for v in names or ("round", "trapezoid"):
        got = write_reference(v)
        if got:
            variants[v] = got
            print(f"{v}: reference on Mach {', '.join(f'{m:g}' for m in got[1])}")
        else:
            print(f"{v}: fewer than two complete Mach numbers, skipped")
    g, blocks, fit = build(variants, opt)
    _, log, dt = rk.run(g, blocks, fit, "text", f"{WORK}/{opt.name}.ntop", timeout=5400, settle=20)
    print(f"{dt:.0f} s")
    for line in log.splitlines():
        if "[E]" in line:
            print(line[:300])
    recipe = f"{WORK}/{opt.name}.ntvsp.recipe.json"
    if os.path.exists(recipe):
        r = json.load(open(recipe))
        for c, v in r["coefficients"].items():
            terms = " + ".join(f"{t['weight']:.3g} {t['method'] or 'offset'}" + ("" if t["basis"] == "1" else
                                                                                f" x {t['basis']}") for t in v["terms"])
            e = v["errors"]
            print(f"{c}: {terms}\n    RMS fit {e['fit']['rmse']:.3g}, cross-validated {e['cross_validated']['rmse']:.3g},"
                  f" sum of methods {e['sum_of_methods']['rmse']:.3g}")


if __name__ == "__main__":
    main(sys.argv[1:])
