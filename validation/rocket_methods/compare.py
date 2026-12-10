"""nTop_vsp methods (methods.py) against inviscid SU2 (cfd.py, results/su2.json), body and fins apart.

    .venv/Scripts/python validation/rocket_methods/compare.py      # results/compare.{json,txt}

SU2 body = nose + tube, so it includes the fins' carry-over onto the tube; "body fwd" is the body ahead of the fin
root (x < 1040 mm), which no method here models differently. SU2 fins = all four exposed fins. VSPAERO: inviscid
columns (CFiz, CFix, CMiy). x_cp in mm from the nose tip.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import cfd  # noqa: E402
import methods  # noqa: E402

FIN_ROOT_MM = 1040.0
LOCAL = {"tw": "Tangent Wedge", "tc": "Tangent Cone", "tws": "TW + Shadow", "tcs": "TC + Shadow",
         "newt": "Mod. Newtonian", "se": "Shock-Expansion"}
BODY = {**LOCAL, "sbt": "Slender Body"}
FINS = {**LOCAL, "vlm": "VSPAERO VLM"}
OUT = os.path.join(HERE, "results")


def table(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [{k.strip(): v for k, v in r.items()} for r in rows]


def key(m, a):
    return f"M{float(m):g}_a{float(a):g}"


def coefficients(case, variant="round"):
    out = {}
    for r in table(f"{methods.work(variant)}/{case}.ntvsp.coefficients.csv"):
        out[key(r["Mach"], r["AoA"])] = {q: float(r[q]) for q in ("CN", "CA", "Cm")}
    return out


def vlm(variant="round"):
    out = {}
    for m in methods.VARIANTS[variant][2]:
        path = f"{methods.work(variant)}/vlm_fins_M{m:g}.ntvsp.polar.csv"
        if not os.path.exists(path):
            continue
        for r in table(path):
            if abs(float(r["Beta"])) < 1e-9:
                out[key(r["Mach"], r["AoA"])] = {"CN": float(r["CFiz"]), "CA": float(r["CFix"]),
                                                 "Cm": float(r["CMiy"])}
    return out


def su2_parts(s):
    reg = s["regions"]
    body = {q: reg["nose"][q] + reg["tube"][q] for q in ("CN", "CA", "Cm")}
    fins = {q: sum(reg[f"fin {k}"][q] for k in ("+y", "-y", "+z", "-z")) for q in ("CN", "CA", "Cm")}
    x = np.array(s["edges_mm"])
    mid, fwd = 0.5 * (x[1:] + x[:-1]), x[1:] <= FIN_ROOT_MM
    cn = np.array(s["per_mm"]["CN body"]) * 10.0
    ca = np.array(s["per_mm"]["CA body"]) * 10.0
    body_fwd = {"CN": float(cn[fwd].sum()), "CA": float(ca[fwd].sum()),
                "Cm": float(-(mid[fwd] * cn[fwd]).sum() / cfd.D)}
    return body, body_fwd, fins


def x_cp(c):
    return -c["Cm"] * cfd.D / c["CN"] if abs(c["CN"]) > 1e-4 else None


def main():
    su2 = json.load(open(cfd.OUT))["runs"]
    res = {"body": {n: coefficients(f"{k}_body") for k, n in BODY.items()},
           "fins": {n: (vlm() if k == "vlm" else coefficients(f"{k}_fins")) for k, n in FINS.items()}}
    rows, lines = [], []
    for part, names in (("body", BODY), ("fins", FINS)):
        lines.append(f"\n=== {part}: SU2, then each method as CN error %, CA error %, x_cp shift mm ===")
        lines.append(f"{'case':10s} {'SU2 CN':>7s} {'CA':>7s} {'xcp':>5s}" + (f" {'fwd CN':>7s}" if part == "body"
                                                                              else "") +
                     "".join(f" | {n[:14]:>20s}" for n in names.values()))
        for k in sorted(su2, key=lambda k: (su2[k]["mach"], su2[k]["alpha"])):
            body, fwd, fins = su2_parts(su2[k])
            ref = body if part == "body" else fins
            xr = x_cp(ref)
            line = f"{k:10s} {ref['CN']:7.4f} {ref['CA']:7.4f} {'-' if xr is None else round(xr):>5}"
            if part == "body":
                line += f" {fwd['CN']:7.4f}"
            for n in names.values():
                c = res[part][n].get(k)
                if c is None:
                    line += f" | {'-':>20s}"
                    continue
                dn = 100 * (c["CN"] / ref["CN"] - 1) if abs(ref["CN"]) > 1e-3 else None
                da = 100 * (c["CA"] / ref["CA"] - 1) if abs(ref["CA"]) > 1e-4 else None
                xc = x_cp(c)
                dx = xc - xr if xc is not None and xr is not None else None
                rows.append({"part": part, "case": k, "mach": su2[k]["mach"], "alpha": su2[k]["alpha"], "method": n,
                             **{f"{q}": c[q] for q in ("CN", "CA", "Cm")},
                             **{f"su2_{q}": ref[q] for q in ("CN", "CA", "Cm")},
                             **({f"su2_fwd_{q}": fwd[q] for q in ("CN", "CA", "Cm")} if part == "body" else {})})
                fmt = lambda v, f: "-" if v is None else format(v, f)  # noqa: E731
                line += f" | {fmt(dn, '+6.0f')}% {fmt(da, '+5.0f')}% {fmt(dx, '+5.0f')}"
            lines.append(line)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, "compare.json"), "w"), indent=0)
    text = "\n".join(lines)
    open(os.path.join(OUT, "compare.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
