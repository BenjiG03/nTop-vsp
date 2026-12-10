"""nTop_vsp methods (methods.py) against the earlier inviscid SU2 sets: hypanel's round rocket and fuselage alone
(hypanel/validation/data/su2_inviscid.json, normal force only) and the trapezoid-section rocket
(validation/noncircular/results/su2.json).

    sh build/py.sh validation/rocket_methods/prior.py     # results/prior.{json,txt}

Body = nose + tube (with the fins' carry-over onto the tube on the finned rockets); fins = the four exposed fins.
Per method: CN error (%) and x_cp shift (mm, + aft). Trapezoid CA is the total only: body + fins of one method.
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import cfd  # noqa: E402
import compare as c  # noqa: E402
import methods  # noqa: E402

PLAYGROUND = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
HYPANEL = os.path.join(PLAYGROUND, "hypanel", "validation", "data", "su2_inviscid.json")
TRAP = os.path.join(os.path.dirname(HERE), "noncircular", "results", "su2.json")
TRAP_XREF = 700.0
SAME = tuple(c.LOCAL.values())


def hypanel_part(run, names):
    x = np.array(run["edges"])
    mid = 0.5 * (x[1:] + x[:-1])
    cn = sum(np.array(run["rows"][n]) for n in names) * np.diff(x)
    return {"CN": float(cn.sum()), "Cm": float(-(mid * cn).sum() / cfd.D)}


def references():
    """(dataset, case, part) -> SU2 {CN, Cm about the nose tip, maybe CA}."""
    refs = {}
    runs = json.load(open(HYPANEL))["runs"]
    for name, r in runs.items():
        k = c.key(r["mach"], r["alpha"])
        if r["mesh"] == "rocket_t3_h3":
            refs[("rocket", k, "body")] = hypanel_part(r, ("nose", "tube"))
            refs[("rocket", k, "fins")] = hypanel_part(r, ("fin",))
        elif r["mesh"].startswith("body_t4"):
            refs[(f"fuselage {r['mesh'][-2:]}", k, "body")] = hypanel_part(r, ("nose", "tube"))
    for k, s in json.load(open(TRAP))["runs"].items():
        reg = s["regions"]

        def part(names):
            cn = sum(reg[n]["CN"] for n in names)
            return {"CN": cn, "Cm": sum(reg[n]["Cm"] for n in names) - TRAP_XREF * cn / cfd.D}  # to the nose tip

        refs[("trapezoid", k, "body")] = part(("nose", "tube", "tube at fins"))
        refs[("trapezoid", k, "fins")] = part(("fins",))
        refs[("trapezoid", k, "total")] = {"CN": s["CN"], "CA": s["CA"], "Cm": s["Cm"] - TRAP_XREF * s["CN"] / cfd.D}
    return refs


def predictions():
    out = {}
    for variant in methods.VARIANTS:
        body = {n: c.coefficients(f"{k}_body", variant) for k, n in c.BODY.items()}
        fins = {n: (c.vlm(variant) if k == "vlm" else c.coefficients(f"{k}_fins", variant)) for k, n in c.FINS.items()}
        total = {n: {k: {q: body[n][k][q] + fins[n][k][q] for q in ("CN", "CA", "Cm")} for k in body[n]}
                 for n in SAME}
        out[variant] = {"body": body, "fins": fins, "total": total}
    return out


def fmt(v, f):
    return "-" if v is None else format(v, f)


def main():
    refs, pred = references(), predictions()
    rows, lines = [], []
    order = ("rocket", "fuselage h2", "fuselage h4", "trapezoid")
    for ds in order:
        variant = "trapezoid" if ds == "trapezoid" else "round"
        for part in ("body", "fins", "total"):
            keys = sorted((k for d, k, p in refs if d == ds and p == part),
                          key=lambda k: (float(k.split("_")[0][1:]), float(k.split("_a")[1])))
            if not keys:
                continue
            names = list(pred[variant][part])
            lines.append(f"\n=== {ds}, {part}: SU2 CN, x_cp; per method CN err %, x_cp shift mm"
                         + (", CA err %" if part == "total" else "") + " ===")
            lines.append(f"{'case':10s} {'CN':>7s} {'x_cp':>5s}" + (f" {'CA':>6s}" if part == "total" else "")
                         + "".join(f" | {n:>20s}" for n in names))
            for k in keys:
                ref = refs[(ds, k, part)]
                xr = c.x_cp(ref)
                line = f"{k:10s} {ref['CN']:7.4f} {fmt(xr, '5.0f')}" + (f" {ref['CA']:6.4f}" if part == "total" else "")
                for n in names:
                    p = pred[variant][part][n].get(k)
                    if p is None:
                        line += f" | {'-':>20s}"
                        continue
                    dn = 100 * (p["CN"] / ref["CN"] - 1) if abs(ref["CN"]) > 0.02 else None
                    xp = c.x_cp(p)
                    dx = xp - xr if xp is not None and xr is not None and abs(ref["CN"]) > 0.02 else None
                    da = 100 * (p["CA"] / ref["CA"] - 1) if part == "total" else None
                    rows.append({"dataset": ds, "part": part, "case": k, "method": n, "cn_err_pct": dn,
                                 "xcp_shift_mm": dx, "ca_err_pct": da, "su2": ref, "method_values": p})
                    line += f" | {fmt(dn, '+6.0f')}% {fmt(dx, '+5.0f')}" + (f" {fmt(da, '+5.0f')}%" if part == "total"
                                                                           else " " * 7)
                lines.append(line)
    lines.append("\n=== mean |CN err| % (mean |x_cp shift| mm), cases with |CN| > 0.02 ===")
    for ds in order:
        for part in ("body", "fins"):
            sel = [r for r in rows if r["dataset"] == ds and r["part"] == part and r["cn_err_pct"] is not None]
            if not sel:
                continue
            parts = []
            for n in dict.fromkeys(r["method"] for r in sel):
                e = [abs(r["cn_err_pct"]) for r in sel if r["method"] == n]
                x = [abs(r["xcp_shift_mm"]) for r in sel if r["method"] == n and r["xcp_shift_mm"] is not None]
                parts.append(f"{n} {np.mean(e):.0f}% ({np.mean(x):.0f} mm)")
            lines.append(f"{ds:12s} {part:5s} " + "; ".join(parts))
    os.makedirs(c.OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(c.OUT, "prior.json"), "w"), indent=0)
    text = "\n".join(lines)
    open(os.path.join(c.OUT, "prior.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
