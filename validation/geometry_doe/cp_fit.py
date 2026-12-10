"""Cp-level fit on the geometry DoE: SU2 surface Cp from local-inclination Cp and circumferential terms, integrated to
CN, CA and Cm, so one Cp model gives all three.

    sh build/py.sh validation/geometry_doe/cp_fit.py [--rebuild] [--merge]   # results/cp_fit.json; --merge: into learning.*

Faces: SU2's wall triangles with x < L (the force region), body or fin as cfd.summarize splits them; n the face's
outward normal, V the wind, s = -n.V = sin(delta). Features, per region and each times (1, 1/beta), beta =
sqrt(M^2 - 1): 1, s, Modified Newtonian Cp, tangent wedge and tangent cone Cp (Prandtl-Meyer leeward) split into
windward and leeward parts, and the circumferential terms from turning the face about the body axis (x):
d1 = ds/dphi = -(e_x x n).V and d2 = d^2 s/dphi^2 = n_r.V (n_r the normal's radial part): d2, d2 max(s, 0), d1^2.
Fit: ridge on area-weighted Cp (each run's faces weighted by area / Sref), strength by leave-one-vehicle-out inside
the training runs. Learning curve as learning.py (same held-out vehicles and revealed runs): the revealed runs' faces
join the training set. Each run reduces to Gram sums and the features' force integrals, cached in
runs/geometry_doe/cp_fit_cache.npz.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cfd  # noqa: E402
import learning as lc  # noqa: E402
import vehicles as vh  # noqa: E402
from vsp_ntop import aerofit as af  # noqa: E402
from vsp_ntop import run_local_inclination as rm  # noqa: E402
from vsp_ntop.geometry import wind_axes  # noqa: E402

CACHE = os.path.join(cfd.CFD, "cp_fit_cache.npz")
OUT = os.path.join(HERE, "results", "cp_fit")
FEATURES = ("1", "s", "Newtonian", "wedge windward", "wedge leeward", "cone windward", "cone leeward", "d2",
            "d2 s+", "d1^2")
BASES = ("1", "1/beta")
REGIONS = ("body", "fin")
COLUMNS = [f"{r}: {f} x {b}" for r in REGIONS for f in FEATURES for b in BASES]
TARGETS = ("CN", "CA", "Cm")


def features(normal, mach, alpha):
    """(faces x FEATURES) at one condition; normals (n, 3) in body axes (x aft, z up)."""
    V = wind_axes(alpha, 0.0)[0]
    s = -(normal @ V)
    c = {"Mach": mach, "AoA": alpha, "Beta": 0.0}
    wedge = rm.face_cp(normal, None, c, "modified", method="tangent_wedge")
    cone = rm.face_cp(normal, None, c, "modified", method="tangent_cone")
    ex = np.array([1.0, 0.0, 0.0])
    d1 = -(np.cross(ex, normal) @ V)
    radial = normal - normal[:, :1] * ex
    d2 = radial @ V
    up = s > 0.0
    return np.column_stack([np.ones_like(s), s, rm.face_cp(normal, None, c, "modified"), np.where(up, wedge, 0.0),
                            np.where(up, 0.0, wedge), np.where(up, cone, 0.0), np.where(up, 0.0, cone), d2,
                            d2 * np.maximum(s, 0.0), d1 * d1])


def design(normal, fin, mach, alpha):
    """Faces x COLUMNS: each region's features times the Mach bases, zero on the other region."""
    f = features(normal, mach, alpha)
    beta = 1.0 / np.sqrt(mach * mach - 1.0)
    per = np.stack([f, f * beta], axis=2).reshape(len(f), -1)  # COLUMNS order: feature-major, then basis
    return np.concatenate([np.where(fin[:, None], 0.0, per), np.where(fin[:, None], per, 0.0)], axis=1)


def run_sums(v, mach, alpha):
    """One run: Gram G, X'Wcp, cp'Wcp, the features' CN, CA, Cm integrals (3 x columns) and SU2's own CN, CA, Cm."""
    npz = os.path.join(cfd.CFD, cfd.tag(v) + ".npz")
    nodes, faces, cp = cfd.su2.read_surface(cfd.run_dir(v, mach, alpha), npz, mach)
    p = nodes[faces]
    area = 0.5 * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])  # outward (into the fluid)
    c = p.mean(axis=1)
    keep = c[:, 0] < v.length
    c, area, cpf = c[keep], area[keep], cp[faces[keep]].mean(axis=1)
    fin = v.body_field(c, cfd=True) > 0.3
    a = np.linalg.norm(area, axis=1)
    X = design(area / a[:, None], fin, mach, alpha)
    w = a / v.sref_mm2
    force = -area / v.sref_mm2  # per unit Cp: (fx, fy, fz)
    moment = (c[:, 2] * force[:, 0] - c[:, 0] * force[:, 2]) / v.diameter
    loads = np.stack([force[:, 2], force[:, 0], moment])  # CN, CA, Cm per unit Cp
    return {"G": X.T @ (w[:, None] * X), "h": X.T @ (w * cpf), "c": float(w @ (cpf * cpf)), "F": loads @ X,
            "su2": loads @ cpf}


def build(rebuild=False):
    if os.path.isfile(CACHE) and not rebuild:
        d = np.load(CACHE)
        return {k: d[k] for k in d.files}
    runs = json.load(open(os.path.join(HERE, "results", "su2.json")))["runs"]
    by_name = {v.name: v for v in vh.load()}
    out = {k: [] for k in ("G", "h", "c", "F", "su2")}
    keys = sorted(runs)
    for i, key in enumerate(keys):
        r = runs[key]
        s = run_sums(by_name[r["vehicle"]], r["mach"], r["alpha"])
        for k in out:
            out[k].append(s[k])
        print(f"{i + 1}/{len(keys)} {key}: SU2 CN {s['su2'][0]:.4f} (summary {r['CN']:.4f}), CA {s['su2'][1]:.4f} "
              f"({r['CA']:.4f})", flush=True)
    data = {k: np.asarray(v) for k, v in out.items()}
    data["keys"] = np.array(keys)
    np.savez(CACHE, **data)
    return data


def ridge(data, rows, groups):
    """Weights for the runs ``rows``: RMS-scaled columns, strength by leave-one-vehicle-out on the Cp error."""
    G, h = data["G"][rows].sum(0), data["h"][rows].sum(0)
    scale = np.sqrt(np.maximum(np.diag(G), 1e-30))

    def solve(Gs, hs, lam):
        A = Gs / np.outer(scale, scale)
        return np.linalg.solve(A + lam * np.trace(A) / len(A) * np.eye(len(A)), hs / scale) / scale

    err = np.zeros(len(af.STRENGTHS))
    for g in np.unique(groups):
        tr, te = rows[groups != g], rows[groups == g]
        Gt, ht = data["G"][tr].sum(0), data["h"][tr].sum(0)
        Ge, he, ce = data["G"][te].sum(0), data["h"][te].sum(0), data["c"][te].sum()
        for i, lam in enumerate(af.STRENGTHS):
            w = solve(Gt, ht, lam)
            err[i] += w @ Ge @ w - 2.0 * w @ he + ce
    return solve(G, h, af.STRENGTHS[int(np.argmin(err))])


def learning_curve(data):
    group, *_ = lc.load()
    keys = list(data["keys"])
    runs = json.load(open(os.path.join(HERE, "results", "su2.json")))["runs"]
    assert keys == sorted(runs)
    y = np.array([[runs[k][t] for t in TARGETS] for k in keys])
    spread = y.std(axis=0)
    labels = list(dict.fromkeys(group.tolist()))
    curves, fitted = {t: [] for t in TARGETS}, {}
    for k in lc.REVEAL:
        errs = []
        for v in labels:
            rows = np.flatnonzero(group == v)
            for s in range(lc.SEEDS if k else 1):
                shown = np.random.default_rng(s).choice(rows, k, replace=False) if k else rows[:0]
                te = np.setdiff1d(rows, shown)
                tr = np.concatenate([np.flatnonzero(group != v), shown])
                w = ridge(data, tr, group[tr])
                p = data["F"][te] @ w  # runs x targets
                errs.append(np.sqrt(np.mean((p - y[te]) ** 2, axis=0)) / spread)
        med = np.median(np.array(errs), axis=0)
        for t, e in zip(TARGETS, med):
            curves[t].append(float(e))
        print(f"k={k}: " + "  ".join(f"{t} {e:.3f}" for t, e in zip(TARGETS, med)), flush=True)
    w = ridge(data, np.arange(len(keys)), group)
    fitted = {"weights": dict(zip(COLUMNS, map(float, w))),
              "integration_error": float(np.abs(data["su2"] - y).max())}
    return curves, fitted


if __name__ == "__main__":
    data = build("--rebuild" in sys.argv)
    curves, fitted = learning_curve(data)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"curves": curves, **fitted, "reveal": list(lc.REVEAL)}, open(OUT + ".json", "w"), indent=1)
    if "--merge" in sys.argv:
        res = json.load(open(lc.OUT + ".json"))
        for t in TARGETS:
            res["errors"][t]["cp-fit methods"] = curves[t]
        json.dump(res, open(lc.OUT + ".json", "w"), indent=1)
        lc.report(res)
        lc.plot(res)
    print(f"SU2 integration vs summaries: max {fitted['integration_error']:.2e}")
