"""Inviscid SU2 reference for the round hobby rocket: Mach 1.5-6 x alpha 0-12, beta 0.

    .venv/Scripts/python validation/rocket_methods/cfd.py run [iterations ranks]   # missing runs only
    .venv/Scripts/python validation/rocket_methods/cfd.py collect                   # results/su2.json

Mesh: hypanel's rocket_t3_h3 (build_cfd.py rocket 3 3 20 100 0.3), copied to runs/rocket_methods/su2. Its tail
runs on past the base, so forces are from x < 1200 mm (no base). Second-order HLLC via hypanel's run_su2 config, SU2 at
below-normal priority. Coefficients on Sref = pi 54^2/4 mm^2; Cm about the nose tip over 54 mm, nose-up positive.
Regions: nose (x < 270), tube, and fins +y, -y, +z, -z (faces beyond r = 27.3 mm).
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "hypanel", "validation", "rocket", "su2"))
import run_su2 as su2  # noqa: E402

CFD = os.path.join(ROOT, "runs", "rocket_methods", "su2")
su2.CFD = CFD
TAG = "rocket_t3_h3"
MACHS = (6.0, 5.0, 4.0, 3.0, 2.0, 1.5)
ALPHAS = (0.0, 2.0, 4.0, 8.0, 12.0)
D, NOSE, X_END = 54.0, 270.0, 1200.0
OUT = os.path.join(HERE, "results", "su2.json")


def run_dir(mach, alpha):
    return os.path.join(CFD, f"run_{TAG}_M{mach:g}_a{alpha:g}")


def solve(d, mesh, mach, alpha, iters, ranks):
    """run_su2.run in ``d`` on ``mesh`` (a .su2 one folder up), with mpiexec at below-normal priority."""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "case.cfg"), "w") as f:
        f.write(su2.CFG.format(mach=mach, alpha=alpha, iters=iters, mesh=mesh, cfl=1.0, cflmax=40.0, muscl="YES",
                               restart="NO", scheme="HLLC", limiter="VENKATAKRISHNAN",
                               gradient="WEIGHTED_LEAST_SQUARES"))
    with open(os.path.join(d, "su2.log"), "w") as log:
        p = subprocess.run([su2.MPI, "-priority", "1", "-n", str(ranks), su2.SU2, "case.cfg"], cwd=d, stdout=log,
                           stderr=subprocess.STDOUT)
    return p.returncode


def history(d, last=50):
    """Iterations, final log rms density, and the CL / CMy spread over the last ``last`` iterations."""
    rows = [l.split(",") for l in open(os.path.join(d, "history.csv")).read().splitlines()]
    head = [h.strip().strip('"') for h in rows[0]]
    v = np.array([[float(x) for x in r] for r in rows[1:] if len(r) == len(head)])
    col = {h: i for i, h in enumerate(head)}
    tail = v[-last:]
    return {"iterations": len(v), "rms_density": float(v[-1, col["rms[Rho]"]]),
            "CL_spread": float(np.ptp(tail[:, col["CL"]])), "CMy_spread": float(np.ptp(tail[:, col["CMy"]]))}


def summarize(mach, alpha):
    d = run_dir(mach, alpha)
    nodes, faces, cp = su2.read_surface(d, os.path.join(CFD, TAG + ".npz"), mach)
    c, _, _, fx, fy, fz = su2.forces(nodes, faces, cp)
    x, y, z = c.T
    keep = x < X_END
    fin = keep & (np.hypot(y, z) > su2.RAD + 0.3)
    my = (z * fx - x * fz) / D
    side = np.abs(y) > np.abs(z)
    regions = {"nose": keep & ~fin & (x < NOSE), "tube": keep & ~fin & (x >= NOSE),
               "fin +y": fin & side & (y > 0), "fin -y": fin & side & (y < 0),
               "fin +z": fin & ~side & (z > 0), "fin -z": fin & ~side & (z < 0)}

    def coeffs(m):
        return {"CN": float(fz[m].sum()), "CA": float(fx[m].sum()), "CY": float(fy[m].sum()), "Cm": float(my[m].sum())}

    out = {"mach": mach, "alpha": alpha, **coeffs(keep), "regions": {k: coeffs(m) for k, m in regions.items()}}
    out["x_cp_mm"] = -out["Cm"] * D / out["CN"] if abs(out["CN"]) > 1e-6 else None
    edges = np.arange(0.0, X_END + 1e-6, 10.0)
    body = keep & ~fin
    out["edges_mm"] = edges.tolist()
    out["per_mm"] = {f"{q} {k}": np.round(np.histogram(x[m], bins=edges, weights=w[m])[0] / 10.0, 8).tolist()
                     for q, w in (("CN", fz), ("CA", fx)) for k, m in (("body", body), ("fins", fin))}
    out.update(history(d))
    return out


def run(iters=300, ranks=14):
    su2.convert(TAG)
    for m in MACHS:
        for a in ALPHAS:
            d = run_dir(m, a)
            if os.path.exists(os.path.join(d, "summary.json")):
                continue
            t0 = time.time()
            code = solve(d, TAG, m, a, iters, ranks)
            try:
                s = summarize(m, a)
                json.dump(s, open(os.path.join(d, "summary.json"), "w"))
                print(f"M{m:g} a{a:g}: exit {code}, CN {s['CN']:.4f} CA {s['CA']:.4f} Cm {s['Cm']:.3f}, "
                      f"rms {s['rms_density']:.2f}, CL spread {s['CL_spread']:.1e} ({time.time() - t0:.0f} s)",
                      flush=True)
            except Exception as exc:
                print(f"M{m:g} a{a:g}: exit {code}, post failed: {exc} ({time.time() - t0:.0f} s)", flush=True)


def collect():
    runs = {}
    for path in sorted(glob.glob(os.path.join(CFD, f"run_{TAG}_M*_a*", "summary.json"))):
        s = json.load(open(path))
        runs[f"M{s['mach']:g}_a{s['alpha']:g}"] = s
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"mesh": TAG, "note": __doc__.strip().splitlines()[0], "runs": runs}, open(OUT, "w"))
    for k, s in runs.items():
        print(f"{k:10s} CN {s['CN']:7.4f} CA {s['CA']:.4f} Cm {s['Cm']:8.3f} it {s['iterations']} "
              f"CL spread {s['CL_spread']:.1e}")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "run":
        run(*(int(v) for v in sys.argv[2:]))
    elif what == "collect":
        collect()
