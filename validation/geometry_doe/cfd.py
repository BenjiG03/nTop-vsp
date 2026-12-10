"""Inviscid SU2 on the geometry DoE vehicles (vehicles.py), with hypanel's SU2 chain as the rocket studies.

    sh build/py.sh validation/geometry_doe/cfd.py all [names]       # mesh then run each vehicle's conditions
    sh build/py.sh validation/geometry_doe/cfd.py mesh|run [names]
    sh build/py.sh validation/geometry_doe/cfd.py collect            # results/su2.json

Mesh as the trapezoid study (3 mm tolerance and wall edge, graded at 0.3 to 100 mm, 20 deg far-field cone), its
start radius and offset scaled with d / 54 mm. The body runs on past the base to a closed tail; forces from x < L only.
Fin faces lie outside the body's own field. SU2: second-order HLLC, 300 iterations, 14 ranks at below-normal priority
(the round rocket's settings). Coefficients on Sref = pi d^2 / 4, moments about the nose tip over d, nose-up positive.
Meshes and runs go to runs/geometry_doe (git-ignored).
"""
from __future__ import annotations

import glob
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vehicles as vh  # noqa: E402
import rocket as rk  # noqa: E402

_spec = importlib.util.spec_from_file_location("rocket_cfd", os.path.join(os.path.dirname(HERE), "rocket_methods",
                                                                          "cfd.py"))
base = importlib.util.module_from_spec(_spec)  # the round rocket's SU2 driver: solve, history
_spec.loader.exec_module(base)
from ntopfile import NONE, Graph, save_host  # noqa: E402
from vsp_ntop import ntopcl  # noqa: E402

su2 = base.su2
CFD = os.path.join(rk.ROOT, "runs", "geometry_doe")
MM = 1e-3
L, A = rk.LENGTH, rk.ANGLE
ITERS, RANKS = 300, 14
OUT = os.path.join(HERE, "results", "su2.json")
ntopcl.MEMORY_CAP_GB = 16.0


def _graded(g, field, near_mm, rate, name):
    dist = g.block("abs<real_field>", "real_field", [field], name + " |d|", top=False, units=L)
    scaled = g.block("multiply<real_field,real_field>", "real_field", [g.real(rate), dist], name + " rate", top=False,
                     units=L)
    return g.block("add<real_field,real_field>", "real_field", [g.real(near_mm * MM, L), scaled], name, top=False,
                   units=L)


def _min(g, a, b, name):
    return g.block("min<real_field,real_field>", "real_field", [a, b], name, top=False, units=L)


def tag(v):
    return f"{v.name}_t3_h3"


def mesh(v, tol_mm=3.0, edge_mm=3.0, half_angle=20.0, far_mm=100.0, rate=0.3, growth=1.2, fin_ratio=0.6):
    """The nTop CFD mesh, exported as Fluent .msh; returns True when written."""
    path = os.path.join(CFD, tag(v) + ".msh")
    if os.path.exists(path):
        return True
    k = v.diameter / 54.0
    g = Graph()
    body = vh.body(g, v, cfd=True)
    fins = vh.fins(g, v, inner_fraction=0.75)
    solid = rk.boolean(g, "union", [body] + fins, "Vehicle")
    x0, x1 = -40.0 * k, v.cfd_tail[1] + 60.0 * k
    r0 = 40.0 * k
    r1 = r0 + (x1 - x0) * math.tan(math.radians(half_angle))
    outer = g.block("cone<point,point,real,real>", "cone", [g.point(x0, 0, 0), g.point(x1, 0, 0), g.real(r0 * MM, L),
                                                           g.real(r1 * MM, L)], "Far Field")
    items = g.block("core.list<implicit>", "list<implicit>", [solid], top=False)
    domain = g.block("boolean_subtract<blend_enum,real_field,implicit,list<implicit>>[5.44.0]", "implicit",
                     [g.enum("blend_enum", 0), g.real(0.0, L), outer, items], "Fluid Domain")
    surface = g.block("implicit_to_mesh<implicit,real,real,bool,bool>[2.5.0]", "mesh",
                      [domain, g.real(tol_mm * MM, L), NONE, g.boolean(True), g.boolean(False)], "Source Surface")
    edge = _min(g, g.real(far_mm * MM, L), _graded(g, solid, edge_mm, rate, "From Body"), "Edge A")
    tip = g.block("sphere<point,real>", "sphere", [g.point(0, 0, 0), g.real(0.001 * MM, L)], "Tip", top=False)
    edge = _min(g, edge, _graded(g, tip, 0.25 * edge_mm, 0.03, "From Tip"), "Edge B")
    edge = _min(g, edge, _graded(g, rk.boolean(g, "union", fins, "Fins", top=False), fin_ratio * edge_mm, rate,
                                 "From Fins"), "Edge C")
    remesh = g.block(
        "vki_parallel_remesh_surfmesh<mesh,real_field,surface_mesh_shape_enum,real,real,real,real,real,real,integer>",
        "mesh", [surface, edge, g.enum("surface_mesh_shape_enum", 0), g.real(0.35, A), g.real(growth), g.real(0.14, A),
                 g.real(0.1 * edge_mm * MM, L), g.real(0.0, L), g.real(0.0, L), g.integer(ntopcl.MAX_THREADS)],
        "Remeshed Surface")
    volume = g.block("vki_volume_mesh<mesh,real_field,real,list<point>>[1.2.0]", "volume_mesh",
                     [remesh, edge, g.real(growth), NONE], "Volume Mesh")
    fe = g.block("fe_volume_mesh<volume_mesh,geometric_order_enum>", "fe_mesh",
                 [volume, g.enum("geometric_order_enum", 0)], "FE Mesh")
    select = g.block("fe_boundary_by_implicit<fe_mesh,fe_boundary_enum,implicit,bool,real,text>[5.52.0]", "fe_boundary",
                     [fe, g.enum("fe_boundary_enum", 2), solid, g.boolean(False), g.real(max(1.0, tol_mm) * MM, L),
                      g.text("Wall Faces")], "Wall Faces")
    wall = g.block("cfd_boundary_on_fe_mesh<boundary,cfd_boundary_enum,text>", "cfd_boundary",
                   [select, g.enum("cfd_boundary_enum", 1), g.text("wall")], "Wall")
    walls = g.block("core.list<cfd_boundary>", "list<cfd_boundary>", [wall], top=False)
    os.makedirs(CFD, exist_ok=True)
    out = g.block("export_cfd_mesh<file_path,fe_mesh,unit_length_enum,list<cfd_boundary>,text>", "fe_mesh_file_data",
                  [g.file_path(path), fe, g.unit_length("mm"), walls, g.text("farfield")], "Export")
    nb = os.path.join(CFD, tag(v) + ".ntop")
    save_host(g, [], nb, output=out, output_type="fe_mesh_file_data")
    log, dt = run_capped(nb, os.path.join(CFD, tag(v) + ".log"), path)
    ok = os.path.exists(path) and os.path.getsize(path) > 0
    print(f"{v.name}: mesh {'written' if ok else 'FAILED'} ({dt:.0f} s)", flush=True)
    if not ok:
        print("\n".join(l[:240] for l in log.splitlines() if "[E]" in l)[:1500], flush=True)
    return ok


def run_capped(notebook, log_path, product, timeout=3600, settle=20):
    """ntopcl on ``notebook`` (no inputs) at below-normal priority on MAX_THREADS threads, stopped above the memory cap,
    at ``timeout`` or once ``product`` stops growing; returns (log text, seconds)."""
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as logf:
        p = subprocess.Popen([ntopcl.NTOPCL, "--trustnotebook", "-v", "2", "-m", str(ntopcl.MAX_THREADS), notebook],
                             stdout=logf, stderr=subprocess.STDOUT, env=rk.env(),
                             creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        last, stable = -1, 0
        while p.poll() is None and time.time() - t0 < timeout:
            time.sleep(2)
            used = ntopcl.working_set_gb(p.pid)
            if used > ntopcl.MEMORY_CAP_GB:
                logf.write(f"\n[E]: ntopcl used {used:.1f} GB (cap {ntopcl.MEMORY_CAP_GB:g} GB); stopped\n")
                break
            if os.path.exists(product):
                size = os.path.getsize(product)
                stable = stable + 1 if size == last and size > 0 else 0
                last = size
                if stable >= settle:
                    break
        if p.poll() is None:
            p.kill()
            p.wait()
    return open(log_path, encoding="utf-8", errors="replace").read(), time.time() - t0


def run_dir(v, mach, alpha):
    return os.path.join(CFD, f"run_{tag(v)}_M{mach:g}_a{alpha:g}")


def summarize(v, mach, alpha, npz):
    d = run_dir(v, mach, alpha)
    nodes, faces, cp = su2.read_surface(d, npz, mach)
    c, _, _, fx, fy, fz = su2.forces(nodes, faces, cp)
    ratio = su2.AREF_MM2 / v.sref_mm2  # forces() divides by the 54 mm rocket's area
    fx, fy, fz = fx * ratio, fy * ratio, fz * ratio
    x, z = c[:, 0], c[:, 2]
    keep = x < v.length
    fin = keep & (v.body_field(c, cfd=True) > 0.3)
    my = (z * fx - x * fz) / v.diameter

    def coeffs(m):
        return {"CN": float(fz[m].sum()), "CA": float(fx[m].sum()), "CY": float(fy[m].sum()), "Cm": float(my[m].sum())}

    out = {"vehicle": v.name, "mach": mach, "alpha": alpha, **coeffs(keep),
           "regions": {"body": coeffs(keep & ~fin), "fins": coeffs(fin)}}
    out["x_cp_mm"] = -out["Cm"] * v.diameter / out["CN"] if abs(out["CN"]) > 1e-6 else None
    out.update(base.history(d))
    return out


def run(v):
    npz = su2.convert(tag(v))
    for mach, alpha in v.conditions:
        d = run_dir(v, mach, alpha)
        if os.path.exists(os.path.join(d, "summary.json")):
            continue
        t0 = time.time()
        code = base.solve(d, tag(v), mach, alpha, ITERS, RANKS)
        try:
            s = summarize(v, mach, alpha, npz)
            json.dump(s, open(os.path.join(d, "summary.json"), "w"))
            print(f"{v.name} M{mach:g} a{alpha:g}: exit {code}, CN {s['CN']:.4f} CA {s['CA']:.4f} Cm {s['Cm']:.3f}, "
                  f"rms {s['rms_density']:.2f}, CL spread {s['CL_spread']:.1e} ({time.time() - t0:.0f} s)", flush=True)
        except Exception as exc:  # the run's log keeps what went wrong
            print(f"{v.name} M{mach:g} a{alpha:g}: exit {code}, post failed: {exc} ({time.time() - t0:.0f} s)",
                  flush=True)


def collect():
    runs = {}
    for path in sorted(glob.glob(os.path.join(CFD, "run_*", "summary.json"))):
        s = json.load(open(path))
        runs[f"{s['vehicle']}_M{s['mach']:g}_a{s['alpha']:g}"] = s
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"note": __doc__.strip().splitlines()[0], "runs": runs}, open(OUT, "w"))
    for k, s in runs.items():
        print(f"{k:16s} CN {s['CN']:7.4f} CA {s['CA']:.4f} Cm {s['Cm']:8.3f} it {s['iterations']} "
              f"CL spread {s['CL_spread']:.1e}")


if __name__ == "__main__":
    what, names = sys.argv[1], sys.argv[2:]
    su2.CFD = CFD
    chosen = [v for v in vh.load() if not names or v.name in names]
    if what == "collect":
        collect()
    for v in chosen:
        if what in ("mesh", "all") and not mesh(v):
            continue
        if what in ("run", "all"):
            run(v)
