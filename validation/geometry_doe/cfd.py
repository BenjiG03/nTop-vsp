"""Inviscid SU2 on the geometry DoE vehicles (vehicles.py), with hypanel's SU2 chain as the rocket studies.

    sh build/py.sh validation/geometry_doe/cfd.py all [names]       # mesh then run each vehicle's conditions
    sh build/py.sh validation/geometry_doe/cfd.py mesh|run [names]
    sh build/py.sh validation/geometry_doe/cfd.py collect            # results/su2.json
    sh build/py.sh validation/geometry_doe/cfd.py batch HOURS        # all vehicles until the deadline, meshing ahead
    GEOMETRY_DOE_SET=2 ...                                           # set 2: runs/geometry_doe_2, results/su2_2.json

Mesh as the trapezoid study (3 mm tolerance and wall edge, graded at 0.3 to 100 mm, 20 deg far-field cone), its
start radius and offset scaled with d / 54 mm; new meshes fillet the fins (RETRIES). The body runs on past the base
to a closed tail; forces from x < L only.
Fin faces lie outside the body's own field. SU2: second-order HLLC, 300 iterations, 14 ranks at below-normal priority
(the round rocket's settings). Coefficients on Sref = pi d^2 / 4, moments about the nose tip over d: Cm nose-up, Cl
about +x, Cn about +z (x aft, z up). Per fin (set 2): its coefficients and Ch, the moment about its hinge line (span
axis through the hinge) over Sref d, positive in the sense of positive deflection. Meshes and runs go to
runs/geometry_doe[_SET] (git-ignored).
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
CFD = os.path.join(rk.ROOT, "runs", "geometry_doe" + vh.SUFFIX)
MM = 1e-3
L, A = rk.LENGTH, rk.ANGLE
ITERS, RANKS = 300, 14
OUT = os.path.join(HERE, "results", f"su2{vh.SUFFIX}.json")
ntopcl.MEMORY_CAP_GB = 24.0  # the largest set-2 vehicle (w12) needs more than 16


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


def surface(g, v, tol_mm=3.0, edge_mm=3.0, half_angle=20.0, far_mm=100.0, rate=0.3, growth=1.2, fin_ratio=0.6,
            fillet_mm=0.0, roll_deg=0.0):
    """The fluid domain's remeshed boundary, its edge-length field and the vehicle solid (fins filleted to the body
    with ``fillet_mm`` > 0), all turned by ``roll_deg`` about x."""
    k = v.diameter / 54.0
    body = vh.body(g, v, cfd=True)
    fins = vh.fins(g, v)
    if fillet_mm:
        solid = vh.fillet(g, body, rk.boolean(g, "union", fins, "Fin Set", top=False), v, fillet_mm)
    else:
        solid = rk.boolean(g, "union", [body] + fins, "Vehicle")
    if roll_deg:
        def turn(item, name):
            return g.block("rotate<spatial3d,point,vector,real>[1.1.0]", "implicit",
                           [item, g.point(0, 0, 0), g.vector(1, 0, 0), g.real(float(np.radians(roll_deg)), A)], name,
                           top=False)
        solid = turn(solid, "Vehicle Rolled")
        fins = [turn(rk.boolean(g, "union", fins, "Fin Set Unrolled", top=False), "Fins Rolled")]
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
    return remesh, edge, solid


def mesh(v, tol_mm=3.0, edge_mm=3.0, half_angle=20.0, far_mm=100.0, rate=0.3, growth=1.2, fin_ratio=0.6,
         fillet_mm=0.0, roll_deg=0.0):
    """The nTop CFD mesh, exported as Fluent .msh, its settings in <tag>.mesh.json; returns True when written."""
    path = os.path.join(CFD, tag(v) + ".msh")
    if os.path.exists(path):
        return True
    g = Graph()
    remesh, edge, solid = surface(g, v, tol_mm, edge_mm, half_angle, far_mm, rate, growth, fin_ratio, fillet_mm,
                                  roll_deg)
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
    print(f"{v.name}: mesh {'written' if ok else 'FAILED'} ({dt:.0f} s, edge {edge_mm:g}, fillet {fillet_mm:g} mm, "
          f"fins x{fin_ratio:g})",
          flush=True)
    if ok:
        json.dump({"tol_mm": tol_mm, "edge_mm": edge_mm, "fillet_mm": fillet_mm, "fin_ratio": fin_ratio,
                   "roll_deg": roll_deg}, open(path[:-4] + ".mesh.json", "w"))
    if not ok:
        print("\n".join(l[:240] for l in log.splitlines() if "[E]" in l)[:1500], flush=True)
    return ok


# (tolerance, wall edge, fin fillet) mm and fin edge / wall edge. The remesher tears slivers or crosses triangles at the
# fins' knife edges: the fillet (vehicles.fillet, at most 0.75 mm deep) closes the root's, finer fin triangles the
# deflected trailing edge's. A finer tolerance passes the memory cap.
RETRIES = ((3.0, 3.0, 3.0, 0.4), (3.0, 3.0, 3.0, 0.3), (3.0, 2.6, 3.0, 0.4))


def mesh_roll(v):
    """Roll that puts the first fin on +y: the mesher's grid is axis-aligned and tears diagonal knife edges."""
    return -(v.fin_roll_deg % (360.0 / v.fin_count))


def mesh_retry(v):
    """mesh() at each RETRIES setting until one writes, rolled by mesh_roll (convert unrolls the nodes)."""
    for tol, edge, fillet, fin_ratio in RETRIES:
        if mesh(v, tol_mm=tol, edge_mm=edge, fillet_mm=fillet, fin_ratio=fin_ratio, roll_deg=mesh_roll(v)):
            return True
    return False


_parse_msh = su2.msh2su2.parse_msh


def _parse_unrolled(path):
    """msh2su2.parse_msh, with a rolled mesh's nodes (<tag>.mesh.json roll_deg) turned back to the vehicle's axes."""
    nodes, zones, names, n_cells = _parse_msh(path)
    settings = path[:-4] + ".mesh.json"
    roll = json.load(open(settings)).get("roll_deg", 0.0) if os.path.exists(settings) else 0.0
    if roll:
        c, s = np.cos(np.radians(-roll)), np.sin(np.radians(-roll))
        y, z = nodes[:, 1].copy(), nodes[:, 2].copy()
        nodes = nodes.copy()
        nodes[:, 1], nodes[:, 2] = c * y - s * z, s * y + c * z
    return nodes, zones, names, n_cells


su2.msh2su2.parse_msh = _parse_unrolled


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
    x, y, z = c.T
    keep = x < v.length
    fin = keep & (v.body_field(c, cfd=True) > 0.3)
    my = (z * fx - x * fz) / v.diameter
    mx = (y * fz - z * fy) / v.diameter
    mz = (x * fy - y * fx) / v.diameter

    def coeffs(m):
        return {"CN": float(fz[m].sum()), "CA": float(fx[m].sum()), "CY": float(fy[m].sum()), "Cm": float(my[m].sum()),
                "Cl": float(mx[m].sum()), "Cn": float(mz[m].sum())}

    out = {"vehicle": v.name, "mach": mach, "alpha": alpha, **coeffs(keep),
           "regions": {"body": coeffs(keep & ~fin), "fins": coeffs(fin)}}
    angles = v.fin_angles()
    phi = np.array([a for a, _ in angles])
    gap = np.abs((np.degrees(np.arctan2(z, y))[:, None] - phi[None] + 180.0) % 360.0 - 180.0)
    nearest = np.argmin(gap, axis=1)
    out["fins"] = []
    for k, (p, delta) in enumerate(angles):
        m = fin & (nearest == k)
        e = np.array([0.0, np.cos(np.radians(p)), np.sin(np.radians(p))])
        arm = c - np.array([v.hinge_x, 0.0, 0.0])
        ch = np.cross(arm[m], np.column_stack([fx[m], fy[m], fz[m]])) @ e / v.diameter
        out["fins"].append({"phi": p, "delta": delta, **coeffs(m), "Ch": float(ch.sum())})
    out["x_cp_mm"] = -out["Cm"] * v.diameter / out["CN"] if abs(out["CN"]) > 1e-6 else None
    settings = os.path.join(CFD, tag(v) + ".mesh.json")
    out["mesh"] = json.load(open(settings)) if os.path.exists(settings) else {"tol_mm": 3.0, "edge_mm": 3.0, "fillet_mm": 0.0, "fin_ratio": 0.6}
    out.update(base.history(d))
    return out


def done(v, mach, alpha):
    return os.path.exists(os.path.join(run_dir(v, mach, alpha), "summary.json"))


def run_case(v, mach, alpha, run_s=None):
    """SU2 on one condition, summarised into its run folder."""
    npz = su2.convert(tag(v))
    d = run_dir(v, mach, alpha)
    t0 = time.time()
    code = base.solve(d, tag(v), mach, alpha, ITERS, RANKS)
    try:
        s = summarize(v, mach, alpha, npz)
        json.dump(s, open(os.path.join(d, "summary.json"), "w"))
        print(f"{v.name} M{mach:g} a{alpha:g}: exit {code}, CN {s['CN']:.4f} CA {s['CA']:.4f} Cm {s['Cm']:.3f}, "
              f"rms {s['rms_density']:.2f}, CL spread {s['CL_spread']:.1e} ({time.time() - t0:.0f} s)", flush=True)
    except Exception as exc:  # the run's log keeps what went wrong
        print(f"{v.name} M{mach:g} a{alpha:g}: exit {code}, post failed: {exc} ({time.time() - t0:.0f} s)", flush=True)
    if run_s is not None:
        run_s[0] = max(run_s[0], time.time() - t0)


def run(v, deadline=None, run_s=None):
    """SU2 on each of ``v``'s conditions not yet summarised; none started that would end after ``deadline``."""
    for mach, alpha in v.conditions:
        if done(v, mach, alpha):
            continue
        if deadline and run_s and time.time() + 1.2 * run_s[0] > deadline:
            print(f"{v.name} M{mach:g} a{alpha:g}: skipped, deadline", flush=True)
            continue
        run_case(v, mach, alpha, run_s)


def extra(vs):
    """A grid point beyond the design for the meshed vehicle with the fewest runs: the one farthest (unit Mach, alpha
    box) from those it has; None when every meshed vehicle has the whole grid."""
    alphas = vh.ALPHAS if vh.SET == 1 else vh.ALPHAS2
    grid = np.array([(m, a) for m in vh.MACHS for a in alphas])
    unit = (grid - grid.min(axis=0)) / np.ptp(grid, axis=0)
    best = None
    for v in vs:
        if not os.path.exists(os.path.join(CFD, tag(v) + ".msh")):
            continue
        have = np.array([done(v, m, a) for m, a in grid])
        if have.all() or not have.any():
            continue
        gap = np.min(np.linalg.norm(unit[:, None] - unit[have][None], axis=2), axis=1)
        gap[have] = -1.0
        key = (have.sum(), -gap.max())
        if best is None or key < best[0]:
            best = (key, v, *map(float, grid[int(np.argmax(gap))]))
    return None if best is None else best[1:]


def batch(vs, hours):
    """Mesh and run every vehicle until ``hours`` from now. Meshes run in an ntopcl subprocess, the next vehicle's while
    SU2 runs the current one; while a mesh is awaited, SU2 runs extra grid points on meshed vehicles (extra). A failed
    mesh skips its vehicle; vehicles whose mesh failed before go last."""
    deadline = time.time() + 3600.0 * hours
    run_s = [400.0]
    mesher = {}

    def start_mesh(v):
        if v.name in mesher or os.path.exists(os.path.join(CFD, tag(v) + ".msh")) or time.time() + 1500 > deadline:
            return
        log = open(os.path.join(CFD, f"mesher_{v.name}.out"), "w")
        mesher[v.name] = subprocess.Popen([sys.executable, os.path.abspath(__file__), "mesh", v.name], stdout=log,
                                          stderr=subprocess.STDOUT, env=os.environ.copy())

    def await_mesh(v):
        while mesher[v.name].poll() is None:
            more = extra(vs) if time.time() + 1.2 * run_s[0] < deadline else None
            if more:
                run_case(*more, run_s=run_s)
                collect()
            else:
                time.sleep(30)

    os.makedirs(CFD, exist_ok=True)
    failed = [v for v in vs if os.path.exists(os.path.join(CFD, tag(v) + ".log"))
              and not os.path.exists(os.path.join(CFD, tag(v) + ".msh"))]
    vs = [v for v in vs if v not in failed] + failed  # earlier mesh failures last
    for i, v in enumerate(vs):
        if time.time() + run_s[0] > deadline:
            break
        start_mesh(v)
        if v.name in mesher:
            await_mesh(v)
        if i + 1 < len(vs):
            start_mesh(vs[i + 1])
        if not os.path.exists(os.path.join(CFD, tag(v) + ".msh")):
            print(f"{v.name}: no mesh, skipped", flush=True)
            continue
        run(v, deadline, run_s)
        collect()
    while time.time() + 1.2 * run_s[0] < deadline and (more := extra(vs)):
        run_case(*more, run_s=run_s)
    collect()
    for p in mesher.values():
        if p.poll() is None:
            p.kill()
    print(f"batch done at {time.strftime('%H:%M')}", flush=True)


def collect():
    runs = {}
    for path in sorted(glob.glob(os.path.join(CFD, "run_*", "summary.json"))):
        s = json.load(open(path))
        runs[f"{s['vehicle']}_M{s['mach']:g}_a{s['alpha']:g}"] = s
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"note": __doc__.strip().splitlines()[0], "runs": runs}, open(OUT, "w"))
    for k, s in list(runs.items())[-3:]:
        print(f"{k:16s} CN {s['CN']:7.4f} CA {s['CA']:.4f} Cm {s['Cm']:8.3f} it {s['iterations']} "
              f"CL spread {s['CL_spread']:.1e}")


if __name__ == "__main__":
    what, names = sys.argv[1], sys.argv[2:]
    su2.CFD = CFD
    chosen = [v for v in vh.load() if not names or v.name in names]
    if what == "collect":
        collect()
    if what == "batch":
        batch(vh.load(), float(names[0]))
        sys.exit()
    for v in chosen:
        if what in ("mesh", "all") and not mesh_retry(v):
            continue
        if what in ("run", "all"):
            run(v)
