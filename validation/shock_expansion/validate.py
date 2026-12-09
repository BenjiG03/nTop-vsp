"""Shock-expansion on OpenVSP's structured grids against exact solutions.

    VSP_PATH=<OpenVSP folder> .venv/Scripts/python validation/shock_expansion/validate.py

Pressure: diamond and biconvex wings at midspan (2D shock-expansion), a cone (Taylor-Maccoll) and a
cone-cylinder-flare (cone, Prandtl-Meyer, oblique shock). Streamlines: a cone and an ellipsoid at incidence against
the exact surface streamline ODE, at two grid sizes. Models and runs in runs/shock_expansion; results/ holds the
report and plots.
"""
from __future__ import annotations

import os
import sys
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import models as md  # noqa: E402
import analytic as ref  # noqa: E402

from vsp_ntop import shock_expansion as se  # noqa: E402
from vsp_ntop import vspgrid  # noqa: E402
from vsp_ntop.common import find_openvsp, run_vspscript  # noqa: E402
from vsp_ntop.geometry import wind_axes  # noqa: E402

WORK = os.path.join(ROOT, "runs", "shock_expansion").replace("\\", "/")
OUT = os.path.join(HERE, "results")
MACHS = (2.0, 3.0, 5.0, 8.0)
ALPHAS = (0.0, 4.0, 8.0)
DIAMOND_TC, BICONVEX_TC, SPAN = 0.08, 0.06, 4.0
CONE = np.radians(15.0)
CCF = [(0.0, 0.0), (0.3, 0.3 * np.tan(CONE)), (0.6, 0.3 * np.tan(CONE)), (0.8, 0.5 * np.tan(CONE))]
ELLIPSOID = (0.5, 0.15, 0.25)  # semi-axes along x, y, z
REPORT = []


def say(line=""):
    print(line, flush=True)
    REPORT.append(line)


def model(name, lines):
    path = f"{WORK}/{name}.vsp3"
    run_vspscript(find_openvsp(""), md.script(lines, path), WORK, name, lambda m: None)
    return se.grid([P for *_, P in vspgrid.model_grids(path, log=lambda m: None)])


def direction(alpha, beta=0.0):
    return wind_axes(alpha, beta)[0]


def solve(g, mach, alpha, beta=0.0):
    t = se.trace(g, direction(alpha, beta))
    return se.march(t, mach)[0], t


# --- pressure

def wing_case(name, g, delta_of, delta_le):
    """Midspan cells (1 < y < 3) against 2D shock-expansion; ``delta_of(x, upper, alpha)`` the exact inclination."""
    mid = (g.centroid[:, 1] > 1.0) & (g.centroid[:, 1] < 3.0) & (np.abs(g.normal[:, 2]) > 0.5)
    x, upper = g.centroid[mid, 0], g.normal[mid, 2] > 0.0
    rows = []
    for mach in MACHS:
        for alpha in ALPHAS:
            cp, _ = solve(g, mach, alpha)
            ar = np.radians(alpha)
            exact = np.array([ref.cp(ref.shock_expansion_2d(mach, delta_le(u, ar), delta_of(xx, u, ar)), mach)
                              for xx, u in zip(x, upper)])
            err = np.abs(cp[mid] - exact)
            a = g.area[mid]
            # section force per unit span over chord: CN, CA from the cells (exact: same cells, exact Cp)
            f, fe = -(cp[mid, None] * a).sum(0), -(exact[:, None] * a).sum(0)
            span = np.ptp(g.centroid[mid, 1]) + np.median(g.edge_s[mid])
            rows.append((mach, alpha, err.max(), f[2] / span, fe[2] / span, f[0] / span, fe[0] / span))
            if alpha == 4.0:
                order = np.argsort(x)
                for u, mk in ((True, "o"), (False, "s")):
                    s = order[upper[order] == u]
                    plt.figure(name).gca().plot(x[s], cp[mid][s], mk, ms=3, mfc="none", color=f"C{MACHS.index(mach)}")
                    plt.figure(name).gca().plot(x[s], exact[s], "-", lw=0.8, color=f"C{MACHS.index(mach)}",
                                                label=f"M {mach:g}" if u else None)
    say(f"| Mach | alpha | max abs dCp | cn | cn exact | ca | ca exact |")
    say("|---|---|---|---|---|---|---|")
    for r in rows:
        say(f"| {r[0]:g} | {r[1]:g} | {r[2]:.1e} | {r[3]:.5f} | {r[4]:.5f} | {r[5]:.5f} | {r[6]:.5f} |")
    fig = plt.figure(name)
    ax = fig.gca()
    ax.invert_yaxis()
    ax.set(xlabel="x / c", ylabel="Cp", title=f"{name} wing, midspan, alpha 4 deg (lines exact; o upper, s lower)")
    ax.legend()
    fig.savefig(os.path.join(OUT, f"{name.lower()}.png"), dpi=130)
    return max(r[2] for r in rows)


def diamond():
    say("## Diamond wing (t/c 0.08), midspan against 2D shock-expansion")
    g = model("diamond", md.wing("Diamond", "wedge", DIAMOND_TC, span=SPAN))
    th = np.arctan(DIAMOND_TC)

    def delta(x, upper, alpha):
        face = th if x < 0.5 else -th
        return face - alpha if upper else face + alpha

    return wing_case("Diamond", g, delta, lambda upper, alpha: th - alpha if upper else th + alpha)


def biconvex():
    say("## Biconvex wing (t/c 0.06), midspan against 2D shock-expansion")
    g = model("biconvex", md.wing("Biconvex", "biconvex", BICONVEX_TC, span=SPAN, n_w=129))
    # OpenVSP's biconvex: z = +-2 (t/c) x (1 - x); checked against the grid below
    mid = (np.abs(g.nodes[:, 1] - 2.0) < 0.2)
    xn, zn = g.nodes[mid, 0], g.nodes[mid, 2]
    say(f"Section shape: max |z - 2 t/c x (1 - x)| = {np.abs(np.abs(zn) - 2 * BICONVEX_TC * xn * (1 - xn)).max():.1e} c")
    say()
    slope = lambda x: np.arctan(2.0 * BICONVEX_TC * (1.0 - 2.0 * x))  # noqa: E731
    return wing_case("Biconvex", g, lambda x, upper, alpha: slope(x) - alpha if upper else slope(x) + alpha,
                     lambda upper, alpha: slope(0.0) - alpha if upper else slope(0.0) + alpha)


N_W = 64
FACET = np.arctan(np.tan(CONE) * np.cos(np.pi / N_W))  # inclination of the 64-sided grid's faces


def cone():
    say(f"## Cone (15 deg) against Taylor-Maccoll at the faces' inclination ({np.degrees(FACET):.3f} deg, {N_W} sides)")
    g = model("cone", md.body("Cone", CCF[:2], [48], n_w=N_W))
    side = np.abs(g.normal[:, 0]) < 0.99
    say("| Mach | Cp exact | Cp min | Cp max | Cp exact at 15 deg | starts at the tip |")
    say("|---|---|---|---|---|---|")
    worst = 0.0
    for mach in MACHS:
        cp, t = solve(g, mach, 0.0)
        exact = ref.cp(ref.cone(mach, FACET)[1], mach)
        worst = max(worst, np.abs(cp[side] - exact).max())
        say(f"| {mach:g} | {exact:.5f} | {cp[side].min():.5f} | {cp[side].max():.5f} | "
            f"{ref.cp(ref.cone(mach, CONE)[1], mach):.5f} | {np.mean(t.kind[side] == se.TIP):.0%} |")
    return worst


def cone_cylinder_flare():
    say("## Cone-cylinder-flare against shock-expansion (cone, Prandtl-Meyer around the shoulder, oblique shock at "
        "the flare; faces' inclination)")
    g = model("ccf", md.body("CCF", CCF, [40, 30, 30], n_w=N_W))
    x = g.centroid[:, 0]
    side = np.abs(g.normal[:, 0]) < 0.99
    segs = [side & (x < 0.3), side & (x > 0.3) & (x < 0.6), side & (x > 0.6)]
    say("| Mach | cone | exact | cylinder | exact | flare | exact | max abs dCp |")
    say("|---|---|---|---|---|---|---|---|")
    worst = 0.0
    fig, ax = plt.subplots()
    for k, mach in enumerate(MACHS):
        cp, t = solve(g, mach, 0.0)
        mc, pc = ref.cone(mach, FACET)
        my, py = ref.expand(mc, pc, FACET)
        exact = [ref.cp(p, mach) for p in (pc, py, py * ref.oblique(my, FACET)[1])]
        err = max(np.abs(cp[s] - e).max() for s, e in zip(segs, exact))
        worst = max(worst, err)
        say(f"| {mach:g} | " + " | ".join(f"{cp[s].mean():.5f} | {e:.5f}" for s, e in zip(segs, exact)) + f" | {err:.1e} |")
        o = np.argsort(x[side])
        ax.plot(x[side][o], cp[side][o], ".", ms=2, color=f"C{k}")
        ax.hlines(exact, [0.0, 0.3, 0.6], [0.3, 0.6, 0.8], color=f"C{k}", lw=0.8, label=f"M {mach:g}")
    ax.set(xlabel="x (m)", ylabel="Cp", title="Cone-cylinder-flare, alpha 0 (lines exact)")
    ax.legend()
    fig.savefig(os.path.join(OUT, "cone_cylinder_flare.png"), dpi=130)
    return worst


# --- streamlines

def streamline_check(g, grad, v, cells, stop=None, keep=lambda p: np.ones(len(p), bool)):
    """Each traced path against the exact streamline from its first point: (median, max) of the largest
    distance along each path (its points where ``keep``), in median cell edges, and the paths."""
    worst = []
    paths = []
    for c in cells:
        path, _ = se.streamline(g, v, c)
        if len(path) < 3:
            continue
        length = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
        exact = ref.surface_streamline(path[0], v, grad, 1.5 * length, stop)
        worst.append(ref.polyline_distance(path[keep(path)], exact).max() / g.size)
        paths.append((path, exact))
    return np.median(worst), np.max(worst), paths


def streamlines():
    say("## Surface streamlines against the exact ODE")
    say("Largest distance of each traced path from the exact streamline through its first point, in median cell "
        "edges (median and worst over the sampled cells; cone paths up to 0.02 m from the apex).")
    say()
    say("| surface | grid | cells | median | worst | trace time (s) |")
    say("|---|---|---|---|---|---|")
    rng = np.random.default_rng(0)
    out = {}
    tan = np.tan(CONE)
    for n_u, n_w in ((24, 32), (48, 64)):
        g = model(f"cone_{n_u}", md.body("Cone", CCF[:2], [n_u], n_w=n_w))
        grad = lambda p: np.array([-tan, p[1], p[2]]) / np.array([1.0, max(np.hypot(p[1], p[2]), 1e-12), max(np.hypot(p[1], p[2]), 1e-12)])  # noqa: E731
        v = direction(10.0, 5.0)
        cells = rng.choice(np.nonzero((np.abs(g.normal[:, 0]) < 0.99) & (g.centroid[:, 0] > 0.1))[0], 40, replace=False)
        t0 = time.perf_counter()
        se.trace(g, v)
        dt = time.perf_counter() - t0
        med, mx, paths = streamline_check(g, grad, v, cells, stop=lambda p: p[0] - 0.01, keep=lambda p: p[:, 0] > 0.02)
        say(f"| cone 15 deg, alpha 10, beta 5 | {n_u} x {n_w} | {len(g.surf)} | {med:.3f} | {mx:.3f} | {dt:.4f} |")
        out[("cone", n_u)] = paths
    a, b, c = ELLIPSOID
    for n in (33, 65):
        lines = ['    string s = AddGeom( "ELLIPSOID", "" );', '    SetGeomName( s, "Ellipsoid" );',
                 *(f'    SetParmVal( s, "{k}_Radius", "Design", {r} );' for k, r in zip("ABC", ELLIPSOID)),
                 f'    SetParmVal( s, "Tess_U", "Shape", {n} ); SetParmVal( s, "Tess_W", "Shape", {n} );', "    Update();"]
        g = model(f"ellipsoid_{n}", lines)
        centre = 0.5 * (g.nodes.min(0) + g.nodes.max(0))
        grad = lambda p: 2.0 * (p - centre) / np.array([a, b, c]) ** 2  # noqa: E731
        v = direction(10.0, 5.0)
        t0 = time.perf_counter()
        t = se.trace(g, v)
        dt = time.perf_counter() - t0
        # stagnation point: the outward normal along -v
        stag = centre - np.array([a, b, c]) ** 2 * v / np.linalg.norm(np.array([a, b, c]) * v)
        smooth = (t.kind == se.SMOOTH) & (t.start_delta > 0.0)  # windward; leeward ones start at the base point
        far = np.linalg.norm(g.centroid - stag, axis=1) > 0.15
        cells = rng.choice(np.nonzero(far)[0], 60, replace=False)
        med, mx, paths = streamline_check(g, grad, v, cells)
        say(f"| ellipsoid {a}:{b}:{c}, alpha 10, beta 5 | {n} x {n} | {len(g.surf)} | {med:.3f} | {mx:.3f} | {dt:.4f} |")
        say(f"|  windward start points to the stagnation point | | {smooth.sum()} | {np.median(np.linalg.norm(t.start[smooth] - stag, axis=1)) / g.size:.3f} | "
            f"{np.max(np.linalg.norm(t.start[smooth] - stag, axis=1)) / g.size:.3f} | |")
        out[("ellipsoid", n)] = paths
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key in zip(axes, (("cone", 48), ("ellipsoid", 65))):
        for k, (p, e) in enumerate(out[key][:25]):
            ax.plot(e[:, 0], e[:, 2], "-", color="0.6", lw=0.8)
            ax.plot(p[:, 0], p[:, 2], ".-", ms=2, lw=0.5, color="C3")
        ax.set(xlabel="x (m)", ylabel="z (m)", title=f"{key[0]}: traced (red) and exact (grey), upstream", aspect="equal")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "streamlines.png"), dpi=130)


def main():
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    say("# Shock-expansion on OpenVSP structured grids: analytic validation")
    say()
    worst = {"diamond": diamond()}
    say()
    worst["biconvex"] = biconvex()
    say()
    worst["cone"] = cone()
    say()
    worst["cone-cylinder-flare"] = cone_cylinder_flare()
    say()
    streamlines()
    say()
    say("Worst |dCp| per case: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT) + "\n")


if __name__ == "__main__":
    main()
