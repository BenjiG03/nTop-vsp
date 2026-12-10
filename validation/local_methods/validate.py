"""Modified Newtonian, tangent wedge, tangent cone and shock-expansion against exact solutions and NACA TR 1328.

    .venv/Scripts/python validation/local_methods/validate.py

Every method runs its own solver code on the same OpenVSP grid (Newtonian, wedge and cone through
``run_newtonian_mesh``, shock-expansion through ``shock_expansion``). Exact: a diamond wing at midspan (2D
shock-expansion) and cones (Taylor-Maccoll). TR 1328 (Syvertson and Dennis, 1957): ogive pressures (Figure 6) and
ogive-cylinder dCN/dalpha (Table I), digitized in data/. Models in runs/local_methods; plots and REPORT.md in results/.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "validation", "shock_expansion"))
import analytic as ref  # noqa: E402
import models as md  # noqa: E402

from vsp_ntop import run_newtonian_mesh as nm  # noqa: E402
from vsp_ntop import shock_expansion as se  # noqa: E402
from vsp_ntop import vspgrid  # noqa: E402
from vsp_ntop.common import find_openvsp, run_vspscript  # noqa: E402
from vsp_ntop.fit_charts import INK, MUTED, _plt, _save  # noqa: E402
from vsp_ntop.geometry import wind_axes  # noqa: E402
from vsp_ntop.run_plot import CATEGORICAL  # noqa: E402

os.environ.setdefault("VSP_PATH", os.path.join(ROOT, "OpenVSP-3.56.0-win64"))
VSP = os.environ["VSP_PATH"]
WORK = os.path.join(ROOT, "runs", "local_methods").replace("\\", "/")
OUT = os.path.join(HERE, "results")
DATA = os.path.join(HERE, "data")
METHODS = ("Modified Newtonian", "Tangent wedge", "Tangent cone", "Shock-expansion")
COLOR = dict(zip(METHODS, CATEGORICAL))
WIDTH = dict(zip(METHODS, (3.6, 2.8, 2.1, 1.4)))  # narrowing, so coincident curves stay visible
AXES = tuple(np.eye(3))
N_W = 64
DIAMOND_TC = 0.08
EXACT = {"color": INK, "lw": 1.1, "ls": (0, (4, 3)), "zorder": 5}
REPORT = []


def say(line=""):
    print(line, flush=True)
    REPORT.append(line)


def table(header, rows):
    say("| " + " | ".join(header) + " |")
    say("|" + "---|" * len(header))
    for r in rows:
        say("| " + " | ".join(r) + " |")
    say()


def model(name, lines):
    path = f"{WORK}/{name}.vsp3"
    run_vspscript(find_openvsp(VSP), md.script(lines, path), WORK, name, lambda m: None)
    return se.grid([P for *_, P in vspgrid.model_grids(path, log=lambda m: None)])


def cell_cp(g, method, mach, alpha):
    """Cp of every cell of ``g`` by ``method`` at ``mach``, ``alpha`` (deg)."""
    if method == "Shock-expansion":
        return se.march(se.trace(g, wind_axes(alpha, 0.0)[0]), mach)[0]
    c = {"Mach": mach, "AoA": alpha, "Beta": 0.0}
    if method == "Modified Newtonian":
        return nm.face_cp(g.normal, None, c, "modified")
    return nm.face_cp(g.normal, None, c, "modified", method="tangent_wedge",
                      impact="wedge" if method == "Tangent wedge" else "cone")


def forces(g, method, conds, ref_):
    """[CA, CN] per row of ``conds`` (Mach, AoA, Beta)."""
    if method == "Shock-expansion":
        return se.coefficients(g, conds, AXES, ref_)[:, [0, 2]]
    kw = {} if method == "Modified Newtonian" else {
        "method": "tangent_wedge", "impact": "wedge" if method == "Tangent wedge" else "cone"}
    return nm.coefficients(g.centroid, g.area, g.normal, None, conds, "modified", AXES, ref_, **kw)[["CA", "CN"]].to_numpy()


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left")
    ax.set(xlabel=xlabel, ylabel=ylabel)


def legend(fig, extra=()):
    plt = _plt()
    handles = [plt.Line2D([], [], color=COLOR[m], lw=WIDTH[m], label=m) for m in METHODS] + list(extra)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))


def rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# --- exact solutions

def diamond():
    say("## Diamond wing (t/c 0.08) at midspan against 2D shock-expansion")
    say()
    g = model("diamond", md.wing("Diamond", "wedge", DIAMOND_TC, span=4.0))
    th = np.arctan(DIAMOND_TC)
    mid = (g.centroid[:, 1] > 1.0) & (g.centroid[:, 1] < 3.0) & (np.abs(g.normal[:, 2]) > 0.5)
    x, upper, area = g.centroid[mid, 0], g.normal[mid, 2] > 0.0, g.area[mid]
    planform = area[upper, 2].sum()

    def exact(mach, alpha):
        a = np.radians(alpha)
        return np.array([ref.cp(ref.shock_expansion_2d(mach, th - a if u else th + a,
                                                       ((th if xx < 0.5 else -th) - a) if u else ((th if xx < 0.5 else -th) + a)), mach)
                         for xx, u in zip(x, upper)])

    def section(cp):
        f = -(cp[:, None] * area).sum(0) / planform
        return f[0], f[2]

    plt = _plt()
    machs, alphas = (2.0, 5.0), np.arange(0.0, 12.1, 1.0)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    ffig, faxes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    rows = []
    for col, mach in enumerate(machs):
        e = exact(mach, 4.0)
        o = np.argsort(x)
        for row, (surf, keep) in enumerate((("upper", upper), ("lower", ~upper))):
            s = o[keep[o]]
            ax = axes[row, col]
            for m in METHODS:
                ax.plot(x[s], cell_cp(g, m, mach, 4.0)[mid][s], color=COLOR[m], lw=WIDTH[m], alpha=0.9)
            ax.plot(x[s], e[s], **EXACT)
            style(ax, f"Mach {mach:g}, alpha 4°, {surf} surface", "x / c" if row else "", "Cp")
        ex = np.array([section(exact(mach, a)) for a in alphas])
        got = {m: np.array([section(cell_cp(g, m, mach, a)[mid]) for a in alphas]) for m in METHODS}
        for row, (k, name) in enumerate(((1, "cn"), (0, "ca"))):
            ax = faxes[row, col]
            for m in METHODS:
                ax.plot(alphas, got[m][:, k], color=COLOR[m], lw=WIDTH[m])
            ax.plot(alphas, ex[:, k], **EXACT)
            style(ax, f"Mach {mach:g}, section {name}", "alpha (deg)" if row else "", name)
        for m in METHODS:
            cps = np.concatenate([cell_cp(g, m, mach, a)[mid] - exact(mach, a) for a in alphas])
            rows.append([f"{mach:g}", m, f"{np.sqrt(np.mean(cps ** 2)):.4f}",
                         f"{rms(got[m][:, 1], ex[:, 1]):.4f}", f"{rms(got[m][:, 0], ex[:, 0]):.4f}"])
    exact_line = plt.Line2D([], [], **EXACT, label="Exact")
    legend(fig, [exact_line])
    legend(ffig, [exact_line])
    _save(plt, fig, OUT, "exact_diamond_cp.png")
    _save(plt, ffig, OUT, "exact_diamond_forces.png")
    say("RMS over alpha 0 to 12 deg:")
    say()
    table(["Mach", "Method", "Cp", "cn", "ca"], rows)
    say("![Diamond Cp](exact_diamond_cp.png)")
    say("![Diamond forces](exact_diamond_forces.png)")
    say()


def cones():
    say(f"## Cones at alpha 0 against Taylor-Maccoll ({N_W}-sided grids; exact at the faces' inclination)")
    say()
    plt = _plt()
    machs = np.round(np.arange(1.6, 8.01, 0.4), 2)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    rows = []
    for ax, half in zip(axes, (10.0, 20.0)):
        h = np.radians(half)
        g = model(f"cone{half:g}", md.body("Cone", [(0.0, 0.0), (1.0, np.tan(h))], [48], n_w=N_W))
        side = np.abs(g.normal[:, 0]) < 0.99
        facet = np.arctan(np.tan(h) * np.cos(np.pi / N_W))
        exact = np.array([ref.cp(ref.cone(m, facet)[1], m) for m in machs])
        for m in METHODS:
            got = np.array([np.average(cell_cp(g, m, mach, 0.0)[side], weights=np.linalg.norm(g.area[side], axis=1))
                            for mach in machs])
            ax.plot(machs, got, color=COLOR[m], lw=WIDTH[m])
            rows.append([f"{half:g}", m, f"{np.max(np.abs(got / exact - 1.0)):.1%}"])
        ax.plot(machs, exact, **EXACT)
        style(ax, f"{half:g}° cone, surface Cp", "Mach", "Cp")
    legend(fig, [plt.Line2D([], [], **EXACT, label="Exact (Taylor-Maccoll)")])
    _save(plt, fig, OUT, "exact_cones.png")
    say(f"Largest relative error, Mach {machs[0]:g} to {machs[-1]:g}:")
    say()
    table(["Half angle (deg)", "Method", "Cp"], rows)
    say("Shock-expansion blends its start state to modified Newtonian toward the inclination where Newtonian "
        "pressure is sonic, so the 20 deg tip departs from the exact cone below Mach 2.4.")
    say()
    say("![Cones](exact_cones.png)")
    say()


# --- NACA TR 1328

def ogive(fineness, afterbody=0.0, segments=24):
    """Tangent ogive of base diameter 1 (nose at x = 0) and a cylinder of ``afterbody`` diameters."""
    length, r = float(fineness), 0.5
    arc = (length ** 2 + r ** 2) / (2.0 * r)
    x = length * np.linspace(0.0, 1.0, segments + 1)
    rad = np.sqrt(np.maximum(arc ** 2 - (length - x) ** 2, 0.0)) - (arc - r)
    rad[0] = 0.0
    angle = np.degrees(np.arctan((length - x) / np.sqrt(arc ** 2 - (length - x) ** 2)))
    stations, n_u = list(zip(x, rad)), [3] * segments
    if afterbody > 0.0:
        stations.append((length + afterbody, r))
        angle = np.append(angle, 0.0)
        n_u.append(int(8 * afterbody))
    return md.body("Ogive", stations, n_u, n_w=N_W, angles=list(angle))


def ogive_pressures():
    say("## Tangent ogives at alpha 0 against TR 1328 Figure 6")
    say()
    data = pd.read_csv(os.path.join(DATA, "syvertson_dennis_1957_fig6.csv"), comment="#")
    plt = _plt()
    machs = sorted(data["mach"].unique())
    fig, axes = plt.subplots(2, len(machs), figsize=(4 * len(machs), 6.5), sharex=True)
    rows = []
    for r_, fineness in enumerate((3, 5)):
        g = model(f"ogive{fineness}", ogive(fineness))
        side = np.abs(g.normal[:, 0]) < 0.99
        x = np.round(g.centroid[side, 0], 9)
        xs, inv = np.unique(x, return_inverse=True)
        for c_, mach in enumerate(machs):
            d = data[(data["mach"] == mach) & (data["fineness"] == fineness)]
            ax = axes[r_, c_]
            cells = []
            for m in METHODS:
                cp = np.bincount(inv, cell_cp(g, m, mach, 0.0)[side]) / np.bincount(inv)
                ax.plot(xs / fineness, cp, color=COLOR[m], lw=WIDTH[m])
                cells.append(f"{rms(np.interp(d['x_over_l'].clip(xs[0] / fineness), xs / fineness, cp), d['cp']):.4f}")
            ax.plot(d["x_over_l"], d["cp"], "o", color=INK, ms=6, mfc="none", mew=1.2)
            style(ax, f"Fineness {fineness}, Mach {mach:g}", "x / l" if r_ else "", "Cp")
            rows.append([f"{fineness}", f"{mach:g}", *cells])
    legend(fig, [plt.Line2D([], [], color=INK, marker="o", ls="", mfc="none", label="TR 1328 (measured)")])
    _save(plt, fig, OUT, "tr1328_ogive_cp.png")
    say("Cp RMS against the digitized points:")
    say()
    table(["Fineness", "Mach", *METHODS], rows)
    say("![Ogive pressure](tr1328_ogive_cp.png)")
    say()


def ogive_cylinders(alpha=1.0):
    say(f"## Fineness-5 ogive-cylinders against TR 1328 Table I (dCN/dalpha per radian on base area, alpha {alpha:g} deg)")
    say()
    data = pd.read_csv(os.path.join(DATA, "syvertson_dennis_1957_table1.csv"), comment="#")
    machs = sorted(data["mach"].unique())
    lengths = sorted(data["afterbody_diameters"].unique())
    conds = pd.DataFrame({"Mach": machs, "AoA": alpha, "Beta": 0.0})
    ref_ = (np.pi / 4.0, 1.0, 1.0, np.zeros(3))
    slope = {m: np.zeros((len(lengths), len(machs))) for m in METHODS}
    for i, a in enumerate(lengths):
        g = model(f"ogive5_cyl{a:g}", ogive(5, float(a)))
        for m in METHODS:
            slope[m][i] = forces(g, m, conds, ref_)[:, 1] / np.radians(alpha)
    plt = _plt()
    fig, axes = plt.subplots(1, len(machs), figsize=(3.6 * len(machs), 3.8), sharey=True)
    rows = []
    for k, (ax, mach) in enumerate(zip(axes, machs)):
        d = data[data["mach"] == mach].sort_values("afterbody_diameters")
        for m in METHODS:
            ax.plot(lengths, slope[m][:, k], color=COLOR[m], lw=WIDTH[m])
        ax.plot(d["afterbody_diameters"], d["first_order"], "--", color=MUTED, lw=1.0)
        ax.plot(d["afterbody_diameters"], d["second_order"], ":", color=MUTED, lw=1.2)
        ax.plot(d["afterbody_diameters"], d["measured"], "o", color=INK, ms=6, mfc="none", mew=1.2)
        style(ax, f"Mach {mach:g}", "Afterbody length (diameters)", "dCN/dalpha (per rad)" if k == 0 else "")
        rows.append([f"{mach:g}", *(f"{rms(slope[m][:, k], d['measured']):.2f}" for m in METHODS),
                     f"{rms(d['first_order'], d['measured']):.2f}", f"{rms(d['second_order'], d['measured']):.2f}"])
    legend(fig, [plt.Line2D([], [], color=INK, marker="o", ls="", mfc="none", label="TR 1328 (measured)"),
                 plt.Line2D([], [], color=MUTED, ls="--", lw=1.0, label="TR 1328 first-order SE"),
                 plt.Line2D([], [], color=MUTED, ls=":", lw=1.2, label="TR 1328 second-order SE")])
    _save(plt, fig, OUT, "tr1328_ogive_cylinder_slope.png")
    say("RMS against the measured slope over afterbody lengths 0 to 10 diameters:")
    say()
    table(["Mach", *METHODS, "TR 1328 first-order", "TR 1328 second-order"], rows)
    say("First-order methods have no pressure recovery, so their slope grows with afterbody length (TR 1328's own "
        "first-order column too). TR 1328's first-order method (eq. 20 with eta = 0) starts each meridian from the exact "
        "cone at incidence (its Figure 4) with surface total pressure uniform around the cone (Ferri); this solver "
        "starts each meridian from the tangent cone at delta_v + alpha cos(phi), so both the start pressure and its total "
        "pressure vary with phi. Downstream both carry the perturbation by eq. 17. A 1D march of each start reproduces "
        "TR 1328's column within 0.05 and this solver's slopes within 0.2% on all 20 cases; the tangent-cone pressure "
        "adds 26% (Mach 3) to 9% (Mach 6.28), the total-pressure term 0 to 7%.")
    say()
    say("![Ogive-cylinder slope](tr1328_ogive_cylinder_slope.png)")
    say()


def main():
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    say("# Local-inclination methods and shock-expansion: exact solutions and NACA TR 1328")
    say()
    say("Same OpenVSP grid for every method; gamma 1.4. Tangent wedge and cone with Prandtl-Meyer leeward, "
        "Newtonian with Rayleigh pitot Cp_max and a Cp 0 shadow.")
    say()
    diamond()
    cones()
    ogive_pressures()
    ogive_cylinders()
    with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT) + "\n")


if __name__ == "__main__":
    main()
