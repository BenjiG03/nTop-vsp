"""Charts of results/compare.json: CN and x_cp against alpha, and CA against Mach, body and fins, per Mach.

    .venv/Scripts/python validation/rocket_methods/plots.py     # results/*.png
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")  # reference categorical order
MARKS = ("o", "s", "^", "D", "v", "P", "X")
D = 54.0


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def series(rows, part, method, x, y, **match):
    pts = sorted((r[x], y(r)) for r in rows if r["part"] == part and r["method"] == method
                 and all(r[k] == v for k, v in match.items()))
    return [p[0] for p in pts], [p[1] for p in pts]


def xcp(cn, cm):
    return -cm * D / cn if abs(cn) > 1e-3 else float("nan")


def grid(rows, quantity, label, fname, x="alpha", per="mach", ref_fwd=False):
    parts = ("body", "fins")
    methods = {p: list(dict.fromkeys(r["method"] for r in rows if r["part"] == p)) for p in parts}
    keys = sorted({r[per] for r in rows})
    fig, axes = plt.subplots(2, len(keys), figsize=(2.6 * len(keys), 6.0), squeeze=False)
    for i, part in enumerate(parts):
        for j, k in enumerate(keys):
            ax = axes[i, j]
            style(ax)
            m0 = methods[part][0]
            xs, ys = series(rows, part, m0, x, lambda r: quantity(r, "su2_"), **{per: k})
            ax.plot(xs, ys, color=INK, lw=2.0, marker="o", ms=4, label="SU2 (Euler)", zorder=5)
            if ref_fwd and part == "body":
                xs, ys = series(rows, part, m0, x, lambda r: quantity(r, "su2_fwd_"), **{per: k})
                ax.plot(xs, ys, color=INK, lw=1.2, ls="--", label="SU2, body ahead of fins", zorder=5)
            for n, (method, c, mk) in enumerate(zip(methods[part], SLOTS, MARKS)):
                xs, ys = series(rows, part, method, x, lambda r: quantity(r, ""), **{per: k})
                ax.plot(xs, ys, color=c, lw=2.0, marker=mk, ms=4, label=method)
            if i == 0:
                ax.set_title(f"{'Mach' if per == 'mach' else 'alpha'} {k:g}", fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"{part}: {label}", fontsize=9, color=INK)
            if i == 1:
                ax.set_xlabel("alpha (deg)" if x == "alpha" else "Mach", fontsize=9, color=MUTED)
        axes[i, -1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    rows = json.load(open(os.path.join(OUT, "compare.json")))
    grid(rows, lambda r, p: r[p + "CN"], "CN", "cn.png", ref_fwd=True)
    grid(rows, lambda r, p: xcp(r[p + "CN"], r[p + "Cm"]), "x_cp (mm from nose)", "xcp.png",
         ref_fwd=True)
    grid(rows, lambda r, p: r[p + "CA"], "CA (no base)", "ca.png", x="mach", per="alpha")


if __name__ == "__main__":
    main()
