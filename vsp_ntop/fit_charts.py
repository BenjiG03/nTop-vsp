"""Charts of an Aero Fit: errors per model, parity, curves against alpha, term sizes and the term selection."""
from __future__ import annotations

import os

import numpy as np

from .aerofit import basis
from .run_plot import CATEGORICAL

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
REFERENCE, SUM = "#0b0b0b", "#8a8985"
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
MAX_MACH_COLUMNS = 5


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9, "legend.frameon": False,
                         "lines.linewidth": 2.0, "lines.markersize": 5})
    return plt


def _save(plt, fig, folder, name):
    path = os.path.join(folder, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def summary(plt, folder, fits):
    """RMS error per coefficient: sum of methods, best single method, fit, fit cross-validated."""
    names = list(fits)
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 2.8), squeeze=False)
    for ax, c in zip(axes[0], names):
        e = fits[c]["errors"]
        single = {k[len("method: "):]: v for k, v in e.items() if k.startswith("method: ")}
        best = min(single, key=lambda k: single[k]["rmse"]) if single else None
        rows = [("sum of methods", e["sum_of_methods"]["rmse"], SUM)]
        if best:
            rows.append((f"best alone:\n{best}", single[best]["rmse"], CATEGORICAL[2]))
        rows += [("fit", e["fit"]["rmse"], CATEGORICAL[0]), ("fit, cross-\nvalidated", e["cross_validated"]["rmse"],
                                                             CATEGORICAL[1])]
        y = np.arange(len(rows))[::-1]
        ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
        ax.set_yticks(y, [r[0] for r in rows])
        for yi, r in zip(y, rows):
            ax.text(r[1], yi, f" {r[1]:.3g}", va="center", color=MUTED, fontsize=8)
        ax.set_title(f"{c}: RMS error", loc="left")
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.25)
    fig.tight_layout()
    return _save(plt, fig, folder, "summary.png")


def parity(plt, folder, c, f, cases):
    """Reference against fitted and cross-validated values, one colour and marker per configuration."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharex=True, sharey=True)
    y = f["y"]
    lo, hi = float(min(y.min(), f["fit"].fitted.min())), float(max(y.max(), f["fit"].fitted.max()))
    pad = 0.05 * (hi - lo or 1.0)
    for ax, pred, title, key in ((axes[0], f["fit"].fitted, "fit", "fit"),
                                 (axes[1], f["fit"].cross_validated, "cross-validated", "cross_validated")):
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GRID, lw=1.0, zorder=0)
        for i, name in enumerate(cases):
            k = f["group"] == i
            if k.any():
                ax.scatter(y[k], pred[k], s=18, marker=MARKERS[i % len(MARKERS)], color=CATEGORICAL[i % 8],
                           edgecolor=SURFACE, linewidth=0.5, label=name)
        e = f["errors"][key]
        ax.set_title(f"{c} {title}: RMS {e['rmse']:.3g}, R² {e['r2']:.4f}", loc="left")
        ax.set_xlabel(f"reference {c}")
    axes[0].set_ylabel(f"recipe {c}")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return _save(plt, fig, folder, f"{c}_parity.png")


def curves(plt, folder, c, f, cases, methods):
    """C against alpha per configuration (rows) and Mach number (columns) at the first sideslip: reference, recipe,
    sum of methods and each method."""
    d = f["data"]
    beta0 = d["Beta"][np.argmin(np.abs(d["Beta"]))]
    machs = np.unique(np.round(d["Mach"], 6))
    if len(machs) > MAX_MACH_COLUMNS:
        machs = machs[np.round(np.linspace(0, len(machs) - 1, MAX_MACH_COLUMNS)).astype(int)]
    rows = [i for i in range(len(cases)) if (f["group"] == i).any()]
    height = 2.2 * len(rows) + 0.4
    fig, axes = plt.subplots(len(rows), len(machs), figsize=(2.6 * len(machs) + 1.5, height), squeeze=False,
                             sharex=True)
    shown = [m for m in methods if np.any(f["methods"][m])]
    for r, i in enumerate(rows):
        for col, mach in enumerate(machs):
            ax = axes[r, col]
            k = (f["group"] == i) & (np.abs(d["Mach"] - mach) < 1e-6) & (np.abs(d["Beta"] - beta0) < 1e-6)
            o = np.flatnonzero(k)[np.argsort(d["AoA"][k])]
            if not len(o):
                ax.set_visible(False)
                continue
            a = d["AoA"][o]
            for n, m in enumerate(shown):
                ax.plot(a, f["methods"][m][o], color=CATEGORICAL[(n + 2) % 8], lw=1.0, label=m)
            ax.plot(a, f["sum"][o], color=SUM, lw=1.2, ls="--", label="sum of methods")
            ax.plot(a, f["fit"].fitted[o], color=CATEGORICAL[0], label="recipe")
            ax.plot(a, f["y"][o], ls="none", marker="o", ms=4, color=REFERENCE, label="reference")
            if r == 0:
                ax.set_title(f"Mach {mach:g}", loc="left")
            if col == 0:
                ax.set_ylabel(f"{cases[i]}\n{c}")
            if r == len(rows) - 1:
                ax.set_xlabel("alpha (deg)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"{c} at beta {beta0:g}", x=0.01, ha="left", y=0.995)
    fig.legend(handles, labels, loc="upper right", ncol=min(len(labels), 6), bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 1.0 - 0.25 / height))
    return _save(plt, fig, folder, f"{c}_curves.png")


def terms(plt, folder, c, f):
    """Each term's size: RMS over the training rows of weight x basis x method value, signed by the weight."""
    d, fit = f["data"], f["fit"]
    if not fit.terms:
        return None
    size = []
    for t in fit.terms:
        v = basis(t.basis, d["Mach"], d["AoA"]) * (1.0 if t.method is None else f["methods"][t.method])
        size.append(np.sign(t.weight) * np.sqrt(np.mean((t.weight * v) ** 2)))
    order = np.argsort(np.abs(size))
    fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(order) + 1.0))
    y = np.arange(len(order))
    ax.barh(y, [size[i] for i in order], color=[CATEGORICAL[0] if size[i] >= 0 else CATEGORICAL[1] for i in order],
            height=0.6)
    ax.set_yticks(y, [f"{fit.terms[i].label()}  (w = {fit.terms[i].weight:.4g})" for i in order])
    ax.axvline(0.0, color=MUTED, lw=0.8)
    ax.set_xlabel(f"RMS contribution to {c} (sign of the weight)")
    ax.set_title(f"{c} recipe terms", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(plt, fig, folder, f"{c}_terms.png")


def selection(plt, folder, c, f):
    """Cross-validated and training error along the regularization path or the stepwise term count."""
    p = f["fit"].path
    if not p or len(p["x"]) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.plot(p["x"], p["cv"], color=CATEGORICAL[0], marker="o", ms=3, label="cross-validated")
    ax.plot(p["x"], p["train"], color=CATEGORICAL[1], marker="o", ms=3, label="training")
    j = int(np.argmin(np.abs(np.asarray(p["x"], float) - p["chosen"])))
    ax.plot([p["x"][j]], [p["cv"][j]], ls="none", marker="o", ms=10, mfc="none", mec=INK, label="chosen")
    if p["kind"] == "strength":
        ax.set_xscale("log")
        ax.set_xlabel("regularization strength (relative)")
    else:
        ax.set_xlabel("terms (forward stepwise)")
        for x, e, lab in zip(p["x"][1:], p["cv"][1:], p["added"][1:]):
            ax.annotate(lab, (x, e), textcoords="offset points", xytext=(3, 4), fontsize=6, color=MUTED, rotation=30)
    ax.set_ylabel(f"RMS error in {c}")
    ax.set_title(f"{c} term selection", loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(plt, fig, folder, f"{c}_selection.png")


def write_all(folder, fits, cases, methods):
    """Every chart into ``folder``; returns the paths."""
    os.makedirs(folder, exist_ok=True)
    for old in os.listdir(folder):
        if old.endswith(".png"):
            os.remove(os.path.join(folder, old))
    plt = _plt()
    out = [summary(plt, folder, fits)]
    for c, f in fits.items():
        out += [parity(plt, folder, c, f, cases), curves(plt, folder, c, f, cases, methods), terms(plt, folder, c, f),
                selection(plt, folder, c, f)]
    return [p for p in out if p]
