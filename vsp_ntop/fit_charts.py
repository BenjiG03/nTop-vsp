"""Charts of Aero Fit, Cp Fit and Cp Max Calibration: errors, parity, curves, and per model its terms and selection
(linear), configuration spread (Hierarchical Bayes), correlation lengths (kriging) or complexity front (PySR)."""
from __future__ import annotations

import os

import numpy as np

from .aerofit import BASIS, Term, aero_columns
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


def bars(plt, folder, name, panels):
    """One horizontal bar panel per (title, rows of (label, value, colour))."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 0.45 * max(len(r) for _, r in panels) + 1.0),
                             squeeze=False)
    for ax, (title, rows) in zip(axes[0], panels):
        y = np.arange(len(rows))[::-1]
        ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
        ax.set_yticks(y, [r[0] for r in rows])
        for yi, r in zip(y, rows):
            ax.text(r[1], yi, f" {r[1]:.3g}", va="center", color=MUTED, fontsize=8)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.25)
    fig.tight_layout()
    return _save(plt, fig, folder, name)


def error_rows(e, baseline="sum_of_methods"):
    """Bars of an errors dict: the baseline, the best single method, the fit, the fit cross-validated."""
    single = {k[len("method: "):]: v for k, v in e.items() if k.startswith("method: ")}
    best = min(single, key=lambda k: single[k]["rmse"]) if single else None
    rows = [("sum of methods", e[baseline]["rmse"], SUM)] if baseline in e else []
    if best:
        rows.append((f"best alone:\n{best}", single[best]["rmse"], CATEGORICAL[2]))
    rows.append(("fit", e["fit"]["rmse"], CATEGORICAL[0]))
    if "cross_validated" in e and np.isfinite(e["cross_validated"]["rmse"]):
        rows.append(("fit, cross-\nvalidated", e["cross_validated"]["rmse"], CATEGORICAL[1]))
    return rows


def summary(plt, folder, fits):
    """RMS error per coefficient: sum of methods, best single method, fit, fit cross-validated."""
    return bars(plt, folder, "summary.png", [(f"{c}: RMS error", error_rows(f["errors"])) for c, f in fits.items()])


def parity(plt, folder, name, label, y, panels, group, cases):
    """Reference against predictions, one panel per (title, prediction, errors), one colour and marker per
    configuration."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.8), sharex=True, sharey=True, squeeze=False)
    first = panels[0][1]
    lo, hi = float(min(y.min(), np.nanmin(first))), float(max(y.max(), np.nanmax(first)))
    pad = 0.05 * (hi - lo or 1.0)
    for ax, (title, pred, e) in zip(axes[0], panels):
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GRID, lw=1.0, zorder=0)
        for i, case in enumerate(cases):
            k = (group == i) & np.isfinite(pred)
            if k.any():
                ax.scatter(y[k], pred[k], s=14, marker=MARKERS[i % len(MARKERS)], color=CATEGORICAL[i % 8],
                           edgecolor=SURFACE, linewidth=0.5, label=case)
        ax.set_title(f"{label} {title}: RMS {e['rmse']:.3g}, R² {e['r2']:.4f}", loc="left")
        ax.set_xlabel(f"reference {label}")
    axes[0, 0].set_ylabel(f"recipe {label}")
    axes[0, -1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return _save(plt, fig, folder, name)


def fit_parity(plt, folder, c, f, cases):
    e = f["errors"]
    return parity(plt, folder, f"{c}_parity.png", c, f["y"], [("fit", f["fit"].fitted, e["fit"]),
                  ("cross-validated", f["fit"].cross_validated, e["cross_validated"])], f["group"], cases)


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


def term_sizes(plt, folder, name, title, fit, values, columns, params):
    """Each term's size: RMS over the training rows of weight x term column, signed by the weight."""
    if not fit.terms:
        return None
    size = [np.sign(t.weight) * np.sqrt(np.mean((t.weight * t.column(values, columns, params)) ** 2))
            for t in fit.terms]
    order = np.argsort(np.abs(size))
    fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(order) + 1.0))
    y = np.arange(len(order))
    ax.barh(y, [size[i] for i in order], color=[CATEGORICAL[0] if size[i] >= 0 else CATEGORICAL[1] for i in order],
            height=0.6)
    ax.set_yticks(y, [f"{fit.terms[i].label()}  (w = {fit.terms[i].weight:.4g})" for i in order])
    ax.axvline(0.0, color=MUTED, lw=0.8)
    ax.set_xlabel(f"RMS contribution (sign of the weight)")
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(plt, fig, folder, name)


def selection(plt, folder, c, fit):
    """Cross-validated and training error along the regularization path or the stepwise term count."""
    p = fit.path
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


def spread(plt, folder, c, fit, cases):
    """Hierarchical Bayes: each configuration's own weight per term (family weight + its deviation, +-1 SD), on the
    family weight and its spread."""
    st = fit.state
    conf = st.get("configurations")
    if not conf:
        return None
    family = [Term(**t) for t in st["fixed"] if t.get("parameter") is None]
    n = len(family)
    cols = min(n, 3)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 0.32 * len(conf["groups"]) * rows + 1.2 * rows),
                             squeeze=False)
    for j, t in enumerate(family):
        ax = axes[j // cols, j % cols]
        sd = np.sqrt(st["D"][j])
        ax.axvspan(t.weight - sd, t.weight + sd, color=GRID, lw=0)
        ax.axvline(t.weight, color=MUTED, lw=1.0)
        for k, g in enumerate(conf["groups"]):
            w = t.weight + conf["deviation"][k][j]
            ax.errorbar(w, k, xerr=conf["sd"][k][j], fmt=MARKERS[g % len(MARKERS)], color=CATEGORICAL[g % 8],
                        ms=5, capsize=0, lw=1.0)
        ax.set_yticks(range(len(conf["groups"])), [cases[g] for g in conf["groups"]] if j % cols == 0 else [])
        ax.set_title(f"{t.label()}: SD {sd:.3g}", loc="left", fontsize=8)
        ax.grid(axis="y", visible=False)
    for j in range(n, rows * cols):
        axes[j // cols, j % cols].set_visible(False)
    fig.suptitle(f"{c}: each configuration's weights (band: family weight +-1 SD); scatter SD "
                 f"{np.sqrt(st['sigma2']):.3g}", x=0.01, ha="left")
    fig.tight_layout()
    return _save(plt, fig, folder, f"{c}_configurations.png")


def lengths(plt, folder, c, fit):
    """Kriging: each input's correlation length over its training range (long: smooth or unused)."""
    st = fit.state
    if not st["inputs"]:
        return None
    rel = 1.0 / np.sqrt(np.asarray(st["theta"]))
    fig, ax = plt.subplots(figsize=(6.0, 0.4 * len(rel) + 1.2))
    y = np.arange(len(rel))[::-1]
    ax.barh(y, rel, color=CATEGORICAL[0], height=0.6)
    ax.set_yticks(y, st["inputs"])
    for yi, v in zip(y, rel):
        ax.text(v, yi, f" {v:.3g}", va="center", color=MUTED, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("correlation length / training range")
    ax.set_title(f"{c} kriging: nugget {st['nugget']:.3g}; trend " + ", ".join(
        f"{w:.3g} x {t}" for t, w in zip(st["trend"], st["weights"])), loc="left", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(plt, fig, folder, f"{c}_kriging.png")


def front(plt, folder, c, fit):
    """PySR: training error against equation size; the chosen equation ringed."""
    pts = fit.state.get("front")
    if not pts:
        return None
    x, e = [p[0] for p in pts], [p[1] for p in pts]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.plot(x, e, color=CATEGORICAL[0], marker="o", ms=3)
    j = next((i for i, p in enumerate(pts) if p[2] == fit.state["equation"]), int(np.argmin(e)))
    ax.plot([x[j]], [e[j]], ls="none", marker="o", ms=10, mfc="none", mec=INK, label="chosen")
    ax.set_yscale("log")
    ax.set_xlabel("equation size (nodes)")
    ax.set_ylabel(f"training mean squared error in {c}")
    from .surrogates import describe_pysr
    eq = describe_pysr(fit.state)
    ax.set_title(f"{c} PySR: {eq if len(eq) < 90 else eq[:87] + '...'}", loc="left", fontsize=8)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(plt, fig, folder, f"{c}_pysr.png")


def model_charts(plt, folder, c, fit, values, columns, params, cases):
    """The model's own charts: terms and selection (linear), terms and configurations (Hierarchical Bayes),
    correlation lengths (kriging), complexity front (PySR)."""
    if fit.kind == "kriging":
        return [lengths(plt, folder, c, fit)]
    if fit.kind == "pysr":
        return [front(plt, folder, c, fit)]
    out = [term_sizes(plt, folder, f"{c}_terms.png", f"{c} recipe terms", fit, values, columns, params)]
    return out + ([spread(plt, folder, c, fit, cases)] if fit.kind == "bayes" else [selection(plt, folder, c, fit)])


def write_all(folder, fits, cases, methods):
    """Every Aero Fit chart into ``folder``; returns the paths."""
    plt = _start(folder)
    out = [summary(plt, folder, fits)]
    for c, f in fits.items():
        d = f["data"]
        out += [fit_parity(plt, folder, c, f, cases), curves(plt, folder, c, f, cases, methods)]
        out += model_charts(plt, folder, c, f["fit"], f["methods"], aero_columns(BASIS, d["Mach"], d["AoA"]),
                            f.get("params", {}), cases)
    return [p for p in out if p]


def _start(folder):
    os.makedirs(folder, exist_ok=True)
    for old in os.listdir(folder):
        if old.endswith(".png"):
            os.remove(os.path.join(folder, old))
    return _plt()


def loads_parity(plt, folder, name, loads, keys, coefficients):
    """Integrated loads: reference against each of ``keys`` (prediction names), one panel per coefficient."""
    from .cpfit import significant
    shown = [j for j, c in enumerate(coefficients) if c in significant(loads, coefficients)]
    fig, axes = plt.subplots(1, len(shown), figsize=(3.3 * len(shown), 3.4), squeeze=False)
    styles = {"fit": (CATEGORICAL[0], "o"), "cross_validated": (CATEGORICAL[1], "s"), "sum_of_methods": (SUM, "^")}
    for ax, j in zip(axes[0], shown):
        ref = np.array([x["reference"][j] for x in loads])
        lo, hi = ref.min(), ref.max()
        pad = 0.05 * (hi - lo or 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GRID, lw=1.0, zorder=0)
        for n, k in enumerate(keys):
            v = np.array([x[k][j] for x in loads])
            if np.isfinite(v).any():
                color, marker = styles.get(k, (CATEGORICAL[(n + 2) % 8], "D"))
                ax.scatter(ref, v, s=16, color=color, marker=marker, edgecolor=SURFACE, linewidth=0.5,
                           label=k.replace("_", " ").replace("method: ", ""))
        ax.set_title(coefficients[j], loc="left")
        ax.set_xlabel("reference")
    axes[0, 0].set_ylabel("predicted")
    axes[0, -1].legend(fontsize=7, loc="lower right")
    fig.suptitle("integrated loads", x=0.01, ha="left")
    fig.tight_layout()
    return _save(plt, fig, folder, name)


def write_cp(folder, f, y, group, cases, errors, loads, values, columns, params, coefficients):
    """Cp Fit charts: error summary (Cp and loads), Cp parity, loads parity and the model's own charts."""
    plt = _start(folder)
    panels = [(f"{k}: RMS error", error_rows(e)) for k, e in errors.items()]
    out = [bars(plt, folder, "summary.png", panels),
           parity(plt, folder, "Cp_parity.png", "Cp", y, [("fit", f.fitted, errors["Cp"]["fit"]),
                  ("cross-validated", f.cross_validated, errors["Cp"]["cross_validated"])], group, cases),
           loads_parity(plt, folder, "loads_parity.png", loads,
                        [k for k in loads[0] if k != "reference" and not k.startswith("method: ")], coefficients)]
    out += model_charts(plt, folder, "Cp", f, values, columns, params, cases)
    return [p for p in out if p]


def write_cp_max(folder, f, cases, fields, errors, y, group, label, parity_errors, loads, values, columns, params,
                 coefficients):
    """Cp Max Calibration charts: parity of what was fitted (windward Cp or loads), each configuration's Cp Max
    Factor along the body, integrated loads."""
    plt = _start(folder)
    out = [parity(plt, folder, "parity.png", label, y, [("fit", f.fitted, parity_errors["fit"]),
                  ("cross-validated", f.cross_validated, parity_errors["cross_validated"])], group, cases)]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    s = np.linspace(0.0, 1.0, 101)
    for i, (name, _, _, c0, c1, c2, _, _) in enumerate(fields):
        ax.plot(s, c0 + c1 * s + c2 * s * s, color=CATEGORICAL[i % 8], label=name)
    ax.set_xlabel("x / L")
    ax.set_ylabel("Cp Max Factor")
    ax.set_title("Cp Max Factor along each configuration", loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out.append(_save(plt, fig, folder, "Cp_max_factors.png"))
    out.append(bars(plt, folder, "summary.png", [(f"{k}: RMS error", error_rows(e)) for k, e in errors.items()]))
    if loads:
        out.append(loads_parity(plt, folder, "loads_parity.png", loads, [k for k in loads[0] if k != "reference"],
                                coefficients))
    out += model_charts(plt, folder, "Cp_max_factor", f, values, columns, params, cases)
    return [p for p in out if p]
