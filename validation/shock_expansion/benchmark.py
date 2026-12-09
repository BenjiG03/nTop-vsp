"""Shock-expansion timings on an OpenVSP model, and its Cp at one condition.

    VSP_PATH=<OpenVSP folder> .venv/Scripts/python validation/shock_expansion/benchmark.py <model.vsp3>

Writes results/benchmark.md and results/benchmark_cp.png.
"""
from __future__ import annotations

import os
import shutil
import sys
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from vsp_ntop import shock_expansion as se  # noqa: E402
from vsp_ntop import vspgrid  # noqa: E402
from vsp_ntop.geometry import wind_axes  # noqa: E402

WORK = os.path.join(ROOT, "runs", "shock_expansion")
OUT = os.path.join(HERE, "results")
KINDS = ("tip", "ridge", "boundary", "stagnation", "unfinished")


def best(f, n=5):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - t0)
    return min(times), out


def main(model):
    os.makedirs(WORK, exist_ok=True)
    local = os.path.join(WORK, os.path.basename(model))
    shutil.copy(model, local)
    t0 = time.perf_counter()
    surfaces = vspgrid.model_grids(local, log=lambda m: None)
    t_vsp = time.perf_counter() - t0
    t_grid, g = best(lambda: se.grid([P for *_, P in surfaces]), 3)
    v = wind_axes(4.0, 0.0)[0]
    se.march(se.trace(g, v), 2.0)  # compile
    t_trace, t = best(lambda: se.trace(g, v))
    t_march, (cp, _) = best(lambda: se.march(t, 2.0))
    se._LAWS.clear()
    t_law, _ = best(lambda: (se._LAWS.clear(), se.law(2.0)), 3)
    conds = pd.DataFrame([{"Mach": m, "AoA": a, "Beta": b} for m in np.linspace(1.4, 5.0, 19)
                          for a in np.arange(-4.0, 16.1, 1.0) for b in (0.0, 4.0)])
    se._LAWS.clear()
    axes = tuple(np.eye(3))
    t0 = time.perf_counter()
    se.coefficients(g, conds, axes, (1.0, 1.0, 1.0, (0.0, 0.0, 0.0)))
    t_sweep = time.perf_counter() - t0
    names = sorted({f"{n} ({k})" for k, n, *_ in surfaces})
    lines = [f"# Benchmark: {os.path.basename(model)}", "",
             f"{len(surfaces)} surfaces ({', '.join(names)}), {len(g.surf)} cells. Warm, best of 5, "
             f"{os.cpu_count()} threads.", "",
             "| step | time (ms) |", "|---|---|",
             f"| OpenVSP grids (vspscript, once) | {1e3 * t_vsp:.0f} |", f"| grid geometry (once) | {1e3 * t_grid:.1f} |",
             f"| start tables, per Mach | {1e3 * t_law:.1f} |", f"| trace, per flow direction | {1e3 * t_trace:.1f} |",
             f"| march, per Mach and direction | {1e3 * t_march:.2f} |",
             f"| sweep of {len(conds)} conditions (19 Mach x 21 alpha x 2 beta; altitude is free) | {1e3 * t_sweep:.0f} |", "",
             "Trace stops at Mach 2, alpha 4: " + ", ".join(f"{k} {np.mean(t.kind == i):.1%}" for i, k in enumerate(KINDS))
             + f"; cells past at least one compression corner {np.mean(t.count > 0):.1%}."]
    with open(os.path.join(OUT, "benchmark.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    fig, axs = plt.subplots(2, 1, figsize=(10, 8))
    for ax, up in zip(axs, (True, False)):
        sel = (g.normal[:, 2] > 0.0) == up
        o = np.argsort(g.centroid[sel, 2] * (1 if up else -1))
        sc = ax.scatter(g.centroid[sel, 0][o], g.centroid[sel, 1][o], c=cp[sel][o], s=2, cmap="viridis", vmin=-0.3, vmax=0.4)
        ax.set(aspect="equal", title=f"{'upper' if up else 'lower'} surface Cp, Mach 2, alpha 4", xlabel="x (m)", ylabel="y (m)")
        fig.colorbar(sc, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "benchmark_cp.png"), dpi=130)


if __name__ == "__main__":
    main(sys.argv[1])
