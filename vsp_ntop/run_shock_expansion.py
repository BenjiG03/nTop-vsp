"""Shock-expansion forces and moments at every supersonic flight condition, traced on an OpenVSP model's structured
surface grids and summed over its exposed (CompGeom) faces.

    python -m vsp_ntop.run_shock_expansion SETTINGS_FILE
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import pressure
from . import shock_expansion as se
from . import vspgrid
from .common import DriverError, Log, Settings, main_wrapper, openvsp_dir, write_table
from .flight import Flight, table
from .geometry import wind_axes
from .run_local_inclination import HEADER, frame

SEPARATED = ("freestream", "gabeaud")
GAMMA = 1.4


def model_faces(s: Settings, base, components, log):
    """(grid, exposed faces (cell, centroids, outward vector areas)) of the model's chosen components, in metres."""
    model = s.text("model").strip()
    if not model.lower().endswith(".vsp3"):
        model += ".vsp3"
    path = base + ".ntvsp.compgeom.vspgeom"
    for stale in (path, base + ".ntvsp.compgeom.vkey"):
        if os.path.isfile(stale):
            os.remove(stale)
    surfaces = vspgrid.model_grids(model, components, openvsp_dir(s), os.path.dirname(base), log, path,
                                   os.path.basename(base) + ".ntvsp.grid", s.real("timeout_s", 3600))
    g = se.grid([x.nodes for x in surfaces])
    tri, surf = vspgrid.exposed_faces(path, surfaces)
    vec = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    keep = np.linalg.norm(vec, axis=1) > 1e-12 * np.linalg.norm(vec, axis=1).max()
    tri, surf, vec = tri[keep], surf[keep], vec[keep]
    centroid = tri.mean(axis=1)
    cell = se.locate(g, centroid, surf)
    vec *= np.sign(np.sum(vec * g.normal[cell], axis=1))[:, None]  # outward, as the cell
    names = sorted({f"{x.name} ({x.kind})" for x in surfaces})
    log(f"{len(g.surf)} grid cells on {len(surfaces)} surfaces of {', '.join(names)}; {len(tri)} exposed faces, "
        f"wetted area {np.linalg.norm(vec, axis=1).sum():.6g} m^2 of the grids' {np.linalg.norm(g.area, axis=1).sum():.6g}")
    return g, (cell, centroid, vec), np.array([surfaces[k].name for k in surf])


def main(settings_path):
    s = Settings(settings_path)
    work = os.path.abspath(s.text("work_dir"))
    case = s.text("case")
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    base = os.path.join(work, case)
    flight = s.text("flight").strip()
    fl = Flight(flight)
    rows = table(flight + ".ntvsp.inviscid.csv")
    lo, hi = s.real("mach_min"), s.real("mach_max")
    conds = rows[(rows["Mach"] >= lo) & (rows["Mach"] < hi)].reset_index(drop=True)
    components = s.text("components").strip().lower()
    leading = s.text("leading", "auto").strip().lower()
    separated = s.text("separated", "freestream").strip().lower()
    threshold = s.real("threshold", 5.0)
    tip_start = s.text("tip_start", "tangent_cone").strip().lower()
    if tip_start not in se.TIP_STARTS:
        raise DriverError(f"tip_start = {tip_start}: expected one of {', '.join(se.TIP_STARTS)}")
    if leading not in se.LEADING or separated not in SEPARATED:
        raise DriverError(f"leading = {leading}, separated = {separated}: expected one of {', '.join(se.LEADING)}, and "
                          f"one of {', '.join(SEPARATED)}")
    if not 0.0 < threshold < 90.0:
        raise DriverError(f"Shock Threshold = {threshold:g} degrees: expected between 0 and 90")
    sub = sorted(set(conds["Mach"][conds["Mach"] <= 1.0]))
    if sub:
        raise DriverError(f"shock-expansion needs a supersonic freestream: the flight condition has Mach "
                          f"{', '.join(f'{m:g}' for m in sub)} in [Mach Min, Mach Max); set Mach Min above 1")
    g, faces, owner = model_faces(s, base, components, log)
    log(f"shock-expansion ({components}; leading edges {leading}, tips {tip_start}, separated faces {separated}, shocks above "
        f"{threshold:g} degrees): {len(conds)} of {len(rows)} conditions in Mach [{lo:g}, {hi:g})")
    axes = frame([s.real(f"aft_{c}") for c in "xyz"], [s.real(f"up_{c}") for c in "xyz"])
    R = np.column_stack(axes)
    kw = dict(gamma=GAMMA, leading=leading, separated=separated, threshold_deg=threshold, tip_start=tip_start)
    removed = pressure.clear(base)
    c6 = se.coefficients(g, conds, axes, fl.ref, faces=faces, **kw)
    out = pd.DataFrame(c6, columns=HEADER[3:9])
    for i, k in enumerate(HEADER[:3]):
        out.insert(i, k, conds[k].to_numpy(float))
    for k, v in zip(HEADER[9:], (fl.ref[0], fl.ref[2], fl.ref[2], *fl.ref[3])):  # every moment over Sref cref
        out[k] = v
    if s.integer("export_pressure", 0):
        cell, centroid, vec = faces
        pressure.write_faces(base, centroid, vec, owner)
        cases = pressure.cases_at(fl, conds)
        for (m, a, b), at in cases.groupby(["Mach", "AoA", "Beta"]):
            cp = se.march(se.trace(g, R @ wind_axes(a, b)[0], threshold), m, GAMMA, leading, separated, threshold,
                           tip_start)[0]
            for row in at.itertuples():
                pressure.write(base, row.Case, centroid, row.Pressure + row.Dynamic_Pressure * cp[cell])
        log(f"pressures (Pa) at the {len(cell)} exposed face centroids of flight condition cases "
            f"{', '.join(str(int(n)) for n in sorted(cases['Case']))}: {case}.ntvsp.pressure.<Case>.csv")
    elif removed:
        log(f"removed {removed} pressure files of an earlier run (Export Pressures is off)")
    write_table(base + ".ntvsp.coefficients.csv", out)
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
