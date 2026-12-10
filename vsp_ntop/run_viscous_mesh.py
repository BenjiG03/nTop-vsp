"""Skin-friction forces and moments at every flight condition, summed over the exposed faces of an OpenVSP model's
wings, bodies or both (``run_local_inclination model_faces`` lists them).

    python -m vsp_ntop.run_viscous_mesh SETTINGS_FILE

Edge state from the inviscid Cp (Modified Newtonian, or the freestream); laminar Blasius at Eckert's reference
temperature, turbulent van Driest II (White), sudden transition; running length downstream of the most upstream point of
the face's component, over the cosine of the face's inclination; shear along the freestream projected on the face, fading out
between 30 and 60 degrees leeward. Everything but the Reynolds numbers is computed once per (Mach, alpha, beta)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import mesh_kernels as mk
from .common import DriverError, Log, Settings, main_wrapper, write_table
from .flight import Flight
from .run_local_inclination import CP_MAX_MODES, MM, cp_max, faces_kept, frame, model_mesh, read_stl

HEADER = ("Mach", "Altitude", "AoA", "Beta", "CA", "CY", "CN", "Cl", "Cm", "Cn", "Sref", "Bref", "Cref", "Xref", "Yref",
          "Zref")
GAMMA = 1.4
INVISCID = ("newtonian", "freestream")
LAYERS = {"turbulent": lambda s: 0.0, "laminar": lambda s: 1e300, "transition": lambda s: s.real("transition_re")}
KEY = ["Mach", "AoA", "Beta"]


def upstream(vertices, V, chunk=32):
    """The most upstream point's distance along each direction: min over the vertices of x.V (D,)."""
    return np.concatenate([(vertices @ V[i:i + chunk].T).min(axis=0) for i in range(0, len(V), chunk)])


def friction(centroids, vector_areas, normals, vertices, cp_max_field, conds, mode, inviscid, axes, ref,
             transition, wall_t=0.0):
    """DataFrame of HEADER, one row per condition (``conds``: flight condition rows with Mach, Altitude, AoA, Beta,
    Temperature, Pressure). ``wall_t`` <= 0: adiabatic wall. Lengths in metres."""
    R = np.column_stack(axes)
    centre = np.asarray(ref[3], float)
    group = conds.groupby(KEY, sort=False).ngroup().to_numpy()
    order = np.argsort(group, kind="stable")
    first = conds.iloc[order].drop_duplicates(KEY)
    start = np.searchsorted(group[order], np.arange(len(first) + 1))
    V, d_of = mk.directions(first, R)
    machs = first["Mach"].to_numpy(float)
    field = mode == "user"
    cpm_face = np.asarray(cp_max_field, float) if field else np.ones(len(normals))
    cpm_cond = np.array([1.0 if field else cp_max(m, mode, GAMMA) for m in machs])
    raw = mk.friction_sums(normals, centroids, centroids - centre, np.linalg.norm(vector_areas, axis=1), V, d_of,
                           upstream(vertices, V), machs, cpm_cond, cpm_face, field, inviscid == "newtonian", start,
                           conds["Temperature"].to_numpy(float)[order], conds["Pressure"].to_numpy(float)[order],
                           float(transition), float(wall_t), GAMMA)
    c6 = np.empty_like(raw)
    c6[order] = mk.to_coefficients(-raw, R, ref)  # friction acts along the sums' directions
    out = pd.DataFrame(c6, columns=HEADER[4:10])
    for i, k in enumerate(HEADER[:4]):
        out.insert(i, k, conds[k].to_numpy(float))
    for k, v in zip(HEADER[10:], (ref[0], ref[2], ref[2], *centre)):  # every moment over Sref cref
        out[k] = v
    return out


def main(settings_path):
    s = Settings(settings_path)
    work = os.path.abspath(s.text("work_dir"))
    case = s.text("case")
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    base = os.path.join(work, case)
    fl = Flight(s.text("flight"))
    lo, hi = s.real("mach_min"), s.real("mach_max")
    conds = fl.table[(fl.table["Mach"] >= lo) & (fl.table["Mach"] < hi)].reset_index(drop=True)
    mode = s.text("stagnation").strip().lower()
    inviscid = s.text("inviscid", "newtonian").strip().lower()
    layer = s.text("boundary_layer", "transition").strip().lower()
    wall = s.text("wall", "adiabatic").strip().lower()
    if (mode not in CP_MAX_MODES or inviscid not in INVISCID or layer not in LAYERS
            or wall not in ("adiabatic", "fixed")):
        raise DriverError(f"stagnation = {mode}, inviscid = {inviscid}, boundary_layer = {layer}, wall = {wall}: "
                          f"expected {'/'.join(CP_MAX_MODES)}, {'/'.join(INVISCID)}, {'/'.join(LAYERS)}, "
                          "adiabatic/fixed")
    wall_t = s.real("wall_temperature") if wall == "fixed" else 0.0
    if wall == "fixed" and wall_t <= 0.0:
        raise DriverError(f"Wall Temperature {wall_t:g} K: give a positive temperature")
    stale = base + ".ntvsp.mesh_cp_max.csv"
    if mode != "user" and os.path.isfile(stale):
        os.remove(stale)
    centroids, vector_areas, normals, cp_max_field, parts = model_mesh(s, base, mode == "user", log)
    tri = read_stl(base + ".ntvsp.mesh.stl")
    tri = tri[faces_kept(tri)] * MM
    axes = frame([s.real(f"aft_{c}") for c in "xyz"], [s.real(f"up_{c}") for c in "xyz"])
    n_inv = len(conds.drop_duplicates(KEY))
    log(f"viscous correction on the OpenVSP model ({s.text('components')}): {len(centroids)} faces in "
        f"{parts.max() + 1} components; {len(conds)} of {len(fl.table)} conditions in Mach "
        f"[{lo:g}, {hi:g}) ({n_inv} Mach, alpha, beta); edge Cp {inviscid}"
        + (f" (Cp_max {mode})" if inviscid == "newtonian" else "") + f"; {layer} boundary layer, "
        + ("adiabatic wall" if wall_t <= 0.0 else f"wall at {wall_t:g} K"))
    out = None
    for p in range(parts.max() + 1):  # each component's running lengths start at its own most upstream point
        k = parts == p
        one = friction(centroids[k], vector_areas[k], normals[k], np.unique(tri[k].reshape(-1, 3), axis=0),
                       None if cp_max_field is None else cp_max_field[k], conds, mode, inviscid, axes, fl.ref,
                       LAYERS[layer](s), wall_t)
        if out is None:
            out = one
        else:
            out[list(HEADER[4:10])] += one[list(HEADER[4:10])]
    write_table(base + ".ntvsp.coefficients.csv", out)
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
