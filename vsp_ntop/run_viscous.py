"""Skin-friction forces and moments at every flight condition, summed over the faces another analysis exported its
pressures on (Export Pressures On: Local Inclination on Model or on Mesh, Shock-Expansion, VSPAERO, Apply Cp Fit).

    python -m vsp_ntop.run_viscous SETTINGS_FILE

Edge state from that analysis's Cp; laminar Blasius at Eckert's reference temperature, turbulent van Driest II (White),
sudden transition; running length downstream of the most upstream face centroid of the face's component, over the
cosine of the face's inclination; shear along the freestream projected on the face, fading out between 30 and 60
degrees leeward. Everything but the Reynolds numbers is computed once per (Mach, alpha, beta)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import mesh_kernels as mk
from . import pressure
from .common import DriverError, Log, Settings, main_wrapper, write_table
from .flight import Flight
from .run_local_inclination import frame

HEADER = ("Mach", "Altitude", "AoA", "Beta", "CA", "CY", "CN", "Cl", "Cm", "Cn", "Sref", "Bref", "Cref", "Xref", "Yref",
          "Zref")
GAMMA = 1.4
LAYERS = {"turbulent": lambda s: 0.0, "laminar": lambda s: 1e300, "transition": lambda s: s.real("transition_re")}
KEY = ["Mach", "AoA", "Beta"]


def upstream(points, V, chunk=32):
    """The most upstream point's distance along each direction: min over the points of x.V (D,)."""
    return np.concatenate([(points @ V[i:i + chunk].T).min(axis=0) for i in range(0, len(V), chunk)])


def friction(centroids, vector_areas, normals, points, cp, conds, axes, ref, transition, wall_t=0.0):
    """DataFrame of HEADER, one row per condition (``conds``: flight condition rows with Mach, Altitude, AoA, Beta,
    Temperature, Pressure). ``cp(mach, aoa, beta)``: the edge Cp of each face; running lengths start at the most
    upstream of ``points``. ``wall_t`` <= 0: adiabatic wall. Lengths in metres."""
    R = np.column_stack(axes)
    centre = np.asarray(ref[3], float)
    group = conds.groupby(KEY, sort=False).ngroup().to_numpy()
    order = np.argsort(group, kind="stable")
    first = conds.iloc[order].drop_duplicates(KEY)
    start = np.searchsorted(group[order], np.arange(len(first) + 1))
    V, d_of = mk.directions(first, R)
    machs = first["Mach"].to_numpy(float)
    edge = np.array([cp(m, a, b) for m, a, b in first[KEY].to_numpy(float)], float).reshape(len(first), len(normals))
    raw = mk.friction_sums(normals, centroids, centroids - centre, np.linalg.norm(vector_areas, axis=1), V, d_of,
                           upstream(points, V), machs, edge, start, conds["Temperature"].to_numpy(float)[order],
                           conds["Pressure"].to_numpy(float)[order], float(transition), float(wall_t), GAMMA)
    c6 = np.empty_like(raw)
    c6[order] = mk.to_coefficients(-raw, R, ref)  # friction acts along the sums' directions
    out = pd.DataFrame(c6, columns=HEADER[4:10])
    for i, k in enumerate(HEADER[:4]):
        out.insert(i, k, conds[k].to_numpy(float))
    for k, v in zip(HEADER[10:], (ref[0], ref[2], ref[2], *centre)):  # every moment over Sref cref
        out[k] = v
    return out


def edge_pressures(src, conds, centroids):
    """``cp(mach, aoa, beta)``: the Cp ``src`` exported on its faces (``centroids``) at each (Mach, AoA, Beta) of
    ``conds``, from any of its cases there."""
    n, scale = len(centroids), max(np.abs(centroids).max(), 1.0)
    table, missing = {}, []
    for key, rows in conds.groupby(KEY):
        got = next((v for v in (pressure.read(src, c, n) for c in rows["Case"]) if v is not None), None)
        if got is None:
            missing.append(key)
            continue
        pts, cp = got
        if len(cp) < n or np.abs(pts - centroids).max() > 1e-6 * scale:
            raise DriverError(f"{pressure.path(src, rows['Case'].iloc[0])} does not start with the Cp at the "
                              f"{n} faces of {pressure.faces_path(src)} (VSPAERO: export at centroids)")
        table[tuple(key)] = cp
    if missing:
        raise DriverError(f"no exported Cp at {len(missing)} of the conditions (Mach, alpha, beta), e.g. "
                          f"{', '.join(f'{m:g}, {a:g}, {b:g}' for m, a, b in missing[:3])}: run the pressure analysis "
                          "with Export Pressures On over this Flight Condition and Mach range")
    return lambda m, a, b: table[(m, a, b)]


def main(settings_path):
    s = Settings(settings_path)
    work = os.path.abspath(s.text("work_dir"))
    case = s.text("case")
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    base = os.path.join(work, case)
    fl = Flight(s.text("flight"))
    lo, hi = s.real("mach_min"), s.real("mach_max")
    conds = fl.table[(fl.table["Mach"] >= lo) & (fl.table["Mach"] < hi)].reset_index(drop=True)
    layer = s.text("boundary_layer", "transition").strip().lower()
    wall = s.text("wall", "adiabatic").strip().lower()
    if layer not in LAYERS or wall not in ("adiabatic", "fixed"):
        raise DriverError(f"boundary_layer = {layer}, wall = {wall}: expected {'/'.join(LAYERS)}, adiabatic/fixed")
    wall_t = s.real("wall_temperature") if wall == "fixed" else 0.0
    if wall == "fixed" and wall_t <= 0.0:
        raise DriverError(f"Wall Temperature {wall_t:g} K: give a positive temperature")
    src = os.path.abspath(s.text("pressures").strip())
    faces = pressure.read_faces(src)
    if faces is None:
        raise DriverError(f"no exported pressures at {src} ({os.path.basename(pressure.faces_path(src))} not found): "
                          "give the Results of an analysis run with Export Pressures On")
    centroids, vector_areas, normals, components = faces
    cp = edge_pressures(src, conds, centroids)
    axes = frame([s.real(f"aft_{c}") for c in "xyz"], [s.real(f"up_{c}") for c in "xyz"])
    names = list(dict.fromkeys(components))
    log(f"viscous correction on the faces of {os.path.basename(src)}: {len(centroids)} faces in {len(names)} "
        f"components; {len(conds)} of {len(fl.table)} conditions in Mach [{lo:g}, {hi:g}) "
        f"({len(conds.drop_duplicates(KEY))} Mach, alpha, beta); edge Cp from its exported pressures; {layer} boundary "
        "layer, " + ("adiabatic wall" if wall_t <= 0.0 else f"wall at {wall_t:g} K"))
    out = None
    for name in names:  # each component's running lengths start at its own most upstream face
        k = components == name
        one = friction(centroids[k], vector_areas[k], normals[k], centroids[k], lambda m, a, b, k=k: cp(m, a, b)[k],
                       conds, axes, fl.ref, LAYERS[layer](s), wall_t)
        if out is None:
            out = one
        else:
            out[list(HEADER[4:10])] += one[list(HEADER[4:10])]
    write_table(base + ".ntvsp.coefficients.csv", out)
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
