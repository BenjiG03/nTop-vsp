"""Modified Newtonian or tangent-wedge forces and moments of an implicit body, integrated over nTop's mesh of it.

    python -m vsp_ntop.run_newtonian_mesh faces STL_FILE FACES_CSV      (step 1, from the block)
    python -m vsp_ntop.run_newtonian_mesh SETTINGS_FILE                  (step 2)
"""
from __future__ import annotations

import os
import struct
import sys

import numpy as np
import pandas as pd

from . import local_methods as lm
from . import mesh_kernels as mk
from . import pressure
from .common import DriverError, Log, Settings, main_wrapper, write_point_map, write_table
from .flight import Flight, table
from .geometry import wind_axes

MM = 0.001
ALIGNED_DEG = 25.0  # a face is aligned when the Body's normal at its centroid is within this of its own normal
ALIGNED_COS = np.cos(np.radians(ALIGNED_DEG))
MIN_ALIGNED_SHARE = 0.5  # below this share of the mesh area aligned
CP_MAX_MODES = ("modified", "classical", "user")
HEADER = ("Mach", "AoA", "Beta", "CA", "CY", "CN", "Cl", "Cm", "Cn", "Sref", "Bref", "Cref", "Xref", "Yref", "Zref")


def read_stl(path):
    """Triangles of an ASCII or binary STL as an (n, 3, 3) array, in the file's units."""
    if not os.path.isfile(path):
        raise DriverError(f"mesh file {path} not found")
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            return rec["v"].astype(float)
    verts = [[float(t) for t in line.split()[1:4]] for line in data.decode("ascii", "ignore").splitlines()
             if line.strip().startswith("vertex")]
    if not verts or len(verts) % 3:
        raise DriverError(f"{path} is not an STL file with triangles")
    return np.asarray(verts, dtype=float).reshape(-1, 3, 3)


def faces(stl_path):
    """(centroids, vector areas) of the mesh's non-degenerate triangles, in the file's units."""
    tri = read_stl(stl_path)
    vec = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(vec, axis=1)
    keep = area > 1e-12 * max(area.max(), 1e-300)
    return tri[keep].mean(axis=1), vec[keep]


def write_faces(stl_path, out_csv):
    """Step 1: the faces' centroids and areas as a point map for nTop (x, y, z, area; no header)."""
    c, s = faces(stl_path)
    write_point_map(out_csv, c, np.linalg.norm(s, axis=1))
    return len(c)


def cp_max_stagnation(mach, gamma=1.4):
    """Stagnation pressure coefficient: behind a normal shock above Mach 1 (Rayleigh pitot), isentropic below."""
    if mach <= 0:
        return 1.0
    m2 = mach * mach
    if mach > 1.0:
        p02 = ((gamma + 1) ** 2 * m2 / (4 * gamma * m2 - 2 * (gamma - 1))) ** (gamma / (gamma - 1)) * \
            (1 - gamma + 2 * gamma * m2) / (gamma + 1)
    else:
        p02 = (1 + 0.5 * (gamma - 1) * m2) ** (gamma / (gamma - 1))
    return 2.0 / (gamma * m2) * (p02 - 1.0)


def frame(aft, up):
    x = np.asarray(aft, float)
    x = x / np.linalg.norm(x)
    z = np.asarray(up, float)
    z = z - x * (z @ x)
    if np.linalg.norm(z) < 1e-9:
        raise DriverError("Up Axis is parallel to Aft Axis")
    z = z / np.linalg.norm(z)
    return x, np.cross(z, x), z


def cp_max(mach, mode, gamma=1.4):
    """Cp_max common to the faces (Modified or Classical; User Defined is per face)."""
    return cp_max_stagnation(mach, gamma) if mode == "modified" else 2.0


def face_cp(normals, cp_max_field, c, mode, gamma=1.4, method="newtonian", expansion="prandtl_meyer",
            separated="freestream", impact="wedge"):
    """Cp of every face at condition ``c`` (Mach, AoA, Beta; ``normals`` in body axes x aft, y right, z up)."""
    v = wind_axes(c["AoA"], c["Beta"])[0]
    cpm = cp_max_field if mode == "user" else cp_max(c["Mach"], mode, gamma)
    if method == "tangent_wedge":
        return lm.tangent_wedge_cp(np.arcsin(np.clip(-(normals @ v), -1.0, 1.0)), c["Mach"], cpm, gamma, expansion,
                                   separated, impact=impact)
    return cpm * np.maximum(-(normals @ v), 0.0) ** 2


def coefficients(centroids, vector_areas, normals, cp_max_field, conds, mode, axes, ref, gamma=1.4,
                 method="newtonian", expansion="prandtl_meyer", separated="freestream", impact="wedge"):
    """DataFrame of HEADER, one row per condition (``conds``: DataFrame with Mach, AoA, Beta). Lengths in metres,
    areas in m^2."""
    R = np.column_stack(axes)
    centre = np.asarray(ref[3], float)
    G = np.hstack([vector_areas, np.cross(centroids - centre, vector_areas)])
    V, d_of = mk.directions(conds, R)
    machs = conds["Mach"].to_numpy(float)
    field = mode == "user"
    cpm_face = np.asarray(cp_max_field, float) if field else np.ones(len(normals))
    cpm_cond = np.array([1.0 if field else cp_max(m, mode, gamma) for m in machs])
    if method == "tangent_wedge":
        unique, m_of = np.unique(machs, return_inverse=True)
        laws = [mk.law_table(m, gamma, impact, expansion, separated) for m in unique]
        raw = mk.law_sums(normals, G, V, d_of, np.array([t[2] for t in laws]), np.array([t[0] for t in laws]),
                          np.array([t[1] for t in laws]), cpm_cond, cpm_face, field, m_of.ravel(), mk.TABLE_POINTS)
    else:
        raw = mk.newtonian_sums(normals, G, V, cpm_face)[d_of] * cpm_cond[:, None]
    out = pd.DataFrame(mk.to_coefficients(raw, R, ref), columns=HEADER[3:9])
    out.insert(0, "Beta", conds["Beta"].to_numpy(float))
    out.insert(0, "AoA", conds["AoA"].to_numpy(float))
    out.insert(0, "Mach", machs)
    for k, v in zip(HEADER[9:], (ref[0], ref[2], ref[2], *centre)):  # every moment over Sref cref
        out[k] = v
    return out


def read_values(base, centroids_mm, user_cp_max):
    """nTop's values at the face centroids: (Cp Max Field or None, gradient (n, 3)), from its point-map exports (x, y,
    z in mm, then the value or vector), checked to list the faces in order."""
    out = []
    for suffix, width in (("cp_max", 4), ("gradient", 6)):
        path = f"{base}.ntvsp.mesh_{suffix}.csv"
        if suffix == "cp_max" and not user_cp_max:
            out.append(None)
            continue
        if not os.path.isfile(path):
            raise DriverError(f"{path} not found (nTop's evaluation of the body at the face centroids)")
        v = pd.read_csv(path, header=None, dtype=float).to_numpy()
        if v.shape != (len(centroids_mm), width):
            raise DriverError(f"{path}: {v.shape[0]} rows of {v.shape[1]} values, expected {len(centroids_mm)} rows of "
                              f"{width} (one per face)")
        gap = np.abs(v[:, :3] - centroids_mm).max()
        if gap > 1e-3 * max(1.0, np.abs(centroids_mm).max()):
            raise DriverError(f"{path} does not list the faces in the mesh's order (points {gap:.3g} mm apart)")
        out.append(v[:, 3] if width == 4 else v[:, 3:6])
    return out


def unit_normals(gradients, vector_areas, log):
    """The implicit's unit normals; where its gradient vanishes or is not finite, the face's own normal."""
    g = np.where(np.isfinite(gradients), gradients, 0.0)
    norm = np.linalg.norm(g, axis=1)
    bad = norm < 1e-9
    face = vector_areas / np.linalg.norm(vector_areas, axis=1)[:, None]
    n = np.where(bad[:, None], face, g / np.where(bad, 1.0, norm)[:, None])
    if bad.any():
        log(f"note: {int(bad.sum())} faces had no usable gradient; their mesh normals are used")
    cos = (n * face).sum(axis=1)
    flipped = cos < 0.0
    if flipped.mean() > 0.5:
        raise DriverError("the body's gradient points against the mesh's outward normals on most faces; is the body "
                          "an implicit that is negative inside?")
    area = np.linalg.norm(vector_areas, axis=1)
    alignment = float((cos * area).sum() / area.sum())
    aligned = float(area[cos >= ALIGNED_COS].sum() / area.sum())
    log(f"Body normals against Mesh faces: area-weighted mean cosine {alignment:.6f}; {100 * (1 - aligned):.1f}% of "
        f"the mesh area has normals more than {ALIGNED_DEG:g} degrees off the Body's")
    if aligned < MIN_ALIGNED_SHARE:
        raise DriverError(
            f"the Body's normals at the face centroids do not match the Mesh's faces ({100 * aligned:.0f}% of the mesh "
            f"area within {ALIGNED_DEG:g} degrees, mean cosine {alignment:.3f}): the Mesh is not a mesh of the Body "
            "where it is, for example an imported mesh in other length units, a moved or scaled body, or face "
            "centroids that nTop read or wrote in other units than millimetres")
    if aligned < 0.99:
        log("note: faces whose normals disagree with the Body's are often parts of the mesh inside the Body (OpenVSP's "
            "wing extensions into the fuselage, overlapping components); their pressure is still summed")
    return n


def face_normals(vector_areas, centroids):
    """Unit outward normals of the faces. The mesh should be closed with outward faces; one whose faces point inward
    on the whole (negative enclosed volume) is turned round."""
    n = vector_areas / np.linalg.norm(vector_areas, axis=1)[:, None]
    volume = (centroids * vector_areas).sum() / 3.0
    return (n, False) if volume >= 0.0 else (-n, True)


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
    mode = s.text("stagnation").strip().lower()
    if mode not in CP_MAX_MODES:
        raise DriverError(f"stagnation = {mode}: expected one of {', '.join(CP_MAX_MODES)}")
    method = s.text("method", "newtonian").strip().lower()
    impact = s.text("impact", "wedge").strip().lower()
    export = s.integer("export_pressure", 0) != 0
    expansion = s.text("expansion", "prandtl_meyer").strip().lower()
    separated = s.text("separated", "freestream").strip().lower()
    if method not in ("newtonian", "tangent_wedge"):
        raise DriverError(f"method = {method}: expected newtonian or tangent_wedge")
    if impact not in ("wedge", "cone"):
        raise DriverError(f"impact = {impact}: expected wedge or cone")
    if expansion not in ("prandtl_meyer", "shadow") or separated not in ("freestream", "gabeaud"):
        raise DriverError(f"expansion = {expansion}, separated = {separated}: expected prandtl_meyer or shadow, and "
                          "freestream or gabeaud")
    if method == "tangent_wedge":
        sub = sorted(set(conds["Mach"][conds["Mach"] <= 1.0]))
        if sub:
            raise DriverError(f"the tangent wedge needs a supersonic freestream: the flight condition has Mach "
                              f"{', '.join(f'{m:g}' for m in sub)} in [Mach Min, Mach Max); set Mach Min above 1")
    stale = base + ".ntvsp.mesh_cp_max.csv"
    if mode != "user" and os.path.isfile(stale):  # left by an earlier User Defined run of this case
        os.remove(stale)
    c_mm, s_mm2 = faces(base + ".ntvsp.mesh.stl")
    cp_max_field, gradient = read_values(base, c_mm, mode == "user")
    centroids, vector_areas = c_mm * MM, s_mm2 * MM * MM
    _, flipped = face_normals(vector_areas, centroids)
    if flipped:
        vector_areas = -vector_areas
        log("note: the mesh's faces point inward (negative enclosed volume); they are turned round")
    normals = unit_normals(gradient, vector_areas, log)
    closure = np.linalg.norm(vector_areas.sum(axis=0)) / np.linalg.norm(vector_areas, axis=1).sum()
    law = ("Modified Newtonian" if method == "newtonian" else
           f"tangent {impact} + {'Prandtl-Meyer' if expansion == 'prandtl_meyer' else 'Newtonian shadow'}"
           + (f" (separated faces: {separated})" if expansion == "prandtl_meyer" else ""))
    log(f"{law} on mesh: {len(c_mm)} faces, wetted area {np.linalg.norm(vector_areas, axis=1).sum():.6g} "
        f"m^2, closure {closure:.1e}; {len(conds)} of {len(rows)} conditions in Mach [{lo:g}, {hi:g}); Cp_max {mode}")
    if closure > 1e-3:
        log("note: the mesh is not closed (its vector areas do not sum to zero)")
    axes = frame([s.real(f"aft_{c}") for c in "xyz"], [s.real(f"up_{c}") for c in "xyz"])
    removed = pressure.clear(base)
    out = coefficients(centroids, vector_areas, normals, cp_max_field, conds, mode, axes, fl.ref, method=method,
                       expansion=expansion, separated=separated, impact=impact)
    if export:
        R = np.column_stack(axes)
        cases = pressure.cases_at(fl, conds)
        for (m, a, b), at in cases.groupby(["Mach", "AoA", "Beta"]):
            cp = face_cp(normals @ R, cp_max_field, {"Mach": m, "AoA": a, "Beta": b}, mode, method=method,
                         expansion=expansion, separated=separated, impact=impact)
            for row in at.itertuples():
                pressure.write(base, row.Case, centroids, row.Pressure + row.Dynamic_Pressure * cp)
        log(f"pressures (Pa) at the {len(centroids)} face centroids of flight condition cases "
            f"{', '.join(str(int(n)) for n in sorted(cases['Case']))}: "
            f"{os.path.basename(base)}.ntvsp.pressure.<Case>.csv")
    elif removed:
        log(f"removed {removed} pressure files of an earlier run (Export Pressures is off)")
    write_table(base + ".ntvsp.coefficients.csv", out)
    log("done")
    log.close()


def _faces_main():
    if len(sys.argv) != 4:
        sys.stderr.write("usage: python -m vsp_ntop.run_newtonian_mesh faces STL_FILE FACES_CSV\n")
        sys.exit(2)
    try:
        n = write_faces(sys.argv[2], sys.argv[3])
        print(f"{n} faces")
    except DriverError as e:
        sys.stderr.write(f"ERROR: {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "faces":
        _faces_main()
    else:
        main_wrapper(main)
