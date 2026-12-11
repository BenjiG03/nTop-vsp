"""Local inclination (Modified Newtonian, tangent wedge, tangent cone) forces and moments summed over faces: the
exposed surface of an OpenVSP model's wings, bodies or both, or any triangle mesh.

    python -m vsp_ntop.run_local_inclination model_faces MODEL COMPONENTS VSP_DIR BASE   (faces of a model)
    python -m vsp_ntop.run_local_inclination mesh_faces BASE                             (faces of <BASE>.ntvsp.mesh.stl)
    python -m vsp_ntop.run_local_inclination SETTINGS_FILE                               (the solve)
"""
from __future__ import annotations

import os
import struct
import sys

import numpy as np
import pandas as pd

from . import accounting as AC
from . import local_methods as lm
from . import mesh_kernels as mk
from . import pressure
from . import vspgrid
from .common import (DriverError, Log, Settings, find_openvsp, main_wrapper, run_vspscript, vsp_path,
                     write_point_map, write_table)
from .flight import Flight, table
from .geometry import wind_axes

MM = 0.001
ALIGNED_DEG = 25.0  # a face is aligned when the Body's normal at its centroid is within this of its own normal
ALIGNED_COS = np.cos(np.radians(ALIGNED_DEG))
MIN_ALIGNED_SHARE = 0.5  # below this share of the mesh area aligned
CP_MAX_MODES = ("modified", "classical")
METHODS = ("newtonian", "tangent_wedge", "tangent_cone")
COMPONENTS = ("all", "wings", "bodies")  # of an OpenVSP model: Wing components are wings, every other kind a body
# The Tangent Wedge block's default Body, a sphere 10 km from the origin; the block writes the Body's value at this
# centre as body_check (metres): -radius when the default is left in place
NO_BODY_CENTER_MM = (-1.0e7, -1.0e7, -1.0e7)
NO_BODY_RADIUS_MM = 2.5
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
    """(centroids, vector areas, kept) of the mesh's triangles, in the file's units: ``kept`` marks the
    non-degenerate triangles, the ones returned."""
    tri = read_stl(stl_path)
    vec = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    keep = faces_kept(tri)
    return tri[keep].mean(axis=1), vec[keep], keep


def faces_kept(tri):
    """The non-degenerate triangles of (n, 3, 3)."""
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    return area > 1e-12 * max(area.max(), 1e-300)


def write_stl(path, triangles):
    """Triangles (n, 3, 3) as a binary STL."""
    tri = np.asarray(triangles, np.float32)
    rec = np.zeros(len(tri), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = tri
    with open(path, "wb") as f:
        f.write(bytes(80) + struct.pack("<I", len(tri)))
        f.write(rec.tobytes())


def read_tri(path):
    """Cart3D ``.tri``: (vertices (n, 3), triangles (m, 3) 0-based, tags (m,))."""
    v = open(path).read().split()
    nv, nt = int(v[0]), int(v[1])
    xyz = np.array(v[2:2 + 3 * nv], float).reshape(nv, 3)
    k = 2 + 3 * nv
    tris = np.array(v[k:k + 3 * nt], int).reshape(nt, 3) - 1
    tags = np.array(v[k + 3 * nt:k + 4 * nt], int)
    if len(tags) != nt:
        raise DriverError(f"{path}: {len(tags)} component tags for {nt} triangles")
    return xyz, tris, tags


def read_tkey(path):
    """OpenVSP's tag key: tag number -> tag name (``<component>_S_Surf<i>``)."""
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        tag, _, name = line.strip().partition(",")
        if tag.isdigit() and name:
            out[int(tag)] = name
    return out


def component_of(tag_name, kinds):
    """The component (a key of ``kinds``) a tag name belongs to: the longest name it starts with."""
    hits = [n for n in kinds if tag_name == n or tag_name.startswith(n + "_")]
    if not hits:
        raise DriverError(f"OpenVSP tag {tag_name} matches no component of the model")
    return max(hits, key=len)


def model_script(model, tri):
    """Load the model, list its components, intersect them (CompGeom) and export the exposed surface with its
    component tags (Cart3D)."""
    return "\n".join([
        "void main()", "{", f'    ReadVSPFile( "{vsp_path(model)}" );', "    Update();",
        "    array< string > @ids = FindGeoms();",
        '    if ( ids.size() == 0 ) { Print( "ERR the model has no components" ); return; }',
        "    for ( int i = 0; i < int( ids.size() ); i++ ) "
        '{ Print( "NTVSP_GEOM|" + GetGeomTypeName( ids[i] ) + "|" + GetGeomName( ids[i] ) ); }',
        "    string mesh = ComputeCompGeom( SET_ALL, false, 0 );",
        '    if ( mesh == "" ) { Print( "ERR CompGeom made no mesh" ); return; }',
        f'    ExportFile( "{vsp_path(tri)}", SET_SHOWN, EXPORT_CART3D );', '    Print( "NTVSP_OK" );', "}", ""])


def select_faces(xyz, tris, tags, tag_names, kinds, components):
    """Triangles (k, 3, 3) of the chosen components, turned outward by the whole (closed) mesh's volume, each one's
    component (an index into the names), and the components' names."""
    tri = xyz[tris]
    vec = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if (tri.mean(axis=1) * vec).sum() < 0.0:
        tri = tri[:, ::-1]
    comp = {t: component_of(n, kinds) for t, n in tag_names.items()}
    missing = sorted(set(tags.tolist()) - set(comp))
    if missing:
        raise DriverError(f"OpenVSP tags {missing} are not in the tag key")
    want = {t for t, c in comp.items() if components == "all" or (kinds[c] == "Wing") == (components == "wings")}
    keep = np.isin(tags, list(want))
    if not keep.any():
        raise DriverError(f"the OpenVSP model has no {components} (components: "
                          f"{', '.join(f'{n} ({k})' for n, k in kinds.items())})")
    names = sorted({comp[t] for t in np.unique(tags[keep]).tolist()})
    part = np.array([names.index(comp[t]) for t in tags[keep].tolist()], int)
    return tri[keep], part, names


def model_faces(model, components, vsp_dir, base):
    """Step 1: the exposed surface of the model's chosen components (``components``: all, wings or bodies) as
    ``<base>.ntvsp.mesh.stl`` (mm), each face's component (``.mesh_parts.csv``) and the faces' point map for nTop
    (x, y, z, area)."""
    if components not in COMPONENTS:
        raise DriverError(f"components = {components}: expected one of {', '.join(COMPONENTS)}")
    if not model.lower().endswith(".vsp3"):
        model += ".vsp3"
    if not os.path.isfile(model):
        raise DriverError(f"OpenVSP model {model} not found")
    for stale in (".tri", ".tkey"):
        if os.path.isfile(base + stale):
            os.remove(base + stale)
    work, stem = os.path.split(os.path.abspath(base))
    log = Log(base + ".ntvsp.mesh.log")
    text = run_vspscript(find_openvsp(vsp_dir), model_script(model, base + ".tri"),
                         work, stem + ".compgeom", log)
    kinds = {}
    for line in text.splitlines():
        v = line.strip().split("|", 2)
        if len(v) == 3 and v[0] == "NTVSP_GEOM":
            kinds[v[2]] = v[1]
    xyz, tris, tags = read_tri(base + ".tri")
    tri, part, names = select_faces(xyz, tris, tags, read_tkey(base + ".tkey"), kinds, components)
    tri, part, buried = whole_wing_faces(model, tri, part, names, vsp_dir, work, stem, log)
    write_stl(base + ".ntvsp.mesh.stl", tri / MM)
    n = _write_faces(base, part, names, components, buried, os.path.abspath(model))
    log(f"{n} faces of {', '.join(names)}, the exposed surface ({components}) of {os.path.basename(model)}")
    log.close()
    return n


def _triangles(P):
    """Outward triangles of a structured surface (nu, nw, 3), closed in w (as ``shock_expansion.grid``)."""
    P = np.asarray(P, float)
    if np.abs(P[:, -1] - P[:, 0]).max() <= 1e-9 * np.ptp(P.reshape(-1, 3), axis=0).max():
        P = P[:, :-1]
    A, B = P[:-1], P[1:]
    C, D = np.roll(B, -1, axis=1), np.roll(A, -1, axis=1)
    t = np.concatenate([np.stack([A, B, C], axis=-2).reshape(-1, 3, 3), np.stack([A, C, D], axis=-2).reshape(-1, 3, 3)])
    v = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return t if np.sum(t.mean(axis=1) * v) >= 0.0 else t[:, ::-1]


def whole_wing_faces(model, tri, part, names, vsp_dir, work, stem, log):
    """Force Accounting Whole Wing: the wing's own surface (its OpenVSP grid, an extended root's cap left out)
    replaces its exposed faces. Returns (triangles, part, buried: faces inboard of the wing's own root)."""
    buried = np.zeros(len(tri), bool)
    wings = [w for w in AC.whole(AC.read_wings(model)) if w["Name"] in names]
    if not wings:
        return tri, part, buried
    grids = vspgrid.model_grids(model, "wings", vsp_dir, work, log, stem=stem + ".grid")
    for w in wings:
        k = names.index(w["Name"])
        own = np.concatenate([_triangles(s.nodes) for s in grids if s.name == w["Name"]])
        v = np.cross(own[:, 1] - own[:, 0], own[:, 2] - own[:, 0])
        n = v / np.maximum(np.linalg.norm(v, axis=1), 1e-300)[:, None]
        own = own[faces_kept(own) & ~AC.root_cap(own.mean(axis=1), n, w)]
        inside = AC.buried(own.mean(axis=1), w)
        tri, buried = np.concatenate([tri[part != k], own]), np.concatenate([buried[part != k], inside])
        part = np.concatenate([part[part != k], np.full(len(own), k)])
        log(f"{w['Name']} (Whole Wing): its own surface, {len(own)} faces, {inside.sum()} of them inside the body")
    return tri, part, buried


def mesh_faces(base):
    """The faces of ``<base>.ntvsp.mesh.stl`` (mm, written by nTop's Export Mesh), one part "Mesh"."""
    n = len(read_stl(base + ".ntvsp.mesh.stl"))
    return _write_faces(base, np.zeros(n, int), ["Mesh"], "mesh", np.zeros(n, bool), "")


def _write_faces(base, part, names, scope, buried, model):
    """Each kept face's part and whether it is inside the body (``.mesh_parts.csv``), the part names, the scope
    (all, wings, bodies or mesh), the OpenVSP model (for its Force Accounting) and the faces' point map for nTop (x,
    y, z in mm, area)."""
    c, s, kept = faces(base + ".ntvsp.mesh.stl")
    if not len(c):
        raise DriverError(f"{base}.ntvsp.mesh.stl has no faces")
    np.savetxt(base + ".ntvsp.mesh_parts.csv", np.column_stack([part[kept], buried[kept]]), fmt="%d")
    with open(base + ".ntvsp.mesh_part_names.txt", "w", encoding="utf-8") as f:
        f.write("".join(n + "\n" for n in names))
    with open(base + ".ntvsp.mesh_scope.txt", "w", encoding="utf-8") as f:
        f.write(scope + "\n" + model + "\n")
    write_point_map(base + ".ntvsp.mesh_faces.csv", c, np.linalg.norm(s, axis=1))
    return len(c)


def read_part_names(base):
    path = base + ".ntvsp.mesh_part_names.txt"
    if not os.path.isfile(path):
        raise DriverError(f"{path} not found; rerun the block (its faces predate component names)")
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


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
    """Stagnation Cp_max (Modified or Classical), before the faces' Cp Max Factor."""
    return cp_max_stagnation(mach, gamma) if mode == "modified" else 2.0


def _impact(method):
    """The tangent law's windward shape (wedge or cone), or None for Newtonian."""
    if method not in METHODS:
        raise DriverError(f"method = {method}: expected one of {', '.join(METHODS)}")
    return None if method == "newtonian" else method.split("_")[1]


def face_cp(normals, cp_max_factor, c, mode, gamma=1.4, method="newtonian", expansion="prandtl_meyer",
            separated="freestream"):
    """Cp of every face at condition ``c`` (Mach, AoA, Beta; ``normals`` in body axes x aft, y right, z up).
    Cp_max = the ``mode`` value times ``cp_max_factor`` (per face, or None for 1)."""
    v = wind_axes(c["AoA"], c["Beta"])[0]
    cpm = cp_max(c["Mach"], mode, gamma) * (1.0 if cp_max_factor is None else np.asarray(cp_max_factor, float))
    impact = _impact(method)
    if impact:
        return lm.tangent_wedge_cp(np.arcsin(np.clip(-(normals @ v), -1.0, 1.0)), c["Mach"], cpm, gamma, expansion,
                                   separated, impact=impact)
    return cpm * np.maximum(-(normals @ v), 0.0) ** 2


def coefficients(centroids, vector_areas, normals, cp_max_factor, conds, mode, axes, ref, gamma=1.4,
                 method="newtonian", expansion="prandtl_meyer", separated="freestream", carry=None):
    """DataFrame of HEADER, one row per condition (``conds``: DataFrame with Mach, AoA, Beta). Lengths in metres,
    areas in m^2. ``carry``: accounting.Carry, the fins' carry-over."""
    R = np.column_stack(axes)
    centre = np.asarray(ref[3], float)
    G = np.hstack([vector_areas, np.cross(centroids - centre, vector_areas)] + ([carry.columns] if carry else []))
    V, d_of = mk.directions(conds, R)
    machs = conds["Mach"].to_numpy(float)
    cpm_face = np.ones(len(normals)) if cp_max_factor is None else np.asarray(cp_max_factor, float)
    cpm_cond = np.array([cp_max(m, mode, gamma) for m in machs])
    impact = _impact(method)
    if impact:
        unique, m_of = np.unique(machs, return_inverse=True)
        laws = [mk.law_table(m, gamma, impact, expansion, separated) for m in unique]
        raw = mk.law_sums(normals, G, V, d_of, np.array([t[2] for t in laws]), np.array([t[0] for t in laws]),
                          np.array([t[1] for t in laws]), cpm_cond, cpm_face, m_of.ravel(), mk.TABLE_POINTS)
    else:
        raw = mk.newtonian_sums(normals, G, V, cpm_face)[d_of] * cpm_cond[:, None]
    raw, extra = raw[:, :6], raw[:, 6:]
    if carry:
        carry.apply(raw, extra, machs, centre)
    out = pd.DataFrame(mk.to_coefficients(raw, R, ref), columns=HEADER[3:9])
    out.insert(0, "Beta", conds["Beta"].to_numpy(float))
    out.insert(0, "AoA", conds["AoA"].to_numpy(float))
    out.insert(0, "Mach", machs)
    for k, v in zip(HEADER[9:], (ref[0], ref[2], ref[2], *centre)):  # every moment over Sref cref
        out[k] = v
    return out


def no_body(body_check):
    """Whether the Body is the block's placeholder: its value at the placeholder's centre is -radius."""
    return bool(np.isclose(body_check, -NO_BODY_RADIUS_MM * MM, rtol=1e-6, atol=0.0))


def read_values(base, centroids_mm):
    """nTop's values at the face centroids: (Cp Max Factor (n,), gradient (n, 3)), from its point-map exports (x, y,
    z in mm, then the value or vector), checked to list the faces in order."""
    out = []
    for suffix, width in (("cp_max_factor", 4), ("gradient", 6)):
        path = f"{base}.ntvsp.mesh_{suffix}.csv"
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


def unit_normals(gradients, vector_areas, log, own=None):
    """The implicit's unit normals; where its gradient vanishes or is not finite, or at ``own`` faces (inside the
    body), the face's own normal. Without gradients (None), the faces' own normals."""
    if gradients is None:
        log("normals: the faces' own (no Body)")
        return vector_areas / np.linalg.norm(vector_areas, axis=1)[:, None]
    if own is not None and own.any():
        n = vector_areas / np.linalg.norm(vector_areas, axis=1)[:, None]
        n[~own] = unit_normals(gradients[~own], vector_areas[~own], log)
        return n
    g = np.where(np.isfinite(gradients), gradients, 0.0)
    norm = np.linalg.norm(g, axis=1)
    bad = norm < 1e-9
    face = vector_areas / np.linalg.norm(vector_areas, axis=1)[:, None]
    n = np.where(bad[:, None], face, g / np.where(bad, 1.0, norm)[:, None])
    if bad.any():
        log(f"note: {int(bad.sum())} faces had no usable gradient; their own normals are used")
    cos = (n * face).sum(axis=1)
    flipped = cos < 0.0
    if flipped.mean() > 0.5:
        raise DriverError("the Body's gradient points against the faces' outward normals on most faces; is the Body "
                          "an implicit that is negative inside?")
    area = np.linalg.norm(vector_areas, axis=1)
    alignment = float((cos * area).sum() / area.sum())
    aligned = float(area[cos >= ALIGNED_COS].sum() / area.sum())
    log(f"Body normals against the faces: area-weighted mean cosine {alignment:.6f}; {100 * (1 - aligned):.1f}% of "
        f"the area has normals more than {ALIGNED_DEG:g} degrees off the Body's")
    if aligned < MIN_ALIGNED_SHARE:
        raise DriverError(
            f"the Body's normals at the face centroids do not match the faces ({100 * aligned:.0f}% of the area "
            f"within {ALIGNED_DEG:g} degrees, mean cosine {alignment:.3f}): the Body is not the model where the model "
            "is (a moved or scaled body, or a model in other length units than metres)")
    if aligned < 0.99:
        log("note: faces whose normals disagree with the Body's: is the Body the model, where the model is?")
    return n


def faces_base(s: Settings, base):
    """Where the faces are: the ``faces`` setting (the faces step's results base), else ``base``."""
    f = s.text("faces", "").strip()
    return os.path.abspath(f) if f else base


def model_mesh(s: Settings, base, log):
    """The faces in metres: (centroids, vector areas, unit normals, Cp Max Factor, component of each face). The
    normals are the Body's gradient (nTop's exports under ``base``), or the faces' own when the Body is the block's
    placeholder or the face is inside the body (a Whole Wing's)."""
    at = faces_base(s, base)
    c_mm, s_mm2, _ = faces(at + ".ntvsp.mesh.stl")
    parts = np.loadtxt(at + ".ntvsp.mesh_parts.csv", dtype=int, ndmin=2)
    if len(parts) != len(c_mm) or parts.shape[1] != 2:
        raise DriverError(f"{at}.ntvsp.mesh_parts.csv has {len(parts)} rows of {parts.shape[1]} for {len(c_mm)} faces "
                          "(rerun the faces step)")
    parts, inside = parts[:, 0], parts[:, 1].astype(bool)
    factor, gradient = read_values(base, c_mm)
    vector_areas = s_mm2 * MM * MM
    normals = unit_normals(None if no_body(s.real("body_check")) else gradient, vector_areas, log, inside)
    if not np.all(np.isfinite(factor)) or factor.min() < 0.0:
        raise DriverError("the Cp Max Factor is negative or not finite at some faces")
    if np.ptp(factor) > 0.0 or factor[0] != 1.0:
        log(f"Cp Max Factor from {factor.min():.4g} to {factor.max():.4g} over the faces")
    return c_mm * MM, vector_areas, normals, factor, parts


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
    impact = _impact(method)
    export = s.integer("export_pressure", 0) != 0
    expansion = s.text("expansion", "prandtl_meyer").strip().lower()
    separated = s.text("separated", "freestream").strip().lower()
    if expansion not in ("prandtl_meyer", "shadow") or separated not in ("freestream", "gabeaud"):
        raise DriverError(f"expansion = {expansion}, separated = {separated}: expected prandtl_meyer or shadow, and "
                          "freestream or gabeaud")
    if impact:
        sub = sorted(set(conds["Mach"][conds["Mach"] <= 1.0]))
        if sub:
            raise DriverError(f"the tangent {impact} needs a supersonic freestream: the flight condition has Mach "
                              f"{', '.join(f'{m:g}' for m in sub)} in [Mach Min, Mach Max); set Mach Min above 1")
    at = faces_base(s, base)
    with open(at + ".ntvsp.mesh_scope.txt", encoding="utf-8") as f:
        components, model = (f.read().splitlines() + [""])[:2]
    centroids, vector_areas, normals, factor, parts = model_mesh(s, base, log)
    names = np.array(read_part_names(at))[parts]
    fins = [f for f in AC.read_carryover(model) if f["Name"] in names] if model else []
    carry = AC.Carry(fins, names, centroids, vector_areas) if fins else None
    closure = np.linalg.norm(vector_areas.sum(axis=0)) / np.linalg.norm(vector_areas, axis=1).sum()
    law = ("Modified Newtonian" if not impact else
           f"tangent {impact} + {'Prandtl-Meyer' if expansion == 'prandtl_meyer' else 'Newtonian shadow'}"
           + (f" (separated faces: {separated})" if expansion == "prandtl_meyer" else ""))
    where = "the mesh" if components == "mesh" else f"the OpenVSP model ({components})"
    log(f"{law} on {where}: {len(centroids)} faces, wetted area {np.linalg.norm(vector_areas, axis=1).sum():.6g} m^2, "
        f"closure {closure:.1e}; {len(conds)} of {len(rows)} conditions in Mach [{lo:g}, {hi:g}); Cp_max {mode}")
    if closure > 1e-3 and components in ("all", "mesh"):
        log("note: the mesh is not closed (its vector areas do not sum to zero)")
    axes = frame([s.real(f"aft_{c}") for c in "xyz"], [s.real(f"up_{c}") for c in "xyz"])
    removed = pressure.clear(base)
    out = coefficients(centroids, vector_areas, normals, factor, conds, mode, axes, fl.ref, method=method,
                       expansion=expansion, separated=separated, carry=carry)
    if carry:
        AC.log_carry(carry.notes, log)
    if export:
        R = np.column_stack(axes)
        pressure.write_faces(base, centroids, vector_areas, normals, list(names))
        cases = pressure.cases_at(fl, conds)
        for (m, a, b), at in cases.groupby(["Mach", "AoA", "Beta"]):
            cp = face_cp(normals @ R, factor, {"Mach": m, "AoA": a, "Beta": b}, mode, method=method,
                         expansion=expansion, separated=separated)
            for row in at.itertuples():
                pressure.write(base, row.Case, centroids, cp)
        log(f"Cp at the {len(centroids)} face centroids of flight condition cases "
            f"{', '.join(str(int(n)) for n in sorted(cases['Case']))}: "
            f"{os.path.basename(base)}.ntvsp.cp.<Case>.csv")
    elif removed:
        log(f"removed {removed} Cp files of an earlier run (Export Pressures is off)")
    write_table(base + ".ntvsp.coefficients.csv", out)
    log("done")
    log.close()


def _faces_main(step, args):
    usage = {"model_faces": "model_faces MODEL COMPONENTS VSP_DIR BASE", "mesh_faces": "mesh_faces BASE"}[step]
    if len(args) != {"model_faces": 4, "mesh_faces": 1}[step]:
        sys.stderr.write(f"usage: python -m vsp_ntop.run_local_inclination {usage}\n")
        sys.exit(2)
    try:
        print(f"{(model_faces if step == 'model_faces' else mesh_faces)(*args)} faces")
    except DriverError as e:
        sys.stderr.write(f"ERROR: {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("model_faces", "mesh_faces"):
        _faces_main(sys.argv[1], sys.argv[2:])
    else:
        main_wrapper(main)
