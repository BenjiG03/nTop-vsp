"""Surface Cp point maps shared by the analyses, one per flight condition case, and the faces they lie on (for Cp
Fit). Pressures are derived where needed (p = p_inf + q Cp): Surface Pressure (VSP), Surface Pressure Jump (VSP)."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from .common import write_point_map

KINDS = ("cp", "cp_jump")  # Cp on surfaces; Cp on a sheet's normal side minus the other (vortex lattice)


def path(base, case, kind="cp"):
    return f"{base}.ntvsp.{kind}.{int(case)}.csv"


def faces_path(base):
    return f"{base}.ntvsp.pressure_faces.csv"


def clear(base):
    """Remove Cp files of an earlier run under ``base``; returns how many."""
    n = 0
    if os.path.isfile(faces_path(base)):
        os.remove(faces_path(base))
    for kind in KINDS:
        for f in glob.glob(glob.escape(base) + f".ntvsp.{kind}.*.csv"):
            os.remove(f)
            n += 1
    return n


def cases_at(flight, conds):
    """The flight condition rows (DataFrame) at the Mach numbers, angles of attack and sideslips of ``conds``
    (DataFrame), at any altitude."""
    def key(d):
        return pd.MultiIndex.from_arrays([d[c].round(9) for c in ("Mach", "AoA", "Beta")])
    return flight.table[key(flight.table).isin(key(conds))]


def write(base, case, points, cp, kind="cp"):
    """Write one point map: ``points`` (n, 3) in metres, then Cp (n)."""
    target = path(base, case, kind)
    write_point_map(target, points, cp)
    return target


def write_faces(base, centroids, vector_areas, normals, components):
    """The faces whose centroids lead every Cp file: centroids (m), outward vector areas (m^2), the unit normals the
    method used (the Body's where it had one, else the mesh's), component."""
    t = pd.DataFrame(np.hstack([centroids, vector_areas, normals]),
                     columns=["x", "y", "z", "Sx", "Sy", "Sz", "nx", "ny", "nz"])
    t["Component"] = list(components)
    t.to_csv(faces_path(base), index=False)


def read_faces(base):
    """(centroids (n, 3), vector areas (n, 3), unit normals (n, 3), components (n,)) of write_faces, or None."""
    if not os.path.isfile(faces_path(base)):
        return None
    t = pd.read_csv(faces_path(base), dtype={"Component": str})
    if "nx" not in t:
        return None
    return (t[["x", "y", "z"]].to_numpy(float), t[["Sx", "Sy", "Sz"]].to_numpy(float),
            t[["nx", "ny", "nz"]].to_numpy(float), t["Component"].to_numpy(str))


def read(base, case, n):
    """Points (n, 3) and Cp of the first ``n`` rows of a case's Cp file, or None."""
    p = path(base, case)
    if not os.path.isfile(p):
        return None
    v = pd.read_csv(p, header=None, dtype=float, nrows=n).to_numpy()
    return v[:, :3], v[:, 3]
