"""Cp Fit: a model of reference surface pressures (CFD) from the methods' per-face Cp and local flow variables,
integrated over the faces to loads.

The faces are the first method's (from its Export Pressures); the other methods' faces and the reference points are
mapped to them by nearest centroid. Local variables per face: delta, its inclination to the flow; Mach; phi, its angle
around the body axis; x/L along its component; the crossflow Mach number M sin alpha.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import aerofit as af
from . import mesh_kernels as mk
from . import pressure
from .common import DriverError, Settings
from .flight import Flight
from .geometry import compressibility, wind_axes
from .reference import parse_aliases, read_columns

CP_BASIS = ("1", "sin(delta)", "sin(delta)^2", "Mach", "1/sqrt(|Mach^2-1|)", "cos(phi)", "x/L", "Mach sin(alpha)")
TABLE_NAMES = ("Mach", "AoA", "Beta", "x", "y", "z", "Cp")
LENGTH_UNITS = {"m": 1.0, "mm": 1e-3, "in": 0.0254, "ft": 0.3048}
LOADS = ("CA", "CY", "CN", "Cl", "Cm", "Cn")
FORMAT = "ntvsp-cp-fit"
FAR = 0.02  # faces farther than this x the surface's length from any reference point are left out of the fit


def columns(loc):
    """The linear basis columns of local variables."""
    s = np.sin(loc["delta"])
    return {"1": np.ones_like(s), "sin(delta)": s, "sin(delta)^2": s * s, "Mach": loc["Mach"],
            "1/sqrt(|Mach^2-1|)": compressibility(loc["Mach"]), "cos(phi)": loc["cos_phi"], "x/L": loc["x_frac"],
            "Mach sin(alpha)": loc["crossflow"]}


def inputs(kind, loc, params=None):
    """Kriging's inputs (the local variables) or PySR's (with sin delta and 1/sqrt(|M^2 - 1|)); and the geometry
    parameters."""
    if kind == "kriging":
        return af.model_inputs(kind, dict(loc), params)
    return af.model_inputs(kind, {**loc, "sin_delta": np.sin(loc["delta"]), "pg": compressibility(loc["Mach"])},
                           params)


def _frame(s):
    from .run_local_inclination import frame
    try:
        return np.column_stack(frame([s.real(f"aft_{c}", d) for c, d in zip("xyz", (1, 0, 0))],
                                     [s.real(f"up_{c}", d) for c, d in zip("xyz", (0, 0, 1))]))
    except DriverError as e:
        raise DriverError(f"{s.path}: {e}")


class Method:
    """One contribution's exported Cp: faces (m, m^2, unit normals), body axes, flight condition, Mach range, scale."""

    def __init__(self, c):
        self.name = c.get("name", "") or c.get("kind", "")
        self.base = c.get("results", "").strip()
        self.mach_min, self.mach_max = float(c.get("mach_min", 0.0)), float(c.get("mach_max", 1e9))
        self.scale = float(c.get("scale", 1.0))
        faces = pressure.read_faces(self.base)
        if faces is None:
            raise DriverError(f"{self.name}: {pressure.faces_path(self.base)} not found or from an older run: switch "
                              "on Export Pressures (VSPAERO: Centroids) in its analysis and run it again")
        self.centroids, self.vector_areas, self.unit_normals, self.components = faces
        s = Settings(self.base + ".ntvsp.settings.txt")
        self.flight = Flight(s.text("flight"))
        self.R = _frame(s)

    def cp(self, cond):
        """Cp on its faces at ``cond`` (Mach, AoA, Beta): zeros outside its Mach range, None where not exported."""
        if not self.mach_min <= cond["Mach"] < self.mach_max:
            return np.zeros(len(self.centroids))
        rows = pressure.cases_at(self.flight, pd.DataFrame([cond]))
        for row in rows.itertuples():
            got = pressure.read(self.base, row.Case, len(self.centroids))
            if got is None:
                continue
            points, cp = got
            if len(cp) < len(self.centroids) or np.abs(points - self.centroids).max() > 1e-6 * (
                    1.0 + np.abs(self.centroids).max()):
                raise DriverError(f"{pressure.path(self.base, row.Case)} does not list the faces of "
                                  f"{pressure.faces_path(self.base)}: run {self.name} again")
            return self.scale * cp
        return None


class Surface:
    """The integration faces (the first method's), the other methods mapped onto them, and local variables."""

    def __init__(self, methods, log, label=""):
        if not methods:
            raise DriverError(f"{label}: connect at least one method (a contribution with exported pressures)")
        first = methods[0]
        self.methods = methods
        self.centroids, self.S, self.components = first.centroids, first.vector_areas, first.components
        self.R, self.ref = first.R, first.flight.ref
        self.area = np.linalg.norm(self.S, axis=1)
        self.unit_normals = first.unit_normals
        self.normals = self.unit_normals @ self.R  # the method's own (the Body's, or the faces')
        x = self.centroids @ self.R[:, 0]
        self.length = float(np.ptp(x)) or 1.0
        self.x_frac = np.zeros(len(x))
        for comp in np.unique(self.components):
            at = self.components == comp
            self.x_frac[at] = (x[at] - x[at].min()) / (np.ptp(x[at]) or 1.0)
        self.index = {}
        for m in methods[1:]:
            d, self.index[m.name] = cKDTree(m.centroids).query(self.centroids)
            log(f"{label}: {m.name} mapped to {first.name}'s {len(self.area)} faces (nearest centroid; up to "
                f"{d.max() / self.length:.2%} of the length apart)")

    def values(self, cond):
        """method -> Cp on the faces at ``cond``, or None if a method in its Mach range has no pressures there."""
        out = {}
        for m in self.methods:
            cp = m.cp(cond)
            if cp is None:
                return None
            out[m.name] = cp if m.name not in self.index else cp[self.index[m.name]]
        return out

    def local(self, cond):
        v = wind_axes(cond["AoA"], cond["Beta"])[0]
        n = self.normals
        yz = np.hypot(n[:, 1], n[:, 2])
        mach = np.full(len(n), float(cond["Mach"]))
        return {"delta": np.arcsin(np.clip(-(n @ v), -1.0, 1.0)), "Mach": mach,
                "cos_phi": np.where(yz > 1e-9, -n[:, 2] / np.maximum(yz, 1e-9), 0.0), "x_frac": self.x_frac,
                "crossflow": mach * np.sin(np.radians(cond["AoA"]))}

    def loads(self, cp):
        """CA, CY, CN, Cl, Cm, Cn (body axes, moments over Sref cref about the flight condition's point) of ``cp``."""
        arm = self.centroids - np.asarray(self.ref[3], float)
        raw = np.hstack([cp @ self.S, cp @ np.cross(arm, self.S)])
        return mk.to_coefficients(raw[None, :], self.R, self.ref)[0]


def reference_table(path, aliases, unit):
    """[(condition, points (m), Cp)] of a reference surface pressure table, one per Mach, AoA, Beta."""
    if unit not in LENGTH_UNITS:
        raise DriverError(f"length unit {unit}: expected one of {', '.join(LENGTH_UNITS)}")
    header, cols = read_columns(path)
    names = parse_aliases(aliases, TABLE_NAMES)
    t = {}
    for name in TABLE_NAMES:
        column, factor = names.get(name, (name, 1.0))
        if column in cols:
            t[name] = cols[column] * factor
        elif name == "Beta" and name not in names:
            t[name] = np.zeros(len(next(iter(cols.values()))))
        else:
            raise DriverError(f"{path} has no column {column} ({name}; columns: {', '.join(header)}): give an alias")
        if np.isnan(t[name]).any():
            raise DriverError(f"{path}: column {column} ({name}) has empty or non-numeric values")
    keys = np.round(np.column_stack([t["Mach"], t["AoA"], t["Beta"]]), 6)
    unique, at = np.unique(keys, axis=0, return_inverse=True)
    points = np.column_stack([t["x"], t["y"], t["z"]]) * LENGTH_UNITS[unit]
    return [({"Mach": float(u[0]), "AoA": float(u[1]), "Beta": float(u[2])}, points[at.ravel() == i],
             t["Cp"][at.ravel() == i]) for i, u in enumerate(unique)]


def significant(loads, names=LOADS, tol=1e-6):
    """Load coefficients (``names``) whose reference is more than round-off: above ``tol`` x the largest reference
    load."""
    ref = np.abs([x["reference"] for x in loads])
    return [c for j, c in enumerate(names) if ref[:, j].max() > tol * ref.max()]


def evaluate(kind, model, values, loc, params=None):
    return af.evaluate(kind, model, values, columns(loc), inputs(kind, loc, params), params)


def save_recipe(path, f, methods, errors, training, settings, parameters):
    model = {"terms": [vars(t) for t in f.terms]} if f.kind == "linear" else {"state": f.state}
    af.save_recipe(path, {"format": FORMAT, "version": 1, "alpha_unit": "deg", "basis": list(CP_BASIS),
                          "methods": list(methods), "model": f.kind, **model, "errors": errors, "training": training,
                          "settings": settings, "parameters": parameters})


def load_recipe(path):
    import json
    try:
        with open(path, encoding="utf-8") as fh:
            r = json.load(fh)
    except (OSError, ValueError) as e:
        raise DriverError(f"recipe {path}: {e}")
    if r.get("format") != FORMAT:
        raise DriverError(f"{path} is not a Cp Fit recipe" + (" (it is an Aero Fit recipe: use Apply Aero Fit)"
                                                              if r.get("format") == af.FORMAT else ""))
    kind = r["model"]
    r["fitted"] = (kind, [af.Term(**t) for t in r["terms"]] if kind == "linear" else r["state"])
    r["needs"] = sorted(af.model_methods(*r["fitted"]))
    return r
