"""Force Accounting of OpenVSP Model's wings for the solvers that sum faces (local inclination, shock-expansion).
Exposed Strip counts CompGeom's exposed faces; Whole Wing the wing's own surface, the part inside the body included;
Exposed Strip + Carry-over adds TR 1307's K_B(W) times each fin's normal force."""
from __future__ import annotations

import csv
import os

import numpy as np

from . import carryover as CO
from .vspmodel import MIRRORS


def _rows(model_vsp3, suffix):
    path = model_vsp3[:-5] + suffix
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _vec(r, k):
    return np.array([float(r[k + c]) for c in "xyz"])


def read_wings(model_vsp3):
    """OpenVSP Model's wings (``.ntvsp.wings.csv``; none for other models): name, accounting, root span (from the
    origin plane), extension, and per copy (span axis, plane normal, root leading edge)."""
    return [{"Name": r["Name"], "Accounting": r["Accounting"], "Root_Span": float(r["Root_Span"]),
             "Extended": float(r["Extended"]),
             "Copies": [(m * _vec(r, "S"), m * _vec(r, "N"), m * _vec(r, "Q")) for m in map(np.array, MIRRORS[r["Symmetry"]])]}
            for r in _rows(model_vsp3, ".ntvsp.wings.csv")]


def read_carryover(model_vsp3):
    """Each copy of the wings with Exposed Strip + Carry-over, as OpenVSP Model measured it (``.ntvsp.carryover.csv``)."""
    return [{k: (v if k in ("Name", "Body") else float(v)) for k, v in r.items()}
            for r in _rows(model_vsp3, ".ntvsp.carryover.csv")]


def whole(wings):
    """The wings whose own surface counts: Whole Wing."""
    return [w for w in wings if w["Accounting"] == "whole"]


def _copy(points, copies):
    """Each point's copy: the nearest copy plane with the point on its side of the origin plane."""
    score = np.stack([np.abs((points - q) @ n) + np.where(points @ s < 0.0, np.inf, 0.0) for s, n, q in copies])
    return np.argmin(score, axis=0)


def buried(points, wing):
    """Points of the wing inboard of its own root (inside the body it was extended into)."""
    along = np.einsum("ij,ij->i", points, np.array([wing["Copies"][c][0] for c in _copy(points, wing["Copies"])]))
    return along < wing["Root_Span"] * (1.0 - 1e-6)


def root_cap(points, normals, wing):
    """Faces of an extended root's cap (inside the body: not part of the wing); none without an Extension."""
    out = np.zeros(len(points), bool)
    if wing["Extended"] <= 0.0:
        return out
    for s, _, q in wing["Copies"]:
        tol = 1e-4 * (wing["Root_Span"] + wing["Extended"])
        out |= (np.abs(normals @ s) > 0.9) & (np.abs((points - q) @ s) < tol)
    return out


def carry_load(fin, mach, cache={}):
    """(K_B(W), where the carried lift acts, method) of one fin copy at ``mach``."""
    key = (fin["Name"], fin["Copy"], round(float(mach), 6))
    if key not in cache:
        k, xi, eta, method = CO.body_factor(mach, fin["Root"], fin["Semispan"], fin["Root_Chord"], fin["Tip_Chord"],
                                            fin["LE_Slope"], fin["Planform"], fin["Body_Width"], fin["Body_Length"])
        cache[key] = k, _vec(fin, "Q") + [xi, 0.0, 0.0] - eta * _vec(fin, "S"), method
    return cache[key]


class Carry:
    """Carry-over on summed faces: ``columns`` (F, J) each face's vector area along its fin copy's normal (0 off the
    fins' exposed parts), summed with the faces' Cp; ``apply`` adds K_B(W) times each sum along that normal."""

    def __init__(self, fins, names, centroids, vector_areas):
        self.fins = fins
        self.columns = np.zeros((len(centroids), len(fins)))
        for j, f in enumerate(fins):
            s, n, q = _vec(f, "S"), _vec(f, "N"), _vec(f, "Q")
            along = centroids @ s
            on = ((names == f["Name"]) & (along >= f["Root"] * (1.0 - 1e-6)) & (along <= 1.02 * f["Semispan"])
                  & (np.abs((centroids - q) @ n) <= 0.05 * f["Semispan"]))
            self.columns[on, j] = vector_areas[on] @ n

    def apply(self, raw, sums, machs, centre):
        """Add the carried loads to raw sums (k, 6) of Cp [S, arm x S] (``sums`` (k, J)); ``notes`` the K_B(W) used."""
        self.notes = notes = {}
        for j, f in enumerate(self.fins):
            n = _vec(f, "N")
            for m in np.unique(machs):
                k, at, method = carry_load(f, m)
                rows = machs == m
                load = k * sums[rows, j][:, None] * n
                raw[rows, :3] += load
                raw[rows, 3:] += np.cross(at - centre, load)
                notes[(f["Name"], float(m))] = k, method


def log_carry(notes, log):
    for (name, mach), (k, method) in sorted(notes.items()):
        log(f"carry-over (TR 1307): {name} at Mach {mach:g}: K_B(W) {k:.3f} ({method})")
