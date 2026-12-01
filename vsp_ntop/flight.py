"""Flight conditions shared by every analysis: Mach and altitude through the US Standard Atmosphere 1976."""
from __future__ import annotations

import os
from functools import cached_property

import numpy as np
import pandas as pd

from .common import DriverError, Settings

POINT_COLUMNS = ("Point", "Mach", "Altitude", "Altitude_ft", "Temperature", "Pressure", "Density", "Speed_of_Sound",
                 "Velocity", "Dynamic_Pressure", "Dynamic_Viscosity", "Re_per_m", "Re_cref")
REFERENCE_COLUMNS = ("Sref", "Bref", "Cref", "Xref", "Yref", "Zref")
CONDITION_COLUMNS = ("Case", "Point", "Mach", "Altitude", "AoA", "Beta", "Temperature", "Pressure", "Density",
                     "Velocity", "Dynamic_Pressure", "Re_cref") + REFERENCE_COLUMNS
INVISCID_COLUMNS = ("Mach", "AoA", "Beta") + REFERENCE_COLUMNS
FEET = 0.3048
TOL = 1e-6


def same(a, b, tol=TOL):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def table(path):
    """A Flight Condition CSV as a DataFrame of floats."""
    if not os.path.isfile(path):
        raise DriverError(f"{path} not found; connect the output of Flight Condition (VSP)")
    return pd.read_csv(path, dtype=float)


def _rows(path):
    return table(path).to_dict("records")


def distinct(values):
    """Distinct values (``same`` tolerance), in order of first appearance."""
    out = []
    for v in pd.unique(np.asarray(values, float)):
        if not any(same(v, u) for u in out):
            out.append(float(v))
    return out


class Flight:
    """A Flight Condition's results: ``points``, ``table`` (DataFrame) or ``conditions`` (dicts) and ``ref`` =
    (Sref, bref, cref, (x, y, z)) in metres."""

    def __init__(self, base):
        base = base.strip()
        if not base:
            raise DriverError("no Flight Condition connected")
        self.base = base
        s = Settings(base + ".ntvsp.settings.txt")
        self.ref = (s.real("sref"), s.real("bref"), s.real("cref"), (s.real("xref"), s.real("yref"), s.real("zref")))
        self.points = _rows(base + ".ntvsp.points.csv")
        self.table = table(base + ".ntvsp.flight.csv")

    @cached_property
    def conditions(self):
        return self.table.to_dict("records")

    def machs(self):
        """Distinct Mach numbers, in order of first appearance."""
        return distinct([p["Mach"] for p in self.points])

    def angles(self, key):
        return distinct(self.table[key])

    def point_at(self, mach, re_cref=None):
        """The flight point with this Mach number (and Reynolds number, when several share the Mach number)."""
        cands = [p for p in self.points if same(p["Mach"], mach)]
        if not cands:
            return None
        if re_cref is None or len(cands) == 1:
            return cands[0]
        return min(cands, key=lambda p: abs(p["Re_cref"] - re_cref))

    def describe(self):
        n = len(self.points)
        machs = ", ".join("%g" % p["Mach"] for p in self.points)
        alts = ", ".join("%g" % p["Altitude"] for p in self.points)
        return (f"{n} flight point{'s' if n != 1 else ''} (Mach {machs}; altitude {alts} m), "
                f"{len(self.angles('AoA'))} angles of attack, {len(self.angles('Beta'))} sideslips: "
                f"{len(self.table)} conditions")
