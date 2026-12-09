"""Reference aero tables (CFD, test data): column aliases, conversion to a coefficient table, and interpolation onto
flight conditions."""
from __future__ import annotations

import csv
import os
import re

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .common import DriverError, write_csv
from .geometry import wind_axes

AXES = ("Mach", "AoA", "Beta", "Altitude")
WIND = ("CL", "CD", "CY", "Cl", "Cm", "Cn")  # wind-axis forces, body-axis moment signs (the database's)
NAMES = AXES + WIND + ("CA", "CN")
REF_COLUMNS = ("Sref", "Bref", "Cref", "Xref", "Yref", "Zref")
TOL = 1e-6
_ALIAS = re.compile(r"^\s*(\w+)\s*=\s*(.+?)\s*(?:([*/])\s*([-+0-9.eE]+))?\s*$")


def parse_aliases(items, names=NAMES):
    """``Name = Column`` or ``Name = Column * factor`` (or ``/ factor``) items, also several per item separated by
    ``;`` or new lines -> {name: (column, factor)}."""
    out = {}
    for item in items:
        for part in re.split(r"[;\n]", item or ""):
            if not part.strip():
                continue
            m = _ALIAS.match(part)
            if not m:
                raise DriverError(f"alias '{part.strip()}': write Name = Column, or Name = Column * factor")
            name, column, op, factor = m.groups()
            if name not in names:
                raise DriverError(f"alias '{part.strip()}': {name} is not one of {', '.join(names)} (case matters: CL "
                                  "lift, Cl rolling moment)")
            f = float(factor) if factor else 1.0
            out[name] = (column.strip(), 1.0 / f if op == "/" else f)
    return out


def read_columns(path):
    """Header and numeric columns of a delimited text table (comma, semicolon, tab or spaces)."""
    if not os.path.isfile(path):
        raise DriverError(f"reference table {path} not found")
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    lines = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    if len(lines) < 2:
        raise DriverError(f"{path}: needs a header row and at least one row of values")
    try:
        dialect = csv.Sniffer().sniff(lines[0], delimiters=",;\t ")
        rows = list(csv.reader(lines, dialect, skipinitialspace=True))
    except csv.Error:
        rows = [l.split() for l in lines]
    header = [h.strip() for h in rows[0]]
    cols = {h: [] for h in header}
    for i, r in enumerate(rows[1:], start=2):
        r = [v for v in r if v != ""] if len(r) > len(header) else r
        if len(r) != len(header):
            raise DriverError(f"{path} row {i}: {len(r)} values for {len(header)} columns")
        for h, v in zip(header, r):
            try:
                cols[h].append(float(v))
            except ValueError:
                cols[h].append(np.nan)
    return header, {h: np.asarray(v) for h, v in cols.items()}


def canonical(path, aliases):
    """{name: values} of the table's columns under the database's names, and the coefficients it gives (CL, CD, CY,
    Cl, Cm, Cn; CA and CN converted to CL and CD)."""
    header, cols = read_columns(path)
    out = {}
    for name in NAMES:
        column, factor = aliases.get(name, (name, 1.0))
        if column in cols:
            out[name] = cols[column] * factor
        elif name in aliases:
            raise DriverError(f"alias {name} = {column}: {path} has no column {column} (columns: {', '.join(header)})")
    for need in ("Mach", "AoA"):
        if need not in out:
            raise DriverError(f"{path} has no {need} column: give an alias, e.g. {need} = <column>")
    n = len(out["Mach"])
    out.setdefault("Beta", np.zeros(n))
    for name in AXES:
        if name in out and np.isnan(out[name]).any():
            raise DriverError(f"{path}: column {aliases.get(name, (name,))[0]} ({name}) has empty or non-numeric values")
    if "CL" not in out and "CD" not in out and "CA" in out and "CN" in out:  # body axes -> wind axes
        f = np.stack([out["CA"], out.get("CY", np.zeros(n)), out["CN"]], axis=1)
        w = [wind_axes(a, b) for a, b in zip(out["AoA"], out["Beta"])]
        for name, k in (("CD", 0), ("CL", 1)) + ((("CY", 2),) if "CY" in out else ()):
            out[name] = np.array([axes[k] @ fi for axes, fi in zip(w, f)])
    given = [c for c in WIND if c in out]
    if not given:
        raise DriverError(f"{path} has none of {', '.join(WIND)} (or CA and CN): give aliases for its coefficient "
                          "columns")
    return out, given


def write(base, data, given, ref, source):
    """The table as a coefficient table (wind axes, moments in body-axis signs; absent coefficients 0) and the list of
    coefficients it gives in ``<base>.ntvsp.reference.txt``."""
    alt = "Altitude" in data
    n = len(data["Mach"])
    header = ["Mach"] + (["Altitude"] if alt else []) + ["AoA", "Beta", "CD", "CY", "CL", "Cl", "Cm", "Cn"] + \
        list(REF_COLUMNS)
    cols = [data["Mach"]] + ([data["Altitude"]] if alt else []) + [data["AoA"], data["Beta"]] + \
        [np.nan_to_num(data[c]) if c in data else np.zeros(n) for c in ("CD", "CY", "CL", "Cl", "Cm", "Cn")]
    refs = [ref[0], ref[1], ref[2], *ref[3]]
    rows = [[float(c[i]) for c in cols] + refs for i in range(n)]
    write_csv(base + ".ntvsp.coefficients.csv", header, rows)
    with open(base + ".ntvsp.reference.txt", "w", encoding="utf-8") as f:
        f.write(f"coefficients = {';'.join(given)}\nsource = {source}\nrows = {n}\n")


class Reference:
    """A reference table written by ``write``: its coefficients interpolated (multilinear on its grid) at flight
    conditions and moved to another reference."""

    def __init__(self, base):
        base = base.strip()
        info = base + ".ntvsp.reference.txt"
        if not base or not os.path.isfile(info):
            raise DriverError(f"{info} not found: connect the output of Reference Aero Table (VSP)")
        self.base, self.name = base, os.path.basename(base)
        meta = {k.strip(): v.strip() for k, _, v in (l.partition("=") for l in open(info, encoding="utf-8")) if v}
        self.given = [c.strip() for c in meta["coefficients"].split(";") if c.strip()]
        with open(base + ".ntvsp.coefficients.csv", newline="", encoding="utf-8") as f:
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        r0 = rows[0]
        self.ref = (r0["Sref"], r0["Bref"], r0["Cref"], (r0["Xref"], r0["Yref"], r0["Zref"]))
        self.axes_names = [a for a in AXES if a in r0]
        keys = np.round([[r[a] for a in self.axes_names] for r in rows], 6)
        self.axes = [np.unique(keys[:, i]) for i in range(keys.shape[1])]
        values = np.full(tuple(len(a) for a in self.axes) + (6,), np.nan)
        idx = tuple(np.searchsorted(ax, keys[:, i]) for i, ax in enumerate(self.axes))
        if len(set(map(tuple, keys))) != len(rows):
            raise DriverError(f"{self.name}: two rows at the same {', '.join(self.axes_names)}")
        values[idx] = [[r[c] for c in WIND] for r in rows]
        self.filled = len(rows) / values[..., 0].size
        self.live = [i for i, ax in enumerate(self.axes) if len(ax) > 1]
        self.interp = None
        if self.live:
            grid = values.reshape([len(self.axes[i]) for i in self.live] + [6])  # drop the single-value axes
            self.interp = RegularGridInterpolator([self.axes[i] for i in self.live], grid, bounds_error=False,
                                                  fill_value=np.nan)
        self.values = values

    def describe(self):
        parts = [f"{a} {ax[0]:g} to {ax[-1]:g} ({len(ax)})" for a, ax in zip(self.axes_names, self.axes)]
        return f"{self.name}: {', '.join(self.given)} on {' x '.join(parts)}; grid {100 * self.filled:.0f}% filled"

    def raw(self, conds):
        """(n, 6) of CL, CD, CY, Cl, Cm, Cn on the table's own reference; NaN outside its grid or at missing points."""
        pts = np.array([[c[a] for a in self.axes_names] for c in conds], float)
        out = np.full((len(conds), 6), np.nan)
        dead = [i for i in range(len(self.axes)) if i not in self.live]
        ok = np.ones(len(conds), bool)
        for i in dead:
            ok &= np.abs(pts[:, i] - self.axes[i][0]) <= TOL * max(1.0, abs(self.axes[i][0]))
        if self.interp is None:
            out[ok] = self.values.reshape(6)
        elif ok.any():
            q = pts[ok][:, self.live]
            for j, i in enumerate(self.live):  # snap round-off at the grid's ends
                ax = self.axes[i]
                q[:, j] = np.where(np.abs(q[:, j] - ax[0]) <= TOL * max(1.0, abs(ax[0])), ax[0], q[:, j])
                q[:, j] = np.where(np.abs(q[:, j] - ax[-1]) <= TOL * max(1.0, abs(ax[-1])), ax[-1], q[:, j])
            out[ok] = self.interp(q)
        return out

    def at(self, conds, ref):
        """(n, 6) on reference ``ref`` = (S, b, c, point); NaN where the table has no value or no coefficient. Moving
        moments needs CL and CD; a missing CY counts as zero."""
        raw = self.raw(conds)
        arm = np.subtract(self.ref[3], ref[3])
        missing_force = [c for c in ("CL", "CD") if c not in self.given]
        moments = [c for c in ("Cl", "Cm", "Cn") if c in self.given]
        if np.linalg.norm(arm) > 1e-12 and moments and missing_force:
            raise DriverError(f"{self.name}: moving its moments to another moment point needs its forces; it lacks "
                              f"{', '.join(missing_force)}. Give the table's moment point equal to the flight "
                              "condition's, or give the forces")
        s, lengths = self.ref[0], np.array([self.ref[1], self.ref[2], self.ref[1]])
        S, L = ref[0], np.array([ref[1], ref[2], ref[1]])
        out = np.full_like(raw, np.nan)
        for i, (c, r) in enumerate(zip(conds, raw)):
            if np.isnan(r).all():
                continue
            v = np.nan_to_num(r)
            dv, lift, side = wind_axes(c["AoA"], c["Beta"])
            f = s * (v[1] * dv + v[2] * side + v[0] * lift)
            m = s * np.array([-v[3], v[4], -v[5]]) * lengths + np.cross(arm, f)
            m = m / (S * L)
            out[i] = [lift @ f / S, dv @ f / S, side @ f / S, -m[0], m[1], -m[2]]
            out[i][np.isnan(r)] = np.nan
        for j, c in enumerate(WIND):
            if c not in self.given:
                out[:, j] = np.nan
        return out
