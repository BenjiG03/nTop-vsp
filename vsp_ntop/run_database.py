"""Aero database: the sum of any number of aerodynamic contributions on one flight condition, driven from nTop.

    python -m vsp_ntop.run_database SETTINGS_FILE
"""
from __future__ import annotations

import csv
import itertools
import os
import re

import numpy as np
import pandas as pd

from .common import DriverError, Log, Settings, main_wrapper, write_table
from .flight import Flight

COEFFICIENTS = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
TOL = 1e-6


# --- axes

def wind_to_body(cd, cy, cl, alpha, beta):
    """Body-axis force(s) (..., 3) from wind-axis coefficients (scalars or arrays)."""
    v, lift, side = (np.moveaxis(np.asarray(e), 0, -1) for e in _wind(alpha, beta))
    return (np.asarray(cd)[..., None] * v + np.asarray(cy)[..., None] * side + np.asarray(cl)[..., None] * lift)


def body_to_wind(f, alpha, beta):
    """(CL, CD, CY) of body-axis force(s) ``f`` (..., 3)."""
    v, lift, side = (np.moveaxis(np.asarray(e), 0, -1) for e in _wind(alpha, beta))
    return (lift * f).sum(-1), (v * f).sum(-1), (side * f).sum(-1)


def _wind(alpha, beta):
    a, b = np.radians(np.asarray(alpha, float)), np.radians(np.asarray(beta, float))
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    zero = np.zeros_like(ca)
    return np.array([ca * cb, -sb + zero, sa * cb]), np.array([-sa, zero, ca]), np.array([ca * sb, cb + zero, sa * sb])


# --- interpolation

class Grid:
    """Values on a Mach x alpha x beta tensor grid (some axes may hold one value, some points may be missing),
    interpolated multilinearly. ``keys`` (k, 3) Mach, alpha, beta; ``values`` (k, n)."""

    def __init__(self, name, keys, values):
        self.name = name
        keys = np.round(np.asarray(keys, float).reshape(-1, 3), 6)
        values = np.asarray(values, float).reshape(len(keys), -1)
        dup = pd.DataFrame(keys).duplicated().to_numpy()
        if dup.any():
            m, a, b = keys[np.flatnonzero(dup)[0]]
            raise DriverError(f"{name}: two sets of values at Mach {m:g}, alpha {a:g}, beta {b:g}")
        self.axes = [np.unique(keys[:, i]) for i in range(3)]
        idx = tuple(np.searchsorted(ax, keys[:, i]) for i, ax in enumerate(self.axes))
        self.values = np.full(tuple(len(ax) for ax in self.axes) + (values.shape[1],), np.nan)
        self.values[idx] = values

    def _bracket(self, i, x, what, conds):
        """(index, weight of the next index) of the grid values around ``x`` (array) on axis ``i``; a value within
        TOL of a grid value takes it alone."""
        ax = self.axes[i]
        if len(ax) == 1:
            bad = np.flatnonzero(np.abs(ax[0] - x) > TOL)
            if len(bad):
                raise DriverError(f"{self.name} has {what} {ax[0]:g} only; the database asks for {what} "
                                  f"{x[bad[0]]:g} ({conds(bad[0])})")
            return np.zeros(len(x), int), np.zeros(len(x))
        bad = np.flatnonzero((x < ax[0] - TOL) | (x > ax[-1] + TOL))
        if len(bad):
            raise DriverError(f"{self.name} covers {what} {ax[0]:g} to {ax[-1]:g}; the database asks for {what} "
                              f"{x[bad[0]]:g} ({conds(bad[0])})")
        j = np.clip(np.searchsorted(ax, x - TOL) - 1, 0, len(ax) - 2)  # the first interval holding x
        t = np.clip((x - ax[j]) / (ax[j + 1] - ax[j]), 0.0, 1.0)
        near = np.abs(ax[j + 1] - x) <= TOL
        t = np.where(np.abs(ax[j] - x) <= TOL, 0.0, np.where(near, 1.0, t))
        return j, t

    def at(self, m, a, b):
        """Values (k, n) at conditions (arrays): the grid's own where it has them, else interpolated between the grid
        points around them."""
        x = [np.atleast_1d(np.asarray(v, float)) for v in (m, a, b)]
        conds = lambda q: f"Mach {x[0][q]:g}, alpha {x[1][q]:g}, beta {x[2][q]:g}"  # noqa: E731
        br = [self._bracket(i, x[i], w, conds) for i, w in enumerate(("Mach", "alpha", "beta"))]
        out = np.zeros((len(x[0]), self.values.shape[-1]))
        for corner in itertools.product((0, 1), repeat=3):
            w = np.ones(len(x[0]))
            idx = []
            for (j, t), c, ax in zip(br, corner, self.axes):
                w = w * (t if c else 1.0 - t)
                idx.append(np.minimum(j + c, len(ax) - 1))
            vals = self.values[tuple(idx)]
            missing = np.flatnonzero((w > 0.0) & np.isnan(vals).any(axis=1))
            if len(missing):
                q = missing[0]
                mm, aa, bb = (ax[i[q]] for ax, i in zip(self.axes, idx))
                raise DriverError(f"{self.name} has no values at {conds(q)} and cannot interpolate there: it lacks "
                                  f"Mach {mm:g}, alpha {aa:g}, beta {bb:g}. Interpolation needs every "
                                  "combination of the neighbouring Mach numbers and angles; or compute it at "
                                  "the database's conditions")
            out += np.where(w[:, None] > 0.0, w[:, None] * vals, 0.0)
        return out


def interp_mach(name, points, m):
    """Values at Mach numbers ``m`` (array) of (Mach, value) ``points``, linear in Mach."""
    x, y = np.array(sorted(points), float).reshape(-1, 2).T
    m = np.asarray(m, float)
    if not len(x) or (m < x[0] - TOL).any() or (m > x[-1] + TOL).any():
        bad = m[(m < x[0] - TOL) | (m > x[-1] + TOL)][0] if len(x) else m[0]
        raise DriverError(f"{name} was run from Mach {x[0]:g} to {x[-1]:g} but applies at Mach {bad:g}: run it "
                          "over the Mach numbers where it applies, or narrow its Mach range")
    return np.interp(m, x, y)


# --- contributions

def frame(path, allow_empty=False):
    """A results CSV as a DataFrame (numeric columns as floats)."""
    if not os.path.isfile(path):
        raise DriverError(f"{path} not found; run the analysis first and connect its output")
    try:
        t = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        t = pd.DataFrame()
    if t.empty and not allow_empty:
        raise DriverError(f"{path} has no results")
    return t.apply(lambda c: c.astype(float) if pd.api.types.is_numeric_dtype(c) else c)


def read_table(path, allow_empty=False):
    """A results CSV as a list of dicts."""
    return frame(path, allow_empty).to_dict("records")


ALT_TOL = 0.5  # metres: flight points at the same altitude


class Contribution:
    """One source of forces and moments."""

    def __init__(self, c, log):
        self.kind = c.get("kind", "")
        self.name = c.get("name", "") or self.kind
        self.mach_min = float(c.get("mach_min", 0.0))
        self.mach_max = float(c.get("mach_max", 1e9))
        self.scale = float(c.get("scale", 1.0))
        self.use = c.get("use", "all")
        self.point = None
        if self.kind == "vspaero":
            self._vspaero(c, log)
        elif self.kind in ("wave", "parasite"):
            self._drag(c, log)
        elif self.kind == "coefficients":
            self._coefficients(c, log)
        else:
            raise DriverError(f"unknown contribution kind '{self.kind}'")

    def _vspaero(self, c, log):
        base = c["results"]
        flight = Flight(Settings(base + ".ntvsp.settings.txt").text("flight"))
        self.sref, self.bref, self.cref, self.point = flight.ref
        rows = frame(base + ".ntvsp.polar.csv")
        bad = int((rows["Converged"] == 0).sum()) if "Converged" in rows else 0
        if bad:
            log(f"warning: {self.name}: {bad} cases did not pass VSPAERO's convergence check")
        tot = c.get("terms", "inviscid") == "total"
        f = ["CFxtot", "CFytot", "CFztot", "CMxtot", "CMytot", "CMztot"] if tot else \
            ["CFix", "CFiy", "CFiz", "CMix", "CMiy", "CMiz"]
        # One grid per Reynolds number.
        self.grids = {re_ * 1e6: Grid(self.name, sub[["Mach", "AoA", "Beta"]].to_numpy(), sub[f].to_numpy())
                      for re_, sub in rows.groupby("Re_1e6")}
        log(f"{self.name}: VSPAERO {'total' if tot else 'inviscid'} coefficients, {len(rows)} cases "
            f"({len(self.grids)} Reynolds numbers) from {base}")

    def _drag(self, c, log):
        base = c["results"]
        flight = Flight(Settings(base + ".ntvsp.settings.txt").text("flight"))
        self.sref, self.bref, self.cref = flight.ref[0], 1.0, 1.0
        self.point = None  # no moment information
        if self.kind == "wave":
            rows = frame(base + ".ntvsp.wave.csv", allow_empty=True)
            self.mach_points = {None: list(zip(rows["Mach"], rows["CD_wave"])) if len(rows) else []}
        else:
            rows = frame(base + ".ntvsp.parasite.csv")
            self.mach_points = {h: list(zip(g["Mach"], g["Total_CD"]))
                                for h, g in rows.groupby("Altitude_m", sort=False)}
        ms = [m for v in self.mach_points.values() for m, _ in v]
        log(f"{self.name}: {'Wave' if self.kind == 'wave' else 'Parasite'} Drag at "
            + (f"Mach {min(ms):g} to {max(ms):g}" if ms else "no Mach number") + f" from {base}")

    def _coefficients(self, c, log):
        base = c["results"]
        rows = frame(base + ".ntvsp.coefficients.csv", allow_empty=True)
        self.by_altitude = "Altitude" in rows
        cols = ["Sref", "Bref", "Cref", "Xref", "Yref", "Zref"]
        refs = rows[cols].round(9).drop_duplicates().to_numpy() if len(rows) else np.zeros((0, 6))
        if len(refs) > 1:
            raise DriverError(f"{self.name}: its rows have different reference values or moment points")
        if len(refs):
            self.sref, self.bref, self.cref, *p = refs[0]
            self.point = tuple(p)
        if "CD" in rows:  # CD, CY, CL, Cl, Cm, Cn (body-axis signs) -> x aft, y right, z up
            force = wind_to_body(rows["CD"], rows["CY"], rows["CL"], rows["AoA"], rows["Beta"])
            c6 = np.column_stack([force, -rows["Cl"], rows["Cm"], -rows["Cn"]])
        else:
            c6 = rows[["CA", "CY", "CN", "Cl", "Cm", "Cn"]].to_numpy(float).reshape(-1, 6)
        keys = rows[["Mach", "AoA", "Beta"]].to_numpy(float).reshape(-1, 3)
        if self.by_altitude:
            h = rows["Altitude"].to_numpy(float)
            self.grids = {a: Grid(self.name, keys[h == a], c6[h == a]) for a in pd.unique(h)}
        else:
            self.grids = {None: Grid(self.name, keys, c6)} if len(rows) else {}
        log(f"{self.name}: {len(rows)} coefficient rows"
            + (f", Mach {rows['Mach'].min():g} to {rows['Mach'].max():g}" if len(rows) else "")
            + (" by altitude" if self.by_altitude else "") + f", from {base}")

    def applies(self, m):
        return (self.mach_min - TOL <= m) & (m < self.mach_max - TOL)

    def _by_altitude(self, table, h):
        """[(key, rows at it)] of a table by altitude (key None: every row); rows at no key are left out."""
        left = np.ones(len(h), bool)
        out = []
        for key in table:
            at = left.copy() if key is None else left & (np.abs(key - h) <= ALT_TOL)
            left &= ~at
            if at.any():
                out.append((key, np.flatnonzero(at)))
        return out, np.flatnonzero(left)

    def body(self, conds):
        """(body-axis force and moment coefficients (k, 6), where it applies (k,)) at conditions (DataFrame)."""
        m, h, a, b = (conds[k].to_numpy(float) for k in ("Mach", "Altitude", "AoA", "Beta"))
        v, ok = np.zeros((len(m), 6)), np.zeros(len(m), bool)
        if self.kind == "vspaero":
            res = np.array(list(self.grids))
            pick = np.abs(np.log(np.maximum(res, 1.0))[None, :] -
                          np.log(np.maximum(conds["Re_cref"].to_numpy(float), 1.0))[:, None]).argmin(axis=1)
            for i, grid in enumerate(self.grids.values()):
                at = np.flatnonzero((pick == i) & (grid.axes[0][0] - TOL <= m) & (m <= grid.axes[0][-1] + TOL))
                v[at], ok[at] = grid.at(m[at], a[at], b[at]), True  # outside its Mach numbers: not applied
        elif self.kind == "coefficients":
            for key, at in self._by_altitude(self.grids, h)[0]:
                grid = self.grids[key]
                at = at[(grid.axes[0][0] - TOL <= m[at]) & (m[at] <= grid.axes[0][-1] + TOL)]
                v[at], ok[at] = grid.at(m[at], a[at], b[at]), True  # only over its own Mach range and altitudes
        else:
            groups, lost = self._by_altitude(self.mach_points, h)
            if len(lost):
                raise DriverError(f"{self.name} has no flight point at altitude {h[lost[0]]:g} m: run it on the "
                                  "database's flight condition")
            for key, at in groups:
                pts = self.mach_points[key]
                if not pts:
                    continue  # wave drag: subsonic only
                lo, hi = min(x for x, _ in pts), max(x for x, _ in pts)
                at = at[(lo - TOL <= m[at]) & (m[at] <= hi + TOL)]
                cd = interp_mach(self.name, pts, m[at])
                v[at, :3], ok[at] = wind_to_body(cd, 0.0, 0.0, a[at], b[at]), True
        vel = _wind(a, b)[0].T
        if self.use == "drag":
            v[:, :3] = (v[:, :3] * vel).sum(1)[:, None] * vel
            v[:, 3:] = 0.0
        elif self.use == "nodrag":
            v[:, :3] -= (v[:, :3] * vel).sum(1)[:, None] * vel
        return v, ok

    def on(self, ref, conds):
        """(force (k, 3), moment (k, 3) coefficients over the database reference ``ref`` = (S, b, c, point), about
        its point; zero where it does not apply, applies (k,))."""
        sel = np.flatnonzero(self.applies(conds["Mach"].to_numpy(float)))
        v, ok = np.zeros((len(conds), 6)), np.zeros(len(conds), bool)
        if len(sel):
            v[sel], ok[sel] = self.body(conds.iloc[sel])
        k, lengths = self.scale * self.sref, np.array([self.bref, self.cref, self.bref])
        f = k * v[:, :3] * ok[:, None]  # per dynamic pressure
        arm = np.subtract(self.point or ref[3], ref[3])
        mom = (k * v[:, 3:] * lengths + np.cross(arm, f)) * ok[:, None]
        S, B, C = ref[0], ref[1], ref[2]
        return f / S, mom / (S * np.array([B, C, B])), ok


def parse_contributions(path):
    """``contribution.<key> = <value>`` lines, as Aero Contribution (VSP) writes them: each ``contribution.kind``
    starts a contribution, and the following ``contribution.*`` lines are its settings."""
    out = []
    for line in open(path, encoding="utf-8"):
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key.startswith("contribution."):
            continue
        field = key[len("contribution."):]
        if field == "kind":
            out.append({"kind": value.strip()})
        elif not out:
            raise DriverError(f"'{line.strip()}' comes before any contribution.kind line")
        else:
            out[-1][field] = value.strip()
    return out


def coefficients(force, moment, a, b):
    """CL, CD, CY, Cl, Cm, Cn (k, 6) of body-axis force and moment coefficients (k, 3)."""
    cl, cd, cy = body_to_wind(force, a, b)
    return np.column_stack([cl, cd, cy, -moment[..., 0], moment[..., 1], -moment[..., 2]])


def column_name(name):
    return re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_") or "part"


def centers(work, case, rows, ref, log):
    """Centre of pressure per row and aerodynamic centre per (Mach, altitude, beta) alpha sweep, from the totals
    (x_cp = x_ref - Cm cref / CN; x_ac = x_ref - dCm/dCN cref), in metres."""
    xr, yr, zr = ref[3]
    cref = ref[2]
    ok = np.abs(rows["CN"].to_numpy()) >= 1e-6
    cp = pd.DataFrame({"Case": np.arange(1, len(rows) + 1), "Mach": rows["Mach"], "Altitude": rows["Altitude"],
                       "AoA": rows["AoA"], "Beta": rows["Beta"],
                       "X": np.where(ok, xr - rows["Cm"] * cref / np.where(ok, rows["CN"], 1.0), xr), "Y": yr, "Z": zr,
                       "Defined": ok.astype(int), "CN": rows["CN"], "Cm": rows["Cm"]})
    write_table(os.path.join(work, case + ".ntvsp.center_of_pressure.csv"), cp)
    # least-squares dCm/dCN per sweep (left out with fewer than two distinct CN)
    keys = ["Mach", "Altitude", "Beta"]
    by = rows.groupby(keys, sort=False)
    dn, dm = rows["CN"] - by["CN"].transform("mean"), rows["Cm"] - by["Cm"].transform("mean")
    sums = pd.DataFrame({"sxx": dn * dn, "sxy": dn * dm, "n": 1, **{k: rows[k] for k in keys}})
    sums = sums.groupby(keys, sort=False).sum()
    sums = sums[(sums["n"] >= 2) & (sums["sxx"] >= 1e-12)].reset_index()
    slope = sums["sxy"] / sums["sxx"]
    ac = pd.DataFrame({"Mach": sums["Mach"], "Altitude": sums["Altitude"], "Beta": sums["Beta"], "X": xr - slope * cref,
                       "Y": yr, "Z": zr, "dCm_dCN": slope})
    write_table(os.path.join(work, case + ".ntvsp.aerodynamic_center.csv"), ac)
    if len(ac):
        log("aerodynamic centre x: " + ", ".join(f"Mach {r.Mach:g} ({r.Altitude:g} m) beta {r.Beta:g}: {r.X:.3f} m"
                                                 for r in ac.itertuples()))


def contributions(found, log):
    """(parts, column names) of parsed contribution dicts."""
    parts = [Contribution(c, log) for c in found]
    if not parts:
        raise DriverError("no contributions connected")
    names, seen = [], {}
    for p in parts:
        n = column_name(p.name)
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    return parts, names


def evaluate(flight, parts, names, log):
    """(totals, parts): totals a DataFrame per flight condition of Mach, Altitude, AoA, Beta, the six totals, CA, CN;
    parts name -> its six coefficients (k, 6), zero where it does not apply."""
    conds = flight.table
    a, b = conds["AoA"].to_numpy(float), conds["Beta"].to_numpy(float)
    tf, tm, own, used = np.zeros((len(conds), 3)), np.zeros((len(conds), 3)), {}, []
    for p, n in zip(parts, names):
        f, mo, ok = p.on(flight.ref, conds)
        tf, tm = tf + f, tm + mo
        own[n] = coefficients(f, mo, a, b)
        used.append(ok)
    out = conds[["Mach", "Altitude", "AoA", "Beta"]].copy()
    for k, v in zip(COEFFICIENTS, coefficients(tf, tm, a, b).T):
        out[k] = v
    out["CA"], out["CN"] = tf[:, 0], tf[:, 2]
    for pt in flight.points:
        at = (np.abs(conds["Mach"].to_numpy() - pt["Mach"]) <= TOL * max(1.0, abs(pt["Mach"]))) & \
            (np.abs(conds["Altitude"].to_numpy() - pt["Altitude"]) <= ALT_TOL)
        which = [n for n, ok in zip(names, used) if (ok & at).any()]
        log(f"Mach {pt['Mach']:g} at {pt['Altitude']:g} m: " + (", ".join(which) or "no contribution applies"))
    return out.reset_index(drop=True), own


def main(settings_path):
    s = Settings(settings_path)
    work, case = os.path.abspath(s.text("work_dir")), s.text("case")
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    flight = Flight(s.text("flight"))
    found = parse_contributions(settings_path)
    expected = s.integer("contribution_count", len(found))
    if len(found) != expected:
        raise DriverError(f"Contributions has {expected} items but {len(found)} are contributions: connect outputs of "
                          "Aero Contribution (VSP) or the per-source contribution blocks, not the analyses themselves")
    parts, names = contributions(found, log)
    ref = flight.ref
    log(f"database: {flight.describe()}; Sref {ref[0]:g} m^2, bref {ref[1]:g} m, cref {ref[2]:g} m, moments about "
        f"({ref[3][0]:g}, {ref[3][1]:g}, {ref[3][2]:g}) m")

    variables = [x.strip() for x in s.text("variables", "").split(";") if x.strip()]
    values = s.reals("values") if variables else []
    if len(variables) != len(values):
        raise DriverError(f"{len(variables)} variable names but {len(values)} values")
    header = variables + ["Mach", "Altitude", "AoA", "Beta"] + list(COEFFICIENTS) + ["L_over_D", "CA", "CN"] + \
        [f"{c}_{n}" for n in names for c in COEFFICIENTS]
    rows, own = evaluate(flight, parts, names, log)
    table = pd.DataFrame({v: np.full(len(rows), x) for v, x in zip(variables, values)})
    table = pd.concat([table, rows[["Mach", "Altitude", "AoA", "Beta", *COEFFICIENTS]]], axis=1)
    table["L_over_D"] = np.where(rows["CD"] != 0.0, rows["CL"] / rows["CD"].where(rows["CD"] != 0.0, 1.0), 0.0)
    table["CA"], table["CN"] = rows["CA"], rows["CN"]
    table = pd.concat([table, pd.DataFrame(np.hstack([own[n] for n in names]))], axis=1)
    table.columns = header
    write_table(os.path.join(work, case + ".ntvsp.database.csv"), table)
    log(f"database: {len(table)} rows, columns {', '.join(header)}")
    centers(work, case, rows, ref, log)

    target = s.text("append_to", "").strip()
    if target:
        new = not os.path.isfile(target) or os.path.getsize(target) == 0
        if not new:
            with open(target, newline="", encoding="utf-8") as f:
                old = next(csv.reader(f), [])
            if old != header:
                raise DriverError(f"{target} has other columns ({', '.join(old)}); append to a new file")
        write_table(target, table, append=not new)
        log(f"appended {len(table)} rows to {target}")
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
