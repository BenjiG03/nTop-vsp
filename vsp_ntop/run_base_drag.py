"""Base drag: base pressure times a given base area, as a body-axis coefficient table.

    python -m vsp_ntop.run_base_drag SETTINGS_FILE
"""
from __future__ import annotations

import os

import numpy as np

from .common import DriverError, Log, Settings, main_wrapper, write_csv
from .flight import Flight, _rows

GAMMA = 1.4
METHODS = ("fleeman", "gabeaud", "vacuum", "table")
HEADER = ("Mach", "AoA", "Beta", "CA", "CY", "CN", "Cl", "Cm", "Cn", "Sref", "Bref", "Cref", "Xref", "Yref", "Zref")


def base_cp(mach, method, table=None):
    """Base pressure coefficient (array). Fleeman (Tactical Missile Design, power off): -Cp = 0.12 + 0.13 M^2 below
    Mach 1, 0.25/M above; Gabeaud -1/M^2 and vacuum -2/(gamma M^2) supersonic; table: linear in Mach, clamped."""
    m = np.asarray(mach, float)
    if method == "fleeman":
        return -np.where(m < 1.0, 0.12 + 0.13 * m * m, 0.25 / np.maximum(m, 1e-9))
    if method in ("gabeaud", "vacuum"):
        if np.any(m < 1.0):
            raise DriverError(f"{method} base pressure is supersonic only: the conditions include Mach "
                              f"{m[m < 1.0].min():g}; set Mach Min to 1")
        return -1.0 / m**2 if method == "gabeaud" else -2.0 / (GAMMA * m**2)
    if method == "table":
        tm, tc = table
        if len(tm) == 0 or len(tm) != len(tc):
            raise DriverError(f"base pressure table: {len(tm)} Mach numbers and {len(tc)} Cp values")
        o = np.argsort(tm)
        return np.interp(m, np.asarray(tm)[o], np.asarray(tc)[o])
    raise DriverError(f"method = {method}: expected one of {', '.join(METHODS)}")


def main(settings_path):
    s = Settings(settings_path)
    work, case = os.path.abspath(s.text("work_dir")), s.text("case")
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    flight = Flight(s.text("flight"))
    lo, hi = s.real("mach_min", 0.0), s.real("mach_max", 1e9)
    conds = [r for r in _rows(flight.base + ".ntvsp.inviscid.csv") if lo <= r["Mach"] < hi]
    area = s.real("base_area")
    if area < 0:
        raise DriverError("Base Area is negative")
    method = s.text("method", "fleeman").strip().lower()
    centre = [s.real(f"base_{c}", 0.0) for c in "xyz"]
    cp = base_cp([c["Mach"] for c in conds], method, (s.reals("table_mach"), s.reals("table_cp")))
    sref, bref, cref, _ = flight.ref
    ca = -cp * area / sref
    rows = [[c["Mach"], c["AoA"], c["Beta"], a, 0.0, 0.0, 0.0, 0.0, 0.0, sref, bref, cref, *centre]
            for c, a in zip(conds, ca)]
    write_csv(os.path.join(work, case + ".ntvsp.coefficients.csv"), HEADER, rows)
    machs = sorted({c["Mach"] for c in conds})
    log(f"base drag ({method}): base area {area:g} m^2 at ({centre[0]:g}, {centre[1]:g}, {centre[2]:g}) m, Sref "
        f"{sref:g} m^2; " + ", ".join(f"Mach {m:g}: Cp_base {float(base_cp([m], method, (s.reals('table_mach'), s.reals('table_cp')))[0]):.4g}"
                                      for m in machs))
    log(f"{len(rows)} conditions in Mach [{lo:g}, {hi:g})")
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
