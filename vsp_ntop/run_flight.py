"""Flight conditions on the grid of Mach numbers and altitudes, driven from nTop.

    python -m vsp_ntop.run_flight SETTINGS_FILE
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .common import DriverError, Log, Settings, main_wrapper, write_csv, write_table
from .flight import CONDITION_COLUMNS, FEET, INVISCID_COLUMNS, POINT_COLUMNS, REFERENCE_COLUMNS, distinct

ALTITUDE_RANGE = (-5004.0, 81020.0)  # ambiance's range, metres


def atmosphere(altitudes):
    try:
        from ambiance import Atmosphere
    except ImportError:
        raise DriverError("the ambiance package is missing from the Python of NTOP_PYTHON_PATH: pip install -e . in the "
                          "nTop_vsp folder (or pip install ambiance)")
    a = Atmosphere(list(altitudes))
    return [dict(Temperature=float(a.temperature[i]), Pressure=float(a.pressure[i]), Density=float(a.density[i]),
                 Speed_of_Sound=float(a.speed_of_sound[i]), Dynamic_Viscosity=float(a.dynamic_viscosity[i]))
            for i in range(len(altitudes))]


def main(settings_path):
    s = Settings(settings_path)
    work, case = os.path.abspath(s.text("work_dir")), s.text("case")
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    machs, alts = s.reals("mach"), s.reals("altitude")
    alphas, betas = s.reals("alpha"), s.reals("beta")
    if not machs or not alts:
        raise DriverError("give at least one Mach number and one altitude")
    for name, values in (("Mach number", machs), ("altitude", alts)):
        if len(distinct(values)) < len(values):
            raise DriverError(f"an {name} is given twice: every Mach number is flown at every altitude")
    if any(m <= 0.0 for m in machs):
        raise DriverError("Mach numbers must be above 0 (the speed and Reynolds number come from them)")
    lo, hi = ALTITUDE_RANGE
    bad = [h for h in alts if not lo <= h <= hi]
    if bad:
        raise DriverError(f"altitude {bad[0]:g} m is outside the standard atmosphere ({lo:g} to {hi:g} m)")
    if not alphas or not betas:
        raise DriverError("give at least one angle of attack and one sideslip")
    sref, bref, cref = s.real("sref"), s.real("bref"), s.real("cref")
    point_ref = (s.real("xref"), s.real("yref"), s.real("zref"))
    ref = [sref, bref, cref, *point_ref]

    points, atms = [], atmosphere(alts)  # Mach x altitude, altitude fastest
    for k, (m, (h, atm)) in enumerate(((m, ha) for m in machs for ha in zip(alts, atms)), start=1):
        v = m * atm["Speed_of_Sound"]
        rpm = atm["Density"] * v / atm["Dynamic_Viscosity"]
        points.append(dict(Point=k, Mach=m, Altitude=h, Altitude_ft=h / FEET, Velocity=v,
                           Dynamic_Pressure=0.5 * atm["Density"] * v * v, Re_per_m=rpm, Re_cref=rpm * cref, **atm))
    write_csv(os.path.join(work, case + ".ntvsp.points.csv"), POINT_COLUMNS,
              [[p[c] for c in POINT_COLUMNS] for p in points])

    # point x sideslip x angle of attack, angle of attack fastest
    pt = pd.DataFrame(points).loc[np.repeat(np.arange(len(points)), len(betas) * len(alphas))].reset_index(drop=True)
    pt["AoA"] = np.tile(alphas, len(points) * len(betas))
    pt["Beta"] = np.tile(np.repeat(betas, len(alphas)), len(points))
    pt["Case"] = np.arange(1, len(pt) + 1)
    for c, v in zip(REFERENCE_COLUMNS, ref):
        pt[c] = v
    write_table(os.path.join(work, case + ".ntvsp.flight.csv"), pt[list(CONDITION_COLUMNS)])
    # distinct (Mach, AoA, Beta): the first altitude's conditions
    inviscid = pt[(pt["Point"] - 1) % len(alts) == 0].drop_duplicates(["Mach", "AoA", "Beta"])
    write_table(os.path.join(work, case + ".ntvsp.inviscid.csv"), inviscid[list(INVISCID_COLUMNS)])
    for p in points:
        log(f"point {p['Point']}: Mach {p['Mach']:g} at {p['Altitude']:g} m ({p['Altitude_ft']:.0f} ft): "
            f"T {p['Temperature']:.2f} K, p {p['Pressure']:.1f} Pa, rho {p['Density']:.5g} kg/m^3, "
            f"V {p['Velocity']:.2f} m/s, q {p['Dynamic_Pressure']:.1f} Pa, Re/m {p['Re_per_m']:.4g}")
    log(f"{len(pt)} conditions ({len(machs)} Mach x {len(alts)} altitudes x {len(betas)} sideslips x {len(alphas)} "
        f"angles of attack); "
        f"Sref {sref:g} m^2, bref {bref:g} m, cref {cref:g} m, moments about ({point_ref[0]:g}, {point_ref[1]:g}, "
        f"{point_ref[2]:g}) m")
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
