"""Apply an Aero Fit recipe to the methods of one configuration: a coefficient table for Coefficients Contribution.

    python -m vsp_ntop.run_apply_fit SETTINGS_FILE
"""
from __future__ import annotations

import os

import numpy as np

from . import aerofit as af
from .common import DriverError, Log, Settings, main_wrapper, write_csv
from .run_database import COEFFICIENTS
from .run_fit import method_values, parse_cases

HEADER = ("Mach", "Altitude", "AoA", "Beta", "CD", "CY", "CL", "Cl", "Cm", "Cn", "Sref", "Bref", "Cref", "Xref", "Yref",
          "Zref")


def main(settings_path):
    s = Settings(settings_path)
    work, case = os.path.abspath(s.text("work_dir")), s.text("case")
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    path = s.text("recipe").strip().strip('"')
    recipe = af.load_recipe(path)
    found = parse_cases(settings_path)
    if len(found) != 1:
        raise DriverError("expected one set of methods")
    flight, conds, values = method_values(found[0], log)
    needed = af.needed_methods(recipe)
    missing = [m for m in needed if m not in values]
    if missing:
        raise DriverError(f"the recipe needs methods {', '.join(missing)}, which are not among the contributions "
                          f"({', '.join(values) or 'none'}): give contributions the same Names as in training")
    extra = [m for m in values if m not in recipe["methods"]]
    if extra:
        log(f"note: {', '.join(extra)} are not in the recipe; they enter only the coefficients it does not fit")
    mach = np.array([c["Mach"] for c in conds])
    alpha = np.array([c["AoA"] for c in conds])
    beta = np.array([c["Beta"] for c in conds])
    span = recipe["training"]["range"]
    outside = (mach < span["Mach"][0] - 1e-6) | (mach > span["Mach"][1] + 1e-6) | \
        (alpha < span["AoA"][0] - 1e-6) | (alpha > span["AoA"][1] + 1e-6) | \
        (beta < span["Beta"][0] - 1e-6) | (beta > span["Beta"][1] + 1e-6)
    if outside.any():
        log(f"warning: {int(outside.sum())} of {len(conds)} conditions are outside the training range (Mach "
            f"{span['Mach'][0]:g} to {span['Mach'][1]:g}, alpha {span['AoA'][0]:g} to {span['AoA'][1]:g}, beta "
            f"{span['Beta'][0]:g} to {span['Beta'][1]:g}): extrapolated")
    out = af.apply(recipe, values, mach, alpha, beta)
    if not np.isfinite(out).all():
        log(f"warning: {int((~np.isfinite(out)).any(axis=1).sum())} conditions give non-finite coefficients (a PySR "
            "equation dividing by zero?)")
    fitted = [c for c in COEFFICIENTS if c in recipe["models"]]
    log(f"recipe {path}: fits {', '.join(fitted)}; " + (f"{', '.join(c for c in COEFFICIENTS if c not in fitted)} are "
                                                       "the sum of the methods" if len(fitted) < 6 else "all six"))
    ref = [flight.ref[0], flight.ref[1], flight.ref[2], *flight.ref[3]]
    rows = []
    for c, v in zip(conds, out):
        cl, cd, cy, rl, rm, rn = v
        rows.append([c["Mach"], c["Altitude"], c["AoA"], c["Beta"], cd, cy, cl, rl, rm, rn] + ref)
    base = os.path.join(work, case)
    write_csv(base + ".ntvsp.coefficients.csv", HEADER, rows)
    log(f"{len(rows)} conditions: {base}.ntvsp.coefficients.csv")
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
