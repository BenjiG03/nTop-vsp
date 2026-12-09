"""Apply an Aero Fit recipe to the methods of one configuration: a coefficient table for Coefficients Contribution.

    python -m vsp_ntop.run_apply_fit SETTINGS_FILE
"""
from __future__ import annotations

import os

import numpy as np

from . import aerofit as af
from . import geometry_params as GP
from .common import DriverError, Log, Settings, main_wrapper, write_csv
from .run_database import COEFFICIENTS
from .reference import Reference
from .run_fit import case_parameters, method_values, parse_cases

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
    scale = recipe.get("parameters", {})
    params = {}
    if scale:
        cfg = case_parameters(found[0])
        params = {n: np.full(len(conds), v) for n, v in GP.scaled(cfg, scale, "Apply Aero Fit").items()}
        far = GP.outside(cfg, scale)
        if far:
            log(f"warning: geometry parameters outside the training configurations: {'; '.join(far)}: extrapolated")
    known = None
    bayes = [c for c, (kind, _) in recipe["models"].items() if kind == "bayes"]
    if found[0].get("known", "").strip():
        if not bayes:
            log("note: Known Points update Hierarchical Bayes models only; this recipe has none")
        else:
            ref = Reference(found[0]["known"])
            known = ref.at(conds, flight.ref)
            log(f"known points: {ref.describe()}; update {', '.join(bayes)} with "
                + ", ".join(f"{int(np.isfinite(known[:, COEFFICIENTS.index(c)]).sum())} {c}" for c in bayes))
    out, sd = af.apply(recipe, values, mach, alpha, beta, params, known)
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
    if bayes:
        write_csv(base + ".ntvsp.fit_sd.csv", ["Mach", "Altitude", "AoA", "Beta"] + list(COEFFICIENTS),
                  [[c["Mach"], c["Altitude"], c["AoA"], c["Beta"], *v] for c, v in zip(conds, sd)])
        log(f"standard deviations of {', '.join(bayes)} (Hierarchical Bayes; NaN: other models): "
            f"{base}.ntvsp.fit_sd.csv; median " + ", ".join(f"{c} {np.median(sd[:, COEFFICIENTS.index(c)]):.3g}"
                                                             for c in bayes))
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
