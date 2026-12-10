"""Apply a Cp Fit recipe to one configuration's methods: corrected Cp on the first method's faces, integrated to a
coefficient table for Coefficients Contribution, and optionally exported as surface pressures.

    python -m vsp_ntop.run_apply_cp_fit SETTINGS_FILE
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import cpfit as cf
from . import geometry_params as GP
from . import pressure
from .common import DriverError, Log, Settings, main_wrapper, write_table
from .run_fit import case_parameters, parse_cases
from .run_local_inclination import HEADER


def main(settings_path):
    s = Settings(settings_path)
    work, case = os.path.abspath(s.text("work_dir")), s.text("case")
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    base = os.path.join(work, case)
    path = s.text("recipe").strip().strip('"')
    recipe = cf.load_recipe(path)
    found = parse_cases(settings_path)
    if len(found) != 1:
        raise DriverError("expected one set of methods")
    methods = [cf.Method(c) for c in found[0]["contributions"]]
    names = [m.name for m in methods]
    missing = [m for m in recipe["needs"] if m not in names]
    if missing:
        raise DriverError(f"the recipe needs methods {', '.join(missing)}, which are not among the contributions "
                          f"({', '.join(names) or 'none'}): give contributions the same Names as in training")
    surf = cf.Surface(methods, log, "applied")
    kind, model = recipe["fitted"]
    scale = recipe.get("parameters", {})
    cfg = case_parameters(found[0]) if scale else {}
    scaled = GP.scaled(cfg, scale, "Apply Cp Fit")
    far = GP.outside(cfg, scale)
    if far:
        log(f"warning: geometry parameters outside the training configurations: {'; '.join(far)}: extrapolated")
    if kind == "bayes":
        log("Hierarchical Bayes: the family's mean Cp (no known points of this configuration)")
    flight = methods[0].flight
    export = s.flag("export_pressure", 0)
    removed = pressure.clear(base)
    span = recipe["training"]["range"]
    rows, skipped, outside, written = [], 0, 0, []
    for cond in flight.table[["Mach", "AoA", "Beta"]].drop_duplicates().to_dict("records"):
        values = surf.values(cond)
        if values is None:
            skipped += 1
            continue
        n = len(surf.area)
        values.update({m: np.zeros(n) for m in recipe["methods"] if m not in values})
        cp = cf.evaluate(kind, model, values, surf.local(cond), {p: np.full(n, v) for p, v in scaled.items()})
        if not np.isfinite(cp).all():
            log(f"warning: {_cond(cond)}: {int((~np.isfinite(cp)).sum())} faces have non-finite Cp (a PySR equation "
                "dividing by zero?); they are left out of the loads")
            cp = np.where(np.isfinite(cp), cp, 0.0)
        outside += any(not span[k][0] - 1e-6 <= cond[k] <= span[k][1] + 1e-6 for k in span)
        ref = surf.ref
        rows.append([cond["Mach"], cond["AoA"], cond["Beta"], *surf.loads(cp), ref[0], ref[1], ref[2], *ref[3]])
        if export:
            for row in pressure.cases_at(flight, pd.DataFrame([cond])).itertuples():
                pressure.write(base, row.Case, surf.centroids, row.Pressure + row.Dynamic_Pressure * cp)
                written.append(int(row.Case))
    if not rows:
        raise DriverError("the methods have no exported pressures at any condition of their flight condition: switch "
                          "on Export Pressures and run them again")
    log(f"recipe {path} ({kind}) on {names[0]}'s {len(surf.area)} faces: {len(rows)} conditions"
        + (f"; {skipped} without exported pressures skipped" if skipped else ""))
    if outside:
        log(f"warning: {outside} conditions are outside the training range (Mach {span['Mach'][0]:g} to "
            f"{span['Mach'][1]:g}, AoA {span['AoA'][0]:g} to {span['AoA'][1]:g}, Beta {span['Beta'][0]:g} to "
            f"{span['Beta'][1]:g}): extrapolated")
    if export:
        pressure.write_faces(base, surf.centroids, surf.S, surf.components)
        log(f"corrected pressures (Pa) at the face centroids of flight condition cases "
            f"{', '.join(map(str, sorted(written)))}: {case}.ntvsp.pressure.<Case>.csv")
    elif removed:
        log(f"removed {removed} pressure files of an earlier run (Export Pressures is off)")
    write_table(base + ".ntvsp.coefficients.csv", pd.DataFrame(rows, columns=HEADER))  # moments over Sref cref
    log("done")
    log.close()


def _cond(c):
    return f"Mach {c['Mach']:g} AoA {c['AoA']:g} Beta {c['Beta']:g}"


if __name__ == "__main__":
    main_wrapper(main)
