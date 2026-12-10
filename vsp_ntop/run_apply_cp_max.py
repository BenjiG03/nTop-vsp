"""Apply a Cp Max Calibration recipe to one configuration: factor = C0 + C1 u + C2 u^2, u = (x - X_Min) / Length,
written as ``<Case Name>.ntvsp.cp_max_factor.csv`` for the block to build the Cp Max Factor field.

    python -m vsp_ntop.run_apply_cp_max SETTINGS_FILE
"""
from __future__ import annotations

import os

import numpy as np

from . import geometry_params as GP
from .common import DriverError, Log, Settings, main_wrapper, write_csv
from .run_cp_max_fit import extent, field_coefficients, load_recipe
from .run_fit import case_parameters, parse_cases


def main(settings_path):
    s = Settings(settings_path)
    work, case = os.path.abspath(s.text("work_dir")), s.text("case")
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    path = s.text("recipe").strip().strip('"')
    r = load_recipe(path)
    found = parse_cases(settings_path)
    if len(found) != 1:
        raise DriverError("expected one configuration")
    cfg = case_parameters(found[0])
    x0, length = extent(cfg, "Apply Cp Max Calibration")
    scale = r["parameters"]
    params = GP.scaled(cfg, scale, "Apply Cp Max Calibration")
    far = GP.outside(cfg, scale)
    if far:
        log(f"warning: geometry parameters outside the training configurations: {'; '.join(far)}: extrapolated")
    c = field_coefficients(*r["fitted"], params)
    u = np.linspace(0.0, 1.0, 101)
    cpm = c[0] + c[1] * u + c[2] * u * u
    log(f"recipe {path} ({r['model']}): Cp Max Factor = {c[0]:.4g} + {c[1]:.4g} u + {c[2]:.4g} u^2, u = (x - "
        f"{x0 * 1000:.2f} mm) / {length * 1000:.2f} mm; from {cpm.min():.4g} to {cpm.max():.4g} along the body; set "
        f"Stagnation Pressure to {r['stagnation']}, as fitted")
    if cpm.min() <= 0.0:
        log("warning: the factor is not positive everywhere along the body")
    write_csv(os.path.join(work, case + ".ntvsp.cp_max_factor.csv"), ["X_Min", "Length", "C0", "C1", "C2"],
              [[x0, length, *c]])
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
