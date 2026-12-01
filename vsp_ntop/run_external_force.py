"""A force from your own Python tool (inlets, nozzles, ...), applied along a line of action from the nTop block, as a
coefficient table for the aero database.

    python -m vsp_ntop.run_external_force SETTINGS_FILE

The tool is ``path/to/file.py:function`` or ``package.module:function`` (function default ``force``), called once with
every flight condition as vectors:

    function(flight: dict[str, np.ndarray], params: dict[str, float]) -> np.ndarray of length n (newtons)

``flight`` holds FLIGHT_KEYS, each of length n; ``params`` the block's Parameter Names and Values. The result is the
force along the line of action's direction (positive along it). See examples/external_force_template.py.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys

import numpy as np

from .common import DriverError, Log, Settings, main_wrapper, write_csv
from .flight import Flight
from .geometry import unit, wind_axes

FLIGHT_KEYS = ("Mach", "Altitude", "AoA", "Beta", "Temperature", "Pressure", "Density", "Velocity", "Dynamic_Pressure",
               "Re_cref")  # SI; angles in degrees
FRAMES = ("body", "freestream")
HEADER = ("Mach", "Altitude", "AoA", "Beta", "CA", "CY", "CN", "Cl", "Cm", "Cn", "Sref", "Bref", "Cref", "Xref", "Yref",
          "Zref")


def load_tool(spec):
    """The function named by ``file.py:function`` or ``module:function``."""
    spec = spec.strip().strip('"')
    if not spec:
        raise DriverError("no Tool given: file.py:function or package.module:function")
    m = re.match(r"^(.*):(\w+)$", spec)  # a trailing :name (a drive letter's colon is followed by a path)
    target, name = (m.group(1), m.group(2)) if m else (spec, "force")
    try:
        if target.lower().endswith(".py"):
            path = os.path.abspath(target)
            if not os.path.isfile(path):
                raise DriverError(f"tool file {path} not found")
            sys.path.insert(0, os.path.dirname(path))  # the tool may import its neighbours
            mod_spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
            module = importlib.util.module_from_spec(mod_spec)
            mod_spec.loader.exec_module(module)
        else:
            module = importlib.import_module(target)
    except DriverError:
        raise
    except Exception as e:  # the tool's own import errors, named
        raise DriverError(f"loading tool {target}: {type(e).__name__}: {e}")
    fn = getattr(module, name, None)
    if not callable(fn):
        raise DriverError(f"tool {target} has no function {name}")
    return fn


def call_tool(fn, flight, params):
    n = len(flight["Mach"])
    try:
        out = fn(flight={k: v.copy() for k, v in flight.items()}, params=dict(params))
    except Exception as e:
        raise DriverError(f"the tool failed: {type(e).__name__}: {e}")
    out = np.asarray(out, float).reshape(-1)
    if out.shape != (n,):
        raise DriverError(f"the tool returned {out.size} values for {n} flight conditions (one force per condition)")
    if not np.isfinite(out).all():
        raise DriverError(f"the tool returned non-finite forces at {int((~np.isfinite(out)).sum())} conditions")
    return out


def coefficients(force, conds, direction, frame, sref):
    """(n, 3) body-axis force coefficients (x aft, y right, z up) of ``force`` newtons along ``direction`` (body) or
    along the freestream."""
    out = np.zeros((len(conds), 3))
    for i, c in enumerate(conds):
        d = wind_axes(c["AoA"], c["Beta"])[0] if frame == "freestream" else direction
        out[i] = force[i] * d / (c["Dynamic_Pressure"] * sref)
    return out


def main(settings_path):
    s = Settings(settings_path)
    work, case = os.path.abspath(s.text("work_dir")), s.text("case")
    os.makedirs(work, exist_ok=True)
    log = Log(os.path.join(work, case + ".ntvsp.log"))
    fl = Flight(s.text("flight"))
    lo, hi = s.real("mach_min", 0.0), s.real("mach_max", 1e9)
    conds = [c for c in fl.conditions if lo <= c["Mach"] < hi]
    if not conds:
        raise DriverError(f"no flight condition in Mach [{lo:g}, {hi:g})")
    frame = s.text("frame", "body").strip().lower()
    if frame not in FRAMES:
        raise DriverError(f"frame = {frame}: expected one of {', '.join(FRAMES)}")
    direction = unit([s.real(f"dir_{c}") for c in "xyz"], DriverError, "line of action direction")
    point = [s.real(f"point_{c}") for c in "xyz"]
    names = [n.strip() for n in s.text("param_names", "").split(";") if n.strip()]
    values = s.reals("param_values") if names else []
    if len(names) != len(values):
        raise DriverError(f"{len(names)} parameter names but {len(values)} values")
    tool = s.text("tool")
    fn = load_tool(tool)
    flight = {k: np.array([c[k] for c in conds], float) for k in FLIGHT_KEYS}
    force = call_tool(fn, flight, dict(zip(names, values)))
    sref, bref, cref, _ = fl.ref
    cf = coefficients(force, conds, direction, frame, sref)
    rows = [[c["Mach"], c["Altitude"], c["AoA"], c["Beta"], *f, 0.0, 0.0, 0.0, sref, bref, cref, *point]
            for c, f in zip(conds, cf)]
    write_csv(os.path.join(work, case + ".ntvsp.coefficients.csv"), HEADER, rows)
    write_csv(os.path.join(work, case + ".ntvsp.force.csv"), ("Mach", "Altitude", "AoA", "Beta", "Force_N"),
              [[c["Mach"], c["Altitude"], c["AoA"], c["Beta"], f] for c, f in zip(conds, force)])
    log(f"tool {tool}: {len(conds)} conditions, parameters " + (", ".join(f"{n} = {v:g}" for n, v in zip(names, values))
                                                               or "none"))
    log(f"line of action through ({point[0]:g}, {point[1]:g}, {point[2]:g}) m, "
        + ("along the freestream" if frame == "freestream" else
           f"along ({direction[0]:.4g}, {direction[1]:.4g}, {direction[2]:.4g}) in body axes")
        + f"; force {force.min():.6g} to {force.max():.6g} N")
    log("done")
    log.close()


if __name__ == "__main__":
    main_wrapper(main)
