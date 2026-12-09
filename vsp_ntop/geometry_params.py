"""Geometry parameters of an OpenVSP model's components, measured at model creation (metres, m^2, m^3, degrees):
``<Case Name>.ntvsp.geometry.csv`` beside the model, for the fits' geometry inputs."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .common import DriverError
from .geometry import arc_length, shoelace

NOSE_SHARE = 0.999  # the nose ends where the section area first reaches this share of the largest


def _trapezoid(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))) if len(x) > 1 else 0.0


def fuselage(layers):
    """A fuselage's parameters from its slices (``layers``: z along x, loops in the section plane)."""
    x = np.array([l.z for l in layers])
    area = np.array([sum(shoelace(p)[0] for p in l.loops) for l in layers])
    area = np.abs(area)
    perimeter = np.array([sum(arc_length(p, closed=True)[-1] for p in l.loops) for l in layers])
    pts = [np.vstack(l.loops) for l in layers]
    width = max(np.ptp(p[:, 0]) for p in pts)
    height = max(np.ptp(p[:, 1]) for p in pts)
    length = float(np.ptp(x))
    big = float(area.max())
    diameter = 2.0 * np.sqrt(big / np.pi)
    nose = float(x[np.argmax(area >= NOSE_SHARE * big)] - x.min())
    return {"Length": length, "Max_Area": big, "Diameter": diameter, "Fineness": length / diameter,
            "Nose_Length": nose, "Nose_Fineness": nose / diameter, "Volume": _trapezoid(area, x),
            "Wetted_Area": _trapezoid(perimeter, x), "Width": float(width), "Height": float(height),
            "Width_Height": float(width / height), "Base_Area": float(area[np.argmax(x)])}


def wing(stations, frame):
    """One wing panel's parameters from its fitted stations (before any extension)."""
    z = np.array([s.z for s in stations])
    chord = np.array([s.chord for s in stations])
    le = np.array([frame.point(s.le[0], s.le[1], s.z) for s in stations]).reshape(len(stations), 3)
    span = float(np.ptp(z))
    area = _trapezoid(chord, z - z.min())
    root, tip = chord[np.argmin(z)], chord[np.argmax(z)]
    run = le[np.argmax(z), 0] - le[np.argmin(z), 0]
    return {"Span": span, "Root_Chord": float(root), "Tip_Chord": float(tip), "Taper": float(tip / root),
            "Planform_Area": area, "Aspect_Ratio": span * span / area if area > 0 else 0.0,
            "LE_Sweep": float(np.degrees(np.arctan2(run, span))) if span > 0 else 0.0,
            "Thickness": float(max(s.thickness for s in stations))}


def whole(triangles):
    """The whole model's extent from its tessellation ((n, 3, 3) triangles)."""
    p = np.asarray(triangles, float).reshape(-1, 3)
    lo, hi = p.min(axis=0), p.max(axis=0)
    return {"X_Min": float(lo[0]), "X_Max": float(hi[0]), "Length": float(hi[0] - lo[0]),
            "Span": float(hi[1] - lo[1]), "Height": float(hi[2] - lo[2])}


def path(base):
    return base + ".ntvsp.geometry.csv"


def write(base, params):
    """``params``: component -> {name: value}; written as Parameter (``Component.Name``), Value."""
    rows = [(f"{c}.{k}", v) for c, p in params.items() for k, v in p.items()]
    pd.DataFrame(rows, columns=["Parameter", "Value"]).to_csv(path(base), index=False)
    return len(rows)


def read(base):
    """{Component.Name: value} of an OpenVSP Model (VSP) run."""
    if not os.path.isfile(path(base)):
        raise DriverError(f"{path(base)} not found: connect the output of OpenVSP Model (VSP), run again if it "
                          "predates geometry parameters")
    t = pd.read_csv(path(base))
    return dict(zip(t["Parameter"].astype(str), t["Value"].astype(float)))


def configuration(model, names, values, label):
    """A configuration's parameters: the model's (``model`` its base, or empty) and the user's names and values."""
    out = read(model) if model.strip() else {}
    names = [n.strip() for n in names.split(";") if n.strip()]
    vals = [float(v) for v in values.split(";") if v.strip()] if names else []
    if len(names) != len(vals):
        raise DriverError(f"{label}: {len(names)} Parameter Names for {len(vals)} Parameter Values")
    out.update(zip(names, vals))
    return out


def scaling(configs, names, labels):
    """{name: [mean, sd, min, max]} of the chosen parameters over the training configurations (sd 1 if all equal)."""
    out = {}
    for n in names:
        missing = [l for c, l in zip(configs, labels) if n not in c]
        if missing:
            known = sorted(set().union(*configs))
            raise DriverError(f"geometry parameter {n} is not given for {', '.join(missing)}; given: "
                              f"{', '.join(known) or 'none (connect OpenVSP Model or give Parameter Names)'}")
        v = np.array([c[n] for c in configs], float)
        sd = float(v.std())
        out[n] = [float(v.mean()), sd if sd > 1e-12 * max(1.0, abs(v.mean())) else 1.0, float(v.min()),
                  float(v.max())]
    return out


def scaled(config, scale, label):
    """The configuration's chosen parameters, centred and scaled as in training."""
    missing = [n for n in scale if n not in config]
    if missing:
        raise DriverError(f"{label}: the recipe needs geometry parameters {', '.join(missing)}: connect the "
                          "configuration's OpenVSP Model or give them as Parameter Names and Values")
    return {n: (config[n] - m) / s for n, (m, s, _, _) in scale.items()}


def outside(config, scale):
    """Chosen parameters outside their training range, as text."""
    return [f"{n} = {config[n]:.4g} (trained {lo:.4g} to {hi:.4g})" for n, (_, _, lo, hi) in scale.items()
            if not lo - 1e-9 * max(1.0, abs(lo)) <= config[n] <= hi + 1e-9 * max(1.0, abs(hi))]
