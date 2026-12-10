"""nTop_vsp methods on the hobby rockets (round, trapezoid section) and the geometry DoE vehicles (v01, ...), one
ntopcl notebook of the blocks each.

    sh build/py.sh validation/rocket_methods/methods.py [round|trapezoid|v01 ...]

OpenVSP model: body Fuselage (Set None), four fins as Thin Wings from the body surface (Whole Wing = exposed fin).
Body: Tangent Wedge, Tangent Cone, Modified Newtonian (on Mesh, Bodies Only, normals from the body implicit) and
Body Lift (slender body, crossflow off: inviscid). Fins: the same three on Wings Only (normals from the fin implicits),
Shock-Expansion on Mesh (defaults: automatic start, 5 deg shock threshold) on each; VSPAERO
vortex lattice (fixed wake, one Flight Condition per Mach). Leeward Prandtl-Meyer (tw, tc; freestream on separated
faces: no base drag) or Newtonian Shadow (tws, tcs); Modified Cp_max. Moments about the nose tip over Sref d, as cfd.py.
Variants: round (cfd.py's grid plus hypanel's earlier Mach 8-15 points), trapezoid (noncircular study's body and
SU2 grid), both d = 54 mm, and the DoE vehicles (geometry_doe/vehicles.py: Mach 2-6 x alpha 0-12, their own d). Outputs: runs/rocket_methods/methods/<variant>/<case>.ntvsp.{coefficients,polar}.csv.
"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
import cfd  # noqa: E402  (before the other studies' folders join the path: noncircular has a cfd.py too)

sys.path += [os.path.join(os.path.dirname(HERE), "rasaero"), ROOT, os.path.join(os.path.dirname(HERE), "noncircular")]
import rocket as rk  # noqa: E402

import aero_blocks as a  # noqa: E402
import drag_blocks as d  # noqa: E402
import model_blocks as mb  # noqa: E402
import vspaero_blocks as v  # noqa: E402
from ntopfile import Graph  # noqa: E402
import geometry as trap  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(HERE), "geometry_doe"))
import vehicles as vh  # noqa: E402

RUNS = os.path.join(ROOT, "runs", "rocket_methods", "methods").replace("\\", "/")
VARIANTS = {  # body(g), fins(g), Mach numbers, angles of attack, reference diameter (mm)
    "round": (rk.body, lambda g: rk.fins(g, inner_fraction=1.0), cfd.MACHS + (8.0, 10.0, 15.0), cfd.ALPHAS, 54.0),
    "trapezoid": (trap.body, lambda g: trap.fins(g, inner_fraction=1.0), (2.0, 3.0, 5.0), (-4.0, 0.0, 4.0, 8.0), 54.0),
}
for _v in vh.load():
    VARIANTS[_v.name] = (lambda g, v=_v: vh.body(g, v), lambda g, v=_v: vh.fins(g, v, 1.0), vh.MACHS, vh.ALPHAS,
                         _v.diameter)


def work(variant):
    return f"{RUNS}/{variant}"


DEG = math.radians(1.0)
MESH_METHODS = {"tw": (1, 0), "tc": (2, 0), "tws": (1, 1), "tcs": (2, 1), "newt": (0, 0)}  # (Method, Expansion)


def lst(g, typ, items):
    return g.block(f"core.list<{typ}>", f"list<{typ}>", items, top=False)


def blocks():
    return {"fus": mb.fuselage_block(), "wing": mb.wing_block(), "model": mb.model_block(), "flight": a.flight_block(),
            "li": a.local_inclination_model_block(), "se": a.shock_expansion_block(),
            "lift": d.body_lift_block(), "solver": v.solver_block(), "ana": v.analysis_block()}


def flight(g, blk, machs, alphas, wdir, case, d_mm=54.0):
    return rk.call(g, blk, {
        "Mach": lst(g, "real", [g.real(m) for m in machs]),
        "Altitude": lst(g, "real", [g.real(0.0, rk.LENGTH)]),
        "Angle of Attack": lst(g, "real", [g.real(x * DEG, rk.ANGLE) for x in alphas]),
        "Sideslip": lst(g, "real", [g.real(0.0, rk.ANGLE)]),
        "Reference Area": g.real(0.25 * math.pi * d_mm**2 * 1e-6, rk.AREA),
        "Reference Span": g.real(d_mm * 1e-3, rk.LENGTH),
        "Reference Chord": g.real(d_mm * 1e-3, rk.LENGTH),
        "Moment Reference Point": g.point(0, 0, 0),
        "Working Directory": g.file_path(wdir), "Case Name": g.text(case)}, case)


def analyses(g, B, variant, wdir, tag=""):
    """The OpenVSP model, the full Flight Condition and the on-mesh and Body Lift results, by case name
    (``tw_body``, ..., ``se_fins``, ``sbt_body``). ``tag`` prefixes node and case names (several variants in one notebook)."""
    make_body, make_fins, machs, alphas, d_mm = VARIANTS[variant]
    body = make_body(g)
    fins = make_fins(g)
    run = {"Working Directory": g.file_path(wdir)}
    comps = lst(g, "text", [
        rk.call(g, B["fus"], {"Bodies": lst(g, "implicit", [body]), "Names": lst(g, "text", [g.text("Body")]),
                              "Set": g.choice(list(mb.SETS), 2)}, f"{tag}Body Component"),
        rk.call(g, B["wing"], {"Bodies": lst(g, "implicit", fins), "Names": lst(g, "text", [g.text("Fin")]),
                               "Set": g.choice(list(mb.SETS), 1),
                               "Span Axes": lst(g, "vector", [g.vector(0, 1, 0), g.vector(0, 0, 1),
                                                               g.vector(0, -1, 0), g.vector(0, 0, -1)]),
                               "Symmetry": g.choice(list(mb.SYMMETRY), 0), "Extension": g.real(0.0, rk.LENGTH),
                               "Force Accounting": g.choice(list(mb.ACCOUNTING), 0)}, f"{tag}Fin Components")])
    vsp = rk.call(g, B["model"], {"Components": comps, **run, "Case Name": g.text(f"{tag}model")}, f"{tag}Model")
    fc = flight(g, B["flight"], machs, alphas, wdir, f"{tag}flight", d_mm)
    fin_body = rk.boolean(g, "union", fins, f"{tag}Exposed Fins")
    res = {}
    for part, normals, comp in (("body", body, 2), ("fins", fin_body, 1)):
        for prefix, (law, expansion) in MESH_METHODS.items():
            case = f"{prefix}_{part}"
            res[case] = rk.call(g, B["li"], {
                "OpenVSP Model": vsp, "Components": g.choice(list(a.MESH_COMPONENTS), comp), "Body": normals,
                "Flight Condition": fc, "Method": g.choice(list(a.LI_METHODS), law),
                "Expansion": g.choice(list(a.TW_EXPANSION), expansion), **run, "Case Name": g.text(tag + case)},
                f"{tag}{prefix} {part}")
        res[f"se_{part}"] = rk.call(g, B["se"], {
            "OpenVSP Model": vsp, "Components": g.choice(list(a.MESH_COMPONENTS), comp), "Flight Condition": fc,
            **run, "Case Name": g.text(f"{tag}se_{part}")}, f"{tag}se {part}")
    res["sbt_body"] = rk.call(g, B["lift"], {"OpenVSP Model": vsp, "Flight Condition": fc,
                                             "Potential Lift": g.choice(list(d.BODY_POTENTIAL), 0),
                                             "Viscous Crossflow": g.choice(list(d.BODY_CROSSFLOW), 1), **run,
                                             "Case Name": g.text(f"{tag}sbt_body")}, f"{tag}Slender Body")
    return vsp, fc, res


def vlm(g, B, vsp, fl, wdir, case):
    """VSPAERO vortex lattice on the model's Thin fins, fixed wake."""
    ss = rk.call(g, B["solver"], {"Processors": g.integer(4), "Wake": g.choice(["Relaxed", "Fixed"], 1)},
                 f"{case} Solver Settings")
    return rk.call(g, B["ana"], {"OpenVSP Model": vsp, "Flight Condition": fl, "Solver Settings": ss,
                                 "Working Directory": g.file_path(wdir), "Case Name": g.text(case)}, case)


def build(variant):
    B = blocks()
    g = Graph()
    wdir = work(variant)
    vsp, _, res = analyses(g, B, variant, wdir)
    outs = [vsp] + list(res.values())
    _, _, machs, alphas, d_mm = VARIANTS[variant]
    for m in machs:  # one Flight Condition per Mach: VSPAERO crosses Mach with every Reynolds number
        outs.append(vlm(g, B, vsp, flight(g, B["flight"], (m,), alphas, wdir, f"flight_M{m:g}", d_mm), wdir,
                        f"vlm_fins_M{m:g}"))
    return g, list(B.values()), g.block("core.group<any>", "group", outs, "Results")


def main(variant="round"):
    os.makedirs(work(variant), exist_ok=True)
    g, blocks, out = build(variant)
    _, log, dt = rk.run(g, blocks, out, "group", f"{work(variant)}/methods.ntop", timeout=5400, settle=20)
    print(f"{variant}: {dt:.0f} s", flush=True)
    for line in log.splitlines():
        if "[E]" in line or "wetted area" in line or "buried" in line:
            print(line[:250], flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["round"]:
        main(name)
