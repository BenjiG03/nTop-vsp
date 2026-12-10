"""Tangent Wedge on Mesh (VSP) over the full grid on the thin_exposed OpenVSP model (build_models.py): its fins
(Wings Only) and its body (Bodies Only), normals from the nTop implicits.

    sh build/py.sh validation/rasaero/tangent_wedge_sweep.py

Prandtl-Meyer leeward faces, freestream pressure on separated faces (no base drag), Modified Cp_max above shock
detachment. Results: runs/rasaero/sweep/tw_fins, tw_body (``.ntvsp.coefficients.csv``).
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rocket as rk  # noqa: E402
import sweep  # noqa: E402
import aero_blocks as a  # noqa: E402
from ntopfile import Graph  # noqa: E402


def main():
    blk = a.local_inclination_model_block()
    g = Graph()
    flight = g.text(f"{sweep.WORK}/flight_all")
    outs = []
    model = g.text(f"{sweep.MODELS}/thin_exposed_model")
    for name, body, comps in (("tw_fins", rk.boolean(g, "union", rk.fins(g, inner_fraction=1.0), "Exposed Fins"), 1),
                              ("tw_body", rk.body(g), 2)):
        outs.append(rk.call(g, blk, {"OpenVSP Model": model, "Components": g.choice(list(a.MESH_COMPONENTS), comps),
                                     "Body": body, "Flight Condition": flight, "Method": g.choice(list(a.LI_METHODS), 1),
                                     "Working Directory": g.file_path(sweep.WORK), "Case Name": g.text(name)}, name))
    res, log, dt = rk.run(g, [blk], g.block("core.group<any>", "group", outs, "Results"), "group",
                          os.path.join(sweep.WORK, "tangent_wedge.ntop"))
    print(f"{dt:.0f} s, output {'yes' if res else 'no'}")
    for line in log.splitlines():
        if "[E]" in line or "wetted area" in line:
            print(line[:250])


if __name__ == "__main__":
    main()
