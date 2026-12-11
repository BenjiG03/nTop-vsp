# Handoff, 2026-12-10

Branch `aero-fit-surrogates`, pushed through 861af61 (set 2 code and these notes in the next commit).

## Done
- Local Inclination on Model / on Mesh blocks over a shared `Local Inclination (VSP)` block (Method: Modified
  Newtonian, Tangent Wedge, Tangent Cone); Surface Cp reader; Shock-Expansion Tip Start (Tangent Cone or Cone at
  Incidence). All tests passed (170 unit, 46 e2e).
- Geometry DoE set 1 (11 vehicles, 88 SU2 runs), learning curves `results/learning.{txt,png}`:
  ridge, Bayes, kriging, PySR on reference / residual / methods inputs, plus the Cp-level fit (`cp_fit.py`).
- Findings: fits that use methods as inputs win CN and Cm. Residual-on-SE alone hurts: SE overpredicts body lift.
  Cp fit: CN 0.09, Cm 0.11 at k = 0; it gains little from revealed runs. CA is weak for every method fit: kriging on
  SU2 alone is best from k = 1.

## Open
- CA: probably the swept fin leading edge (tangent wedge uses freestream Mach, not Mach normal to the edge).
  Candidate: a sweep-aware leading-edge term in the Cp fit, plus hierarchical vehicle terms so revealed runs count.
- Cone at Incidence tip start is grid-dependent at high incidence (CN +5% from 8 to 96 rows, 15 deg cone, M 3, a 10).
- v07 (set 1) failed to mesh; never retried.

## Set 2 SU2 batch: done 2026-12-11 01:13
108 runs on 13 vehicles (w01, w03, w04, w06, w08-w13, w15, w16, w18), in `results/su2_2.json`. Five vehicles never
meshed after all retries: w02, w05, w07, w17 (6 fins) and w14 (rectangle, x4). Rolled meshes (w10, w11, w12, w15,
w16): fin deflections within 0.11 deg of the design.

Shock-expansion vs SU2 surface Cp, set 1 bodies (2026-12-11): at alpha 0 SE is low everywhere by 0.02 (nose) to
0.04 (aft), no pressure recovery (TR 1328 second-order would address it). Incidence adds windward +0.02 to +0.06 and
leeward -0.02 to -0.04: no crossflow, as each meridian marches alone. Windward looks right at alpha 8-12 only because
the two cancel. No conical Prandtl-Meyer exists (simple waves are planar only).

### Batch notes
`GEOMETRY_DOE_SET=2`: 18 vehicles `w01..w18` (`results/vehicles_2.{json,png}`):
- Sections: circle, trapezoid, rectangle, rounded square (50 mm side, 12 mm corners, at d = 54).
- Fin layouts: +4, x4, 3 (one fin up), 6.
- All-moving fin deflections, hinged at mid root chord: delta_k = delta_pitch sign(cos phi_k) + delta_roll.
  delta_pitch is in [-10, 10] deg and delta_roll in [-4, 4] deg; both shrink together where a root would leave the
  body (w04, w17).
- Six conditions per vehicle: Mach 2-6, alpha -4, 0, 4, 8, 12.

Summaries add Cl, Cn and a per-fin `fins` list: phi, delta, the six coefficients, and the hinge moment Ch.
- SU2 takes about 9 min a run while the next vehicle meshes alongside. That is roughly 11 vehicles (66 runs) by morning,
  in design order.
- Progress: `runs/geometry_doe_2/batch.out`. Results: `results/su2_2.json` (rewritten after each vehicle).
- Resume after a stop, skipping finished runs:

      GEOMETRY_DOE_SET=2 sh build/py.sh validation/geometry_doe/cfd.py batch HOURS

- If meshing stops with "Could not login", sign in to the nTop app and resume.
- Mesh failures: nTop's remesher tears slivers or crosses triangles at the fins' sharp edges, mostly where a fin
  lies diagonal to its axis-aligned grid (x4, 3 and 6 fin layouts). New meshes (cfd.RETRIES, mesh_roll) do three things:
  - fillet the fins to the body (`vehicles.fillet`, at most 0.75 mm deep);
  - use finer fin triangles (0.4 of the wall edge);
  - mesh rolled so the first fin lies on +y; `_parse_unrolled` turns the nodes back when converting to .su2. Fin angles
    and deflections were measured on w15 and w16 against the design, all within 0.06 deg.
  Each run's summary records its mesh settings. w01, w03, w04 and w06 are the old unfilleted, unrolled meshes.
  w14 failed every retry, even rolled. A 2 mm tolerance does not help (and stays under the 24 GB cap).
- The batch runs extra Mach-alpha grid points on meshed vehicles while it waits for a mesh. Earlier mesh failures go last.
- A Windows restart at 04:00 stopped the first batch after 20 runs (`runs/geometry_doe_2/batch_1.out`). Restarted
  around noon on 2026-12-10, for 12 h.
- Next: run the methods on set 2. Deflected fins are not in `methods.py` yet. Then extend `learning.py` / `cp_fit.py`
  to sets 1 + 2. Deflection and per-fin loads are new targets (fin CN and Ch versus delta).
