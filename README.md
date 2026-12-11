# nTop_vsp

nTop custom blocks that turn **nTop implicit bodies into an OpenVSP model** and run aerodynamic analyses on one shared
**Flight Condition** (Mach and altitude through the US Standard Atmosphere 1976, alpha, beta, reference area, span,
chord and moment point):

- OpenVSP 3.56's **VSPAERO**, **Wave Drag** and **Parasite Drag**, plus **Body Lift** and **RASAero II**;
- computed in nTop on the implicit body: **Modified Newtonian**, **Tangent Wedge / Cone** and a **Viscous
  Correction**.

**Aero Database (VSP)** sums any mix of them, each over its own Mach range, into a six-degree-of-freedom database.
**Aero Fit (VSP)** models reference tables (CFD, test data) from the methods by linear regression, PySR, kriging or
hierarchical Bayes and returns a recipe for new configurations; **Cp Fit (VSP)** does the same on per-face surface Cp
and integrates; **Cp Max Calibration (VSP)** fits a Cp Max Factor field for Modified Newtonian.
**Center of Pressure (VSP)** and **Polar Plot (VSP)** read it. Because the geometry stays parametric in nTop, its
inputs can be database variables too: `examples/x59_doe.py` runs a design of experiments over an X-59-style wing.

Test geometry: the X-59 hackathon starter in `../x59-hackathon-starter` (MIT License, Copyright (c) 2026
matthewmuellernTop; notice in `examples/X-59_STARTER_LICENSE.txt`).

## How it works

```
implicit bodies ─► OpenVSP Fuselage / Wing / Duct (VSP) ─► OpenVSP Model (VSP) ─► <case>.vsp3
Flight Condition (VSP) ──────────────── into every analysis ─────────────────────────┤
   VSPAERO · Wave Drag · Parasite Drag · Body Lift · RASAero II · Newtonian · Tangent Wedge · Viscous
                                  │ (one Contribution block each)
                     Aero Database (VSP) ─► readers, Center of Pressure, Polar Plot
```

Driver blocks write a settings file (`key = value`, SI units) and run `python -m vsp_ntop.<module> <settings>` with
nTop's **Run Command**. The drivers run OpenVSP and VSPAERO and write CSV files that reader blocks import. A failed run
stops the notebook with the driver's error; every run leaves `<Case Name>.ntvsp.log`. Modified Newtonian (VSP) is a
pure nTop block graph; the on-mesh blocks sum faces with numba kernels (`mesh_kernels.py`, compiled once and cached).

- `blocks/`: the custom blocks, one `.ntop` each (File > Import, or drag into a notebook).
- `examples/`: the X-59 aero database and mixed-analysis notebooks, and the DOE script.
- `vsp_ntop/`: the drivers (an installable package).
- `tests/`: E2E tests on a prebuilt notebook (`e2e.ntop`).
- `validation/`: wave drag Mach range, Newtonian, RASAero II rocket (`rasaero/REPORT.md`), noncircular body
  (`noncircular/REPORT.md`), CAD export and lofted CAD studies, and Newtonian, tangent wedge, tangent cone and
  shock-expansion against exact solutions and NACA TR 1328 (`local_methods/results/REPORT.md`).

## Setup

1. Unpack OpenVSP 3.56 (Windows 64-bit).
2. A plain virtual environment (no conda), from `requirements.txt`:
   ```
   python -m venv .venv
   .venv/Scripts/python -m pip install uv
   .venv/Scripts/uv pip install -r requirements.txt --python .venv/Scripts/python.exe
   ```
3. Set, then restart nTop:
   - `NTOP_PYTHON_PATH`: `.venv/Scripts/python.exe`;
   - `VSP_PATH`: the folder with `vspscript.exe` and `vspaero.exe`;
   - `RASAERO_PATH` (RASAero II only): the folder with `RASAero II.exe` (free from rasaero.com, not redistributable).

Each driver block's only path input is **Working Directory** (empty: `%TEMP%/ntop_vsp`). nTop asks once to trust Run
Command blocks.

## Blocks

| Block | Output | Purpose |
|---|---|---|
| OpenVSP Fuselage (VSP) | text | implicit bodies as OpenVSP Fuselages |
| OpenVSP Wing (VSP) | text | implicit lifting surfaces as Wings: span axes, symmetry, extension into the body, force accounting |
| OpenVSP Duct (VSP) | text | the side wall of a body with planar ends, as an open Fuselage |
| OpenVSP Model (VSP) | model path | builds `<case>.vsp3` from component lines; geometry parameters |
| OpenVSP Model Check (VSP) | list of reals | per component: distance from the OpenVSP surface to the nTop contours |
| OpenVSP Model Mesh (VSP) | mesh | OpenVSP's tessellation |
| OpenVSP CAD Export (VSP) | file path | STEP or IGES by OpenVSP's own export: trimmed, stitched or untrimmed |
| Lofted CAD Export (VSP) | file path | fuselage bodies as STEP solids fitted straight to their nTop slices |
| Flight Condition (VSP) | results path | Mach with altitudes, alphas, betas; the reference |
| VSPAERO Solver Settings (VSP) | text | threads, wake, far field, convergence and solver options |
| VSPAERO Analysis (VSP) | results path | model, flight condition, Mach range, body wakes, settings, pressure export |
| VSPAERO Coefficient (VSP) | list of reals | any polar column, one value per case |
| Wave Drag (VSP) | results path | area-rule wave drag at the supersonic Mach numbers |
| Wave Drag Result / Area Distribution (VSP) | list of reals | CD_wave per Mach; one rotation section's areas |
| Parasite Drag Component (VSP) | text | one component's form factor, laminar fraction, Q, roughness |
| Parasite Drag (VSP) | results path | component buildup, one run per flight point |
| Parasite Drag Result / Component Values (VSP) | list of reals | totals per flight point; one buildup column |
| Body Lift (VSP) | results path | fuselage normal force: slender-body nose lift, optional viscous crossflow |
| RASAero II (VSP) | results path | RASAero II on a rocket's OpenVSP model |
| Modified Newtonian (VSP) | results path | Newtonian forces by nTop Surface Integrals |
| Local Inclination on Model (VSP) | results path | Modified Newtonian, tangent wedge or tangent cone on an OpenVSP model's faces |
| Local Inclination on Mesh (VSP) | results path | the same on any surface mesh |
| Local Inclination (VSP) | results path | the solver both call, on a faces step's faces |
| Shock-Expansion on Mesh (VSP) | results path | streamlines traced on OpenVSP's surface grids, marched through expansions and shocks |
| Modified Newtonian Pressure (VSP) | scalar field | static pressure (Pa) of one case on the body |
| Surface Cp (VSP) | Scalar Point Map | exported Cp of one case |
| Surface Pressure (VSP) | Scalar Point Map | the same as p_inf + q Cp (Pa) |
| Surface Pressure Jump (VSP) | Scalar Point Map | VSPAERO thin-surface jump q ΔCp plus a Reference Pressure |
| Viscous Correction (VSP) | results path | skin friction at every condition, on another analysis's exported faces and Cp |
| Aero Coefficients (VSP) | results path | six coefficient lists from anywhere |
| Aero Contribution (VSP) and its wrappers | text | one analysis's share of the database: Use, Mach range, Scale |
| Base Drag Contribution (VSP) | text | base pressure law times a given base area, as a contribution |
| External Force Contribution (VSP) | text | your Python tool's force along a declared line of action |
| Reference Aero Table (VSP) | results path | a reference table with column aliases, as a coefficient table |
| Aero Fit Case (VSP) | text | one configuration: reference, methods (flight condition + contributions, or a database) |
| Aero Fit (VSP) | recipe path | a model of the references (linear, PySR, kriging, hierarchical Bayes); metrics and charts |
| Apply Aero Fit (VSP) | results path | a recipe on one configuration's methods |
| Cp Fit Case (VSP) | text | one configuration: reference surface Cp, methods with exported pressures |
| Cp Fit (VSP) | recipe path | a model of the reference Cp per face; Cp and integrated-load metrics |
| Apply Cp Fit (VSP) | results path | a Cp recipe on one configuration's exported pressures, integrated |
| Cp Max Calibration (VSP) | recipe path | a Cp Max Factor(x/L) for Modified Newtonian, fitted to windward reference Cp |
| Apply Cp Max Calibration (VSP) | scalar field | the Cp Max Factor of one configuration |
| Aero Database (VSP) | results path | sums contributions at every condition; design variables; DOE file |
| Aero Database Coefficient / Table (VSP) | list of reals / table | one column, or the whole database |
| Center of Pressure (VSP) | list of points | centres of pressure, or each alpha sweep's aerodynamic centre |
| Polar Plot (VSP) | image path | one database quantity against another (matplotlib) |

Lengths go to OpenVSP in metres; references are nTop quantities with units.

## From implicit to OpenVSP

![OpenVSP model of the X-59 starter](examples/x59_openvsp_model.png)

Component blocks take a list of **Bodies** and **Names** (wings also one **Span Axis** per body). nTop cuts each body
with **Slice Body** and exports the contours to CLI; **Slice Spacing** and **Contour Tolerance** set the resolution.

- **Fuselage fit** (`fit.fit_fuselage`): half the **Sections** by clustering, the rest where interpolating the outline
  misses most. Pointed ends become point sections placed from a √area fit (rounded below p = 0.75); blunt ends get a
  flat cap within half a slice spacing. Skinning angles are set per section and side from the slices; OpenVSP's
  defaults flared blunt ends by a tenth of the radius. Sections are written straight into the `.vsp3` (2 s against
  51 s through the API).
- **Wing fit** (`fit.fit_wing`): chord line, twist, thickness and airfoil per slice; sections where they stop varying
  linearly (**Section Tolerance**). **Symmetry** is OpenVSP's planar symmetry; **Trailing Edge: Sharp** shears a blunt
  base onto the chord line.
- **Wings in a body**: **Extension** carries a wing inboard, stopping short of the axis (crossing thin surfaces gave
  VSPAERO no finite result). **Force Accounting**: Whole Wing, Exposed Strip (inboard strips' loads removed from
  VSPAERO's `.lod`), or Exposed Strip + Carry-over, which adds TR 1307's $K_{B(W)}$ share of each wing's normal force
  on the body (`carryover.py`: supersonic planar model, slender-body theory elsewhere). On a cruciform rocket exposed
  strips are 10% under to 5% over SU2's fin lift (Mach 2 to 5). Local Inclination and Shock-Expansion on Model
  follow it too (`accounting.py`), and so Viscous Correction on their faces: Exposed Strip is CompGeom's exposed faces;
  Whole Wing the wing's whole surface, inside the body too (at its own normals; an Extension's root cap left out);
  Carry-over adds the same term to their face sums.
- **Fit check**: `<case>.ntvsp.model.csv`, **OpenVSP Model Check (VSP)**. X-59: 0.1 to 10 mm mean per component,
  largest 435 mm at the nacelle inlet step. The whole model takes about 70 s in nTop.
- **Slicer conventions** (nTop 6.3.3): contours come in the frame's axes, except along exactly ±x, ±y, ±z where they
  come in world axes; the driver handles all cases.

## Ducts and CAD

**OpenVSP Duct (VSP)** cuts a body with planes turning from the inlet plane to the outlet plane and makes its outer or
inner wall an open Fuselage; sides are skinned free (OpenVSP's coupled defaults bowed a tube by 0.1 m). A waisted duct
fits within 0.8 mm on 1 m.

**OpenVSP CAD Export (VSP)** (`run_cad.py`): Trimmed (one intersected solid), Stitched (one solid per component) or
Untrimmed surfaces, always declared in metres. Optional **Planar End Caps** rebuild flat caps as planes
(`step_caps.py`). Use Stitched for nTop: it round-trips within 0.05 mm, Trimmed does not, and Trimmed drops a duct's
inner wall. Results: `validation/cad_export/results.txt`.

**Lofted CAD Export (VSP)** (`loft.py`, `step_write.py`) skips OpenVSP's skinning, which cannot follow a
flattened section. One bicubic B-spline surface is least-squares fitted through every slice, split at the four
centre-line crossings; corners over 30° become sharp edges (chines). The surface is cut into clamped B-spline faces,
one closed solid per body, AP214 in millimetres (`docs/STEP_FORMAT.md`). Against exact bodies the loft is within
0.001 mm mean and 0.05 mm max, where OpenVSP's surface is 0.02 to 0.04 mm mean and 0.24 to 0.36 mm max
(`validation/loft_cad/results.txt`). Limits: one contour per slice, bodies along x, sharp edges only at the four
split points.

## VSPAERO

Defaults **Wing: Thin, Fuselage: None**: on the X-59 every configuration with a thick fuselage gave wrong supersonic
drag, overlapping thick bodies broke the mesh, and thin fuselages gave NaN.

- The panel method (Thick) is a subsonic option; keep body panels near square (**Panel Aspect Ratio** 1.5).
- Thin surfaces crossing near a tip give NaN above Mach 1: cut them in nTop.
- **Wake Nodes** 16 and a fixed wake: within 0.2% and 0.1% of the slower settings.
- Moments are reported in body-axis signs (Cl right wing down, Cm nose up, Cn nose right).
- **Convergence check**: GMRES targets reached, finite coefficients and, with a relaxed wake, CL, CD and Cm changing
  less than 10% over the last iteration. Failures stop the notebook unless set to warn
  (`<case>.ntvsp.convergence.csv`).
- For parallel runs, split a sweep into Analysis blocks with adjacent Mach ranges.

## Wave drag range

`validation/wave_drag_mach.py`: OpenVSP's area rule is within 1.4% of linear theory on a Sears-Haack body to Mach 2.5
(+18% at Mach 4). Wings need many rotation sections at high aspect ratio (30 is enough for the X-59). Linear theory
holds to Mach × forebody angle ≈ 0.2 and Mach × t/c ≈ 0.5: for a slender supersonic aircraft roughly **Mach 1.2 to
2.5**. Blunt bases and inlets make the result grow with the slice count.

![Wave drag study](validation/results/wave_drag_mach.png)

## Flight condition

Every **Mach** runs at every **Altitude** (US Standard Atmosphere 1976 via `ambiance`), and every such flight point
at each **Angle of Attack** and **Sideslip** (alpha fastest, then beta, altitude, Mach). The reference travels with the conditions.
VSPAERO, Newtonian, Tangent Wedge and the Viscous Correction also have **Mach Min** and **Mach Max**.

## Body lift and RASAero II

**Body Lift (VSP)** samples the fuselages in rings normal to x. Slender-body lift
dCN/dx = (dS/dx / Sref) sin 2α cos(α/2) acts where the area grows; Allen-Perkins crossflow (Jorgensen's Cdn) is
optional. **Slender Body (Section Shape)** uses each section's crossflow apparent mass (source panels) instead of its
area, so a section wide across the crossflow lifts more (part of SU2's noncircular nose lift is beyond it). With Exposed Strip + Carry-over fins, CN is
within −8% to +4% of SU2 at Mach 2 to 5.

**RASAero II (VSP)** fits a RASAero II design to the OpenVSP model (nose, tube, boattail, one fin set), drives RASAero
II's window (MSAA, needs a desktop session) at whole degrees of total alpha and each altitude, and returns a
coefficient table. The fitted design is within 1 to 2% of hand-written designs.

## Newtonian, tangent wedge and viscous correction

- **Modified Newtonian (VSP)**: Cp = Cp_max max(−n·V, 0)², n the unit gradient of the body's field; one Surface
  Integral per component. Cp_max: Rayleigh pitot (Modified) or 2 (Classical), times the **Cp Max Factor** (a
  scalar field, default 1; also on Local Inclination). No self-shadowing.
- **Local Inclination on Model / on Mesh (VSP)** (`run_local_inclination.py`): a faces step, then **Local
  Inclination (VSP)**, the shared solver. On Model: OpenVSP's CompGeom trims the components and **Components** picks
  the exposed wings, bodies (every other component) or both (needs `VSP_PATH`). On Mesh: any nTop mesh, exported to STL. Normals are the faces' own, exact on flat faces; on curved
  bodies give the optional **Body** (its gradient), as faceted noses can double CA. With a Body, the log reports how
  well its normals match the faces; under half the area within 25° is an error.
- **Method** (`local_methods.py`): **Modified Newtonian**, Cp_max sin²δ, shadowed leeward; **Tangent Wedge** (exact
  oblique shock) or **Tangent Cone** (Taylor-Maccoll, tabulated per Mach), rising as sin²δ to Cp_max above
  detachment, leeward Prandtl-Meyer or Newtonian shadow (**Expansion**), strongly turned faces blending to
  **Separated Faces**; the tangent methods are supersonic only. The tangent wedge suits thin surfaces: on a slender
  body it over-predicts crossflow lift several times; on the rocket's fins it is within 3% of SU2 at Mach 3 to 5.
  Faces use Cp tabulated against sin δ per Mach (2 × 2048 points, a node at detachment; within 2e-6 of the exact
  law); the bridge above detachment is exact.
- **Shock-Expansion on Mesh (VSP)** (`run_shock_expansion.py`, `shock_expansion.py`): each cell's surface
  streamline is traced upstream on its component's OpenVSP (u, w) grid (`vspgrid.py`) to a ridge (tangent wedge), a
  tip or stagnation point (tangent cone), then marched through Prandtl-Meyer turns and compression-corner shocks.
  A sharp ridge past detachment is sonic at the corner, behind a normal shock. **Tip Start**: Tangent Cone (each
  streamline from the cone of its own inclination) or Cone at Incidence (Stone's first-order yawed cone about the
  tip's axis, total pressure uniform: NACA TR 1328's first-order method, matched within 0.4%); neither is generally
  closer to data. **Corner Shocks**: Oblique (2D) or Conical (the exact cone of half angle the turn, at the local
  Mach). Forces sum CompGeom's exposed faces,
  each with its cell's Cp; no junction flow or shadowing. Validation: `validation/shock_expansion/results/REPORT.md`.
- **Viscous Correction (VSP)**: skin friction with another analysis's Cp as the edge state (**Pressures**: its
  Results, Export Pressures On: Local Inclination on Model or Mesh, Shock-Expansion, VSPAERO thick components, Apply
  Cp Fit), summed over the faces it exported; Eckert laminar, van Driest II turbulent, sudden transition
  (`run_viscous.py`); running lengths start at each component's most upstream face centroid. The edge state is computed once per (Mach, alpha, beta); each altitude adds
  only its Reynolds numbers.

Axes: x along **Aft Axis**, z toward **Up Axis**. Modified Newtonian (VSP) writes
`<Flight Condition>_<Case Name>.ntvsp.coefficients.csv`, the mesh blocks `<Case Name>.ntvsp.coefficients.csv` in the
Working Directory, for **Coefficients Contribution (VSP)**. Validation: `validation/newtonian/REPORT.md` (sphere CD within 8e-4).

**Run time**: Surface Integrals cost 1 to 3 s each per condition. On mesh, 57,400 conditions (14 Mach × 10 altitudes
× 41 alpha × 10 beta) on a 20,000-face VSP mesh take, after numba's first compile: Flight Condition 0.2 s, Newtonian
0.1 s, Tangent Wedge 0.4 s, Viscous Correction 2.7 s, Aero Database 0.5 s. Run them from the Python Server blocks to
skip the per-run Python and numba start-up (about 1 to 2 s).

## Surface pressures

**Export Pressures** (Off by default) on VSPAERO Analysis, Local Inclination and Shock-Expansion on Mesh
writes Cp, one point map per flight condition case:
`<Case Name>.ntvsp.cp.<Case>.csv` and, for VSPAERO's thin surfaces, `.cp_jump.<Case>.csv` (ΔCp), plus
`.pressure_faces.csv` (the faces: centroid, outward vector area, unit normal (the Body's where given, else the mesh's), component; VSPAERO:
Centroids only) for Cp Fit and Cp Max Calibration.
Read them with **Surface Cp (VSP)**, or as pressures with **Surface Pressure (VSP)** (p_inf + q Cp) and **Surface
Pressure Jump (VSP)** (q ΔCp plus a required **Reference Pressure**), both given the Flight Condition. Case numbers are the Case column of
`<Flight Condition>.ntvsp.flight.csv`. Modified Newtonian's pressure is the field of **Modified Newtonian Pressure
(VSP)**; Body Lift exports none.

## Aero database

Each analysis enters the database through a **contribution** (Aero Contribution or its wrappers) with **Use** (all,
drag only, all but drag), **Mach Min / Max** and **Scale**. The database (`run_database.py`) interpolates each
contribution to every condition, moves it to the moment point and reference, and sums: CL, CD, CY in wind axes; Cl,
Cm, Cn in body-axis signs; each contribution's share in its own columns. It reproduced an earlier X-59 database to
1e-12 and a hand calculation to 5e-13.

**`examples/X-59 Aero Database.ntop`**: VSPAERO, Wave Drag and Parasite Drag at Mach 0.6 to 1.8, alpha −2 to 8,
beta 0 and 4 (60 conditions, about 23 minutes on 16 threads). **`examples/x59_doe.py`** runs it per design with
`ntopcl -j` and collects `runs/x59_doe.csv`. Per degree at beta 0:

| Wing span | Inner sweep | CL_α M0.6 | Cm_α M0.6 | CL_α M1.5 | Cm_α M1.5 | CD₀ M1.5 |
|---|---|---|---|---|---|---|
| 8 m | 68.3° | 0.0255 | -0.0067 | 0.0276 | -0.0102 | 0.0229 |
| 9 m | 68.3° (baseline) | 0.0294 | -0.0091 | 0.0322 | -0.0135 | 0.0240 |
| 10 m | 68.3° | 0.0348 | -0.0132 | 0.0377 | -0.0183 | 0.0256 |
| 9 m | 65° | 0.0306 | -0.0068 | 0.0342 | -0.0116 | 0.0245 |
| 9 m | 71° | 0.0281 | -0.0110 | 0.0303 | -0.0150 | 0.0235 |

The baseline's aerodynamic centre moves from 20.95 m subsonic to 21.98 m at Mach 1.8 (AeroSandbox: 20.90 m).

## Coverage of OpenVSP's options

Every VSPAERO, Parasite Drag and Wave Drag option (`dev/inventory.txt`) is a block input or deliberately left out:
reference velocity, X-Z symmetry, FEM/Tecplot output, CG calculation, stall model, rotors, unsteady and stability
runs, control surfaces, `-fem` and `-interrogate`, other atmospheres, excrescences, inflow/outflow faces. Parasite
Drag's default turbulent Cf is Roughness Schlichting Avg Compressible: OpenVSP 3.56's "Schlichting Compressible"
applies no Mach correction.

## Aero fit

Which mix of methods matches the reference data? Each fitted coefficient C (CL, CD, CY in wind axes; Cl, Cm, Cn in
body-axis signs) gets one **Model**:

- **Linear Regression**: C = Σ w · basis(Mach, α) · C_method, basis ∈ {1, α (deg), α², Mach, Mach², √(Mach²−1)
  (0 subsonic), sin α, sin α·|sin α|, 1/√|Mach²−1| (held at 1/0.3 near Mach 1)}, over the switched-on basis functions and every method that gives C. **Offset Terms** add the basis
  alone. Weights need not sum to 1.
- **PySR** (`pip install pysr`; Julia installs on first use): an equation (+ − × ÷, **PySR Max Complexity**) of Mach,
  α (rad), sin α, sin α·|sin α| (crossflow), 1/√|Mach²−1| (held at 1/0.3 near Mach 1) and the methods' C.
- **Kriging**: a trend (constant + w · C_method) plus a Gaussian process over Mach, α and β (those that vary;
  Gaussian correlation, a nugget for scatter between configurations), hyperparameters by maximum likelihood.
- **Hierarchical Bayes**: the linear terms, each configuration's weights drawn about the family's (a linear mixed
  model: family weights, their spread across configurations and the scatter by maximum likelihood). A new
  configuration starts from the family's weights; **Known Points** on Apply (a few reference points of it) update
  them, with standard deviations. Leaving a configuration out shows its update **Revealed Points** of it.

**Geometry parameters.** **OpenVSP Model (VSP)** writes `<case>.ntvsp.geometry.csv`: per fuselage Length, Diameter
(of the largest section area), Fineness, Nose_Length, Nose_Fineness, Volume, Wetted_Area, Width, Height,
Width_Height, Base_Area; per wing Span, Root_Chord, Tip_Chord, Taper, Planform_Area, Aspect_Ratio, LE_Sweep (deg),
Thickness; and Model X_Min, X_Max, Length, Span, Height (SI, named `Component.Name`). The case blocks read them from
their **OpenVSP Model**, plus **Parameter Names** and **Values** of your own. **Geometry Parameters** on the fit picks
those that enter: Linear and Bayes multiply each term by each (centred and scaled over the training configurations);
Kriging and PySR take them as inputs. Apply blocks need the same parameters and log any outside the training range.

**Fit Inputs**: **Method Contributions** (the methods enter the model); **Reference Only** (Mach, α, β alone;
Linear: offset terms), the baseline the methods should beat; **Residual** (the reference minus the **Baseline
Methods**' sum, modelled from Mach, α, β alone; the methods stay at weight 1). Baseline Methods empty: every method.

1. **Reference Aero Table (VSP)**: one configuration's table on a structured grid, with **Aliases**
   (`CL = Lift_Coefficient`, `AoA = alpha_rad * 57.29578`) and its own reference and moment point. CA and CN become CL
   and CD. Missing coefficients are not fitted.
2. **Aero Fit Case (VSP)**: the reference and the methods, either contributions on a Flight Condition or a pre-run
   Aero Database. The contribution **Name** identifies a method across configurations (absent: zero).
3. **Aero Fit (VSP)**: the reference is interpolated (multilinear) to each flight condition inside its grid and moved
   to the flight condition's reference. Regression: Least Squares, Ridge, Lasso or Forward Stepwise (fewest terms
   within 1% of the best cross-validated error); **Max Terms**, **Nonnegative Weights**; **Shrink Toward** Baseline
   Methods (Method Contributions) starts them at weight 1 and fits deviations from their sum (PySR and Kriging: the
   reference minus their sum); validation refits the model per fold: leave one configuration out, 5 folds of points,
   or an 80/20 holdout (metrics on the held-out fifth). Writes `<case>.ntvsp.recipe.json` (the output, with each coefficient's model), `.fit_terms.csv` (linear
   terms), `.fit_metrics.csv` (fit, cross-validated, sum of methods, each method alone), `.fit_points.csv` and
   `<case>_charts/`: for every model summary, parity and curves against α; then linear term sizes and selection
   path, Bayes term sizes and each configuration's weights, kriging correlation lengths, PySR error against equation
   size.
4. **Apply Aero Fit (VSP)**: the recipe on a configuration's methods (same Names); unfitted coefficients are the plain
   sum. Writes a coefficient table for Coefficients Contribution (Bayes: and `.fit_sd.csv`). Conditions outside the
   training range are logged.

5. **Cp Fit (VSP)** corrects surface pressure instead of coefficients. **Cp Fit Case (VSP)**: a reference table of
   surface Cp (one row per point per condition: Mach, AoA, Beta, x, y, z, Cp; **Aliases**, **Length Unit**) and
   contributions of mesh analyses run with Export Pressures on. The first method's faces carry the fit: the reference
   and the other methods map to them by nearest centroid (faces over 2% of the length from any reference point are
   left out of the fit). Per face: δ (inclination to the flow), Mach, φ (around the body axis), x/L along its
   component, M sin α. Same Model, Fit Inputs, regression and validation; Linear bases {1, sin δ, sin²δ, Mach,
   1/√|Mach²−1|, cos φ, x/L, M sin α}. **Max Points** faces are sampled, area-weighted. Leaving configurations out
   also validates the integrated loads. Writes `.cp_recipe.json`, `.cp_fit_metrics.csv` (Cp and CA…Cn),
   `.cp_fit_loads.csv`, `.cp_fit_points.csv`, `<case>_charts/` (Cp and loads parity, the model's charts). **Apply Cp
   Fit (VSP)** evaluates it on a configuration's exported pressures and integrates (optionally exporting the
   corrected pressures).
6. **Cp Max Calibration (VSP)**: windward, Modified Newtonian is Cp = k · Cp_max(M) sin²δ, linear in the factor k,
   so k(x/L) = Σ w · basis {1, x/L, (x/L)²} (× each Geometry Parameter) is a linear regression (or Hierarchical
   Bayes); Cp_max from its **Stagnation Pressure**, x/L = (x − Model.X_Min) / Model.Length, k independent of Mach.
   **Fit To** Surface Pressures: reference Cp on the windward faces (Cp Fit Cases). Forces and Moments: a Reference
   Aero Table's CL, CD, CY, Cl, Cm, Cn (**Coefficients**; Aero Fit Cases), each basis term's Newtonian Cp integrated
   over the faces; coefficients enter unweighted. Either way the faces are the first contribution's (Export
   Pressures on), with their own normals. **Apply Cp Max Calibration (VSP)** returns the configuration's field for
   **Cp Max Factor** (use the recipe's Stagnation Pressure).

Moment weights hold for moments about comparable points. Study: `validation/aero_fit/REPORT.md`, example notebook
`examples/Aero Fit.ntop`.

**Base Drag Contribution (VSP)**: CA = −Cp_base A_base / Sref along x at the **Base Center**; A_base is an input.
Cp_base: Fleeman (−0.12 − 0.13 M² subsonic, −0.25/M supersonic, power off), Gabeaud (−1/M²), vacuum (−2/(γM²)), or a
Mach table.

## Your own force tools

**External Force Contribution (VSP)** brings in a force from your own Python tool (an inlet, a nozzle). The **Tool**
(`C:/tools/inlet_adapter.py:force` or `package.module:function`) is called once, with every flight condition within
Mach Min to Mach Max as vectors:

```python
def force(flight, params):  # flight: Mach, Altitude, AoA, Beta (deg), Temperature, Pressure, Density, Velocity,
    ...                     #   Dynamic_Pressure, Re_cref (SI), arrays of length n; params: Parameter Names -> Values
    return forces           # n forces in newtons, positive along the line of action
```

The block owns the line of action: **Line of Action Point**, and **Line of Action Direction** fixed to the body or
the **Freestream** (positive is drag). The driver divides by q Sref; the moment comes from the point. Start from
`examples/external_force_template.py`; the tool's packages must be installed in the `.venv`.

## Scripting nTop and PySR (`vsp_ntop.lab`)

For trying parameters in nTop and fitting equations to your own data, from the `.venv`:

```python
from vsp_ntop import lab

nb = lab.Notebook("study.ntop", work="runs/lab")        # inputs read once with ntopcl -t (or template=...)
nb.inputs                                               # name -> Input(type, units, default)
runs = nb.sweep([{"Fin Span": s} for s in (150.0, 190.0, 230.0)], reuse=True)
df = lab.table(runs)                                    # inputs, scalar outputs, ok, seconds per run

eq = lab.fit_equation(df[["Fin Span"]], df["CD"], max_complexity=12, unary_operators=["sin"])
eq.formula, eq.front_table, eq.predict(df), eq.at_complexity(5)
eq.save("cd.json")
```

Values are in each input's own units, or `(value, "units")`. `run.outputs` decodes ntopcl's outputs (text, numbers,
points, lists, tables). `reuse=True` skips runs whose inputs and notebook are unchanged. `fit_equation` is the PySR
setup Aero Fit uses (seeded, serial, y standardized); extra keywords go to `PySRRegressor`. See `vsp_ntop/lab.py`.

## Tests and headless runs

```bash
.venv/Scripts/python -m pytest
```

`test_aero_fit.py` (about a minute, no nTop) recovers a known recipe from synthetic methods and checks kriging,
PySR, residual fits, the holdout, geometry parameters and the Bayes update against it; `test_cp_fit.py` recovers a
Cp mix and a Cp Max Factor on spheroids. The E2E tests (about 2 minutes) run
`tests/e2e.ntop` with ntopcl: a sphere, a plate, a 15° cone and a diamond wing at Mach 3 and 8, checking the
Newtonian, local-inclination (model and mesh), shock-expansion blocks, the database, the pressure export, the readers, Aero Fit
(stepwise, kriging, Bayes with Known Points) on the plate, Cp Fit and Cp Max Calibration (fed back to Local
Inclination) on the sphere's exported pressures and Base Drag against
closed-form answers. They need a signed-in nTop and only this repo. ntopcl runs at low priority on half the cores and is stopped
above 8 GB (`NTOPCL_MAX_THREADS`, `NTOPCL_MEMORY_CAP_GB`). ntopcl may not exit after Run Command blocks; the runners
stop it once the output is written.

The `.ntop` files are generated by local tooling that is not part of the repo.

## Known limits

- Runs with the same Working Directory and Case Name overwrite each other.
- One closed contour per cut; fuselages are sliced along +x, wing span axes must be normal to x.
- OpenVSP's skinning smooths abrupt steps (0.43 m at the X-59's nacelle inlet).
- VSPAERO's exported pressures are for viewing: VSPAERO computes its forces from vortex edges.
- nTop pairs lists item by item ("Input list length mismatch" otherwise).
- The on-mesh friction sums of `ntop_newtonian` were not carried over: nTop does not allow lists of lists.
