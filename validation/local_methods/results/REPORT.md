# Local-inclination methods and shock-expansion: exact solutions and NACA TR 1328

Same OpenVSP grid for every method; gamma 1.4. Tangent wedge and cone with Prandtl-Meyer leeward, Newtonian with Rayleigh pitot Cp_max and a Cp 0 shadow.

## Diamond wing (t/c 0.08) at midspan against 2D shock-expansion

RMS over alpha 0 to 12 deg:

| Mach | Method | Cp | cn | ca |
|---|---|---|---|---|
| 2 | Modified Newtonian | 0.1543 | 0.2573 | 0.0131 |
| 2 | Tangent wedge | 0.0011 | 0.0011 | 0.0001 |
| 2 | Tangent cone | 0.0900 | 0.1078 | 0.0054 |
| 2 | Shock-expansion | 0.0002 | 0.0002 | 0.0000 |
| 2 | Shock-expansion, cone at incidence | 0.0002 | 0.0002 | 0.0000 |
| 5 | Modified Newtonian | 0.0447 | 0.0732 | 0.0037 |
| 5 | Tangent wedge | 0.0002 | 0.0002 | 0.0000 |
| 5 | Tangent cone | 0.0251 | 0.0299 | 0.0015 |
| 5 | Shock-expansion | 0.0000 | 0.0000 | 0.0000 |
| 5 | Shock-expansion, cone at incidence | 0.0000 | 0.0000 | 0.0000 |

![Diamond Cp](exact_diamond_cp.png)
![Diamond forces](exact_diamond_forces.png)

## Cones at alpha 0 against Taylor-Maccoll (64-sided grids; exact at the faces' inclination)

Largest relative error, Mach 1.6 to 8:

| Half angle (deg) | Method | Cp |
|---|---|---|
| 10 | Modified Newtonian | 60.2% |
| 10 | Tangent wedge | 202.8% |
| 10 | Tangent cone | 0.0% |
| 10 | Shock-expansion | 0.1% |
| 10 | Shock-expansion, cone at incidence | 0.1% |
| 20 | Modified Newtonian | 50.3% |
| 20 | Tangent wedge | 112.9% |
| 20 | Tangent cone | 0.0% |
| 20 | Shock-expansion | 12.4% |
| 20 | Shock-expansion, cone at incidence | 12.4% |

Shock-expansion blends its start state to modified Newtonian toward the inclination where Newtonian pressure is sonic, so the 20 deg tip departs from the exact cone below Mach 2.4.

![Cones](exact_cones.png)

## Tangent ogives at alpha 0 against TR 1328 Figure 6

Cp RMS against the digitized points:

| Fineness | Mach | Modified Newtonian | Tangent wedge | Tangent cone | Shock-expansion | Shock-expansion, cone at incidence |
|---|---|---|---|---|---|---|
| 3 | 3 | 0.0452 | 0.0966 | 0.0150 | 0.0124 | 0.0124 |
| 3 | 4.24 | 0.0311 | 0.0616 | 0.0070 | 0.0073 | 0.0073 |
| 3 | 5.05 | 0.0269 | 0.0488 | 0.0023 | 0.0083 | 0.0083 |
| 5 | 3 | 0.0263 | 0.0603 | 0.0161 | 0.0104 | 0.0104 |
| 5 | 4.24 | 0.0178 | 0.0373 | 0.0083 | 0.0056 | 0.0056 |
| 5 | 5.05 | 0.0144 | 0.0288 | 0.0038 | 0.0085 | 0.0085 |

![Ogive pressure](tr1328_ogive_cp.png)

## Fineness-5 ogive-cylinders against TR 1328 Table I (dCN/dalpha per radian on base area, alpha 1 deg)

RMS against the measured slope over afterbody lengths 0 to 10 diameters:

| Mach | Modified Newtonian | Tangent wedge | Tangent cone | Shock-expansion | Shock-expansion, cone at incidence | TR 1328 first-order | TR 1328 second-order |
|---|---|---|---|---|---|---|---|
| 3 | 1.01 | 10.60 | 4.51 | 6.16 | 4.53 | 4.25 | 0.12 |
| 4.24 | 0.98 | 6.83 | 2.87 | 4.06 | 3.13 | 3.01 | 0.11 |
| 5.05 | 1.02 | 5.42 | 2.19 | 3.15 | 2.39 | 2.32 | 0.07 |
| 6.28 | 0.90 | 4.18 | 1.67 | 2.35 | 1.69 | 1.65 | 0.13 |

First-order methods have no pressure recovery, so their slope grows with afterbody length (TR 1328's own first-order column too). Shock-expansion differs from TR 1328's first-order method only at the tip: Tip Start Tangent Cone starts each meridian from the cone of its own inclination (total pressure varying around the tip), Cone at Incidence from Stone's yawed cone with uniform total pressure, as TR 1328 (eq. 17, 20). The latter reproduces TR 1328's first-order column within 0.4% on all 20 cases; the former is 9% (Mach 6.28) to 26% (Mach 3) higher.

![Ogive-cylinder slope](tr1328_ogive_cylinder_slope.png)

