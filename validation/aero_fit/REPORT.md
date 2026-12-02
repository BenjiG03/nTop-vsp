# Aero Fit on synthetic data

Four finned bodies (cone nose, 20 mm tube, four plate fins). A, B, C train, D is held out. Methods: Body_Cone (tangent cone on the fuselage), Body_Slender (Body Lift), Fin_Wedge, Fin_Newtonian, Base (Fleeman). Reference tables: the truth recipe below on its own grid (Mach 1.5 to 5, alpha -2 to 16), plus 0.03 sin(2 alpha) in CL that no method has, plus 0.5% noise; Cm about the nose tip. The fit runs on Mach 2, 3, 4.5 and alpha 0 to 15 (the reference is interpolated there): basis 1, alpha, Mach, offsets, forward stepwise, leave one configuration out.

`sh build/py.sh validation/aero_fit/study.py` (3 min). Notebook: `examples/Aero Fit.ntop`. Charts: `charts/`.

| Coefficient | Truth | Recipe | CV RMS | Sum-of-methods RMS |
|---|---|---|---|---|
| CL | 0.7 Fin_Wedge, 0.06 Fin_Wedge x Mach, 1.1 Body_Slender, 0.25 Body_Cone | -0.0909 Body_Cone, 0.135 Body_Cone x Mach, 0.259 Body_Slender, 0.0151 Body_Slender x alpha, -0.0471 Body_Slender x Mach, 0.957 Fin_Wedge, -0.0346 Fin_Wedge x alpha, 0.104 Fin_Wedge x Mach, 0.0357 Fin_Newtonian x alpha, 0.0852 Fin_Newtonian x Mach, -2.29 Base x alpha, -0.0022 offset, -0.000158 offset x Mach | 0.0109 | 1.07 |
| CD | 1 Fin_Wedge, 0.95 Body_Cone, 0.9 Base, 0.12 offset | 0.929 Body_Cone, 0.00791 Body_Cone x Mach, 1.01 Fin_Wedge, 1.1 Base, 0.0882 offset, 0.00346 offset x Mach | 0.00555 | 0.648 |
| Cm | 0.7 Fin_Wedge, 0.06 Fin_Wedge x Mach, 1.1 Body_Slender, 0.25 Body_Cone | 0.0203 Body_Cone x alpha, 1.14 Body_Slender, -0.0247 Body_Slender x Mach, 0.763 Fin_Wedge, 5.13e-05 Fin_Wedge x alpha, 0.306 Fin_Newtonian, 0.0361 Fin_Newtonian x Mach | 0.00728 | 0.437 |

Held-out D (truth without noise, Mach 2 to 4.5, alpha 0 to 15): RMS error

| Coefficient | Recipe | Sum of methods | Best method alone |
|---|---|---|---|
| CL | 0.0197 | 1.06 | 0.658 |
| CD | 0.00379 | 0.677 | 0.562 |
| Cm | 0.0112 | 0.446 | 0.648 |

The predictions are recovered, not always the terms: where terms are collinear the data cannot tell them apart. Fleeman's supersonic base CD is 0.25/M on a base area equal to Sref, so Base x Mach is a constant, interchangeable with the CD offset; the tangent cone's and slender body's CL are nearly proportional on these bodies, and the unmodelled lift lands on them (Body_Slender x alpha). Cm, where the methods differ in centre of pressure, comes back close to the truth. Read weights as a recipe, not as physics, unless the terms are independent (`<case>.ntvsp.log` notes collinearity for least squares).
