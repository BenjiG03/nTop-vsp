# Aero Fit on synthetic data

Four finned bodies (cone nose, 20 mm tube, four plate fins). A, B, C train, D is held out. Methods: Body_Cone (tangent cone on the fuselage), Body_Slender (Body Lift), Fin_Wedge, Fin_Newtonian, Base (Fleeman). Reference tables: the truth recipe below on its own grid (Mach 1.5 to 5, alpha -2 to 16), plus 0.03 sin(2 alpha) in CL that no method has, plus 0.5% noise; Cm about the nose tip. The fit runs on Mach 2, 3, 4.5 and alpha 0 to 15 (the reference is interpolated there): basis 1, alpha, Mach, offsets, forward stepwise, leave one configuration out.

`sh build/py.sh validation/aero_fit/study.py` (3 min). Notebook: `examples/Aero Fit.ntop`. Charts: `charts/`.

| Coefficient | Truth | Recipe | CV RMS | Sum-of-methods RMS |
|---|---|---|---|---|
| CL | 0.7 Fin_Wedge, 0.06 Fin_Wedge x Mach, 1.1 Body_Slender, 0.25 Body_Cone | 0.329 Body_Cone, 0.0662 Body_Cone x Mach, 0.174 Body_Slender, 0.0343 Body_Slender x alpha, -0.0313 Body_Slender x Mach, 0.559 Fin_Wedge, 0.143 Fin_Wedge x Mach, 0.229 Base x alpha | 0.0107 | 1.11 |
| CD | 1 Fin_Wedge, 0.95 Body_Cone, 0.9 Base, 0.12 offset | 0.922 Body_Cone, 0.0155 Body_Slender x Mach, 1.04 Fin_Wedge, -0.00731 Fin_Wedge x Mach, 1.09 Base, 0.285 Base x Mach, 0.00853 offset x Mach | 0.00568 | 0.748 |
| Cm | 0.7 Fin_Wedge, 0.06 Fin_Wedge x Mach, 1.1 Body_Slender, 0.25 Body_Cone | 0.308 Body_Cone, -0.0221 Body_Cone x Mach, 1.13 Body_Slender, 0.715 Fin_Wedge, -0.000309 Fin_Wedge x alpha, 0.0607 Fin_Wedge x Mach, 0.00343 offset | 0.00672 | 0.552 |

Held-out D (truth without noise, Mach 2 to 4.5, alpha 0 to 15): RMS error

| Coefficient | Recipe | Sum of methods | Best method alone |
|---|---|---|---|
| CL | 0.0189 | 1.1 | 0.695 |
| CD | 0.00432 | 0.791 | 0.571 |
| Cm | 0.0123 | 0.552 | 0.762 |

The predictions are recovered, not always the terms: where terms are collinear the data cannot tell them apart. Fleeman's supersonic base CD is 0.25/M on a base area equal to Sref, so Base x Mach is a constant, interchangeable with the CD offset; the tangent cone's and slender body's CL are nearly proportional on these bodies, and the unmodelled lift lands on them (Body_Slender x alpha). Cm, where the methods differ in centre of pressure, comes back close to the truth. Read weights as a recipe, not as physics, unless the terms are independent (`<case>.ntvsp.log` notes collinearity for least squares).
