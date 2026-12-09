# Shock-expansion on OpenVSP structured grids: analytic validation

## Diamond wing (t/c 0.08), midspan against 2D shock-expansion
| Mach | alpha | max abs dCp | cn | cn exact | ca | ca exact |
|---|---|---|---|---|---|---|
| 2 | 0 | 7.4e-09 | -0.00000 | -0.00000 | 0.01611 | 0.01611 |
| 2 | 4 | 6.8e-08 | 0.17918 | 0.17918 | 0.01630 | 0.01630 |
| 2 | 8 | 3.5e-08 | 0.36368 | 0.36368 | 0.01688 | 0.01688 |
| 3 | 0 | 4.2e-09 | 0.00000 | -0.00000 | 0.00991 | 0.00991 |
| 3 | 4 | 4.2e-08 | 0.11119 | 0.11119 | 0.01011 | 0.01011 |
| 3 | 8 | 2.3e-08 | 0.22665 | 0.22665 | 0.01069 | 0.01069 |
| 5 | 0 | 5.3e-09 | 0.00000 | 0.00000 | 0.00582 | 0.00582 |
| 5 | 4 | 5.1e-08 | 0.06807 | 0.06807 | 0.00614 | 0.00614 |
| 5 | 8 | 3.2e-08 | 0.14213 | 0.14213 | 0.00706 | 0.00706 |
| 8 | 0 | 5.9e-09 | 0.00000 | -0.00000 | 0.00374 | 0.00374 |
| 8 | 4 | 1.1e-07 | 0.04754 | 0.04754 | 0.00421 | 0.00421 |
| 8 | 8 | 1.2e-07 | 0.10303 | 0.10303 | 0.00550 | 0.00550 |

## Biconvex wing (t/c 0.06), midspan against 2D shock-expansion
Section shape: max |z - 2 t/c x (1 - x)| = 7.3e-07 c

| Mach | alpha | max abs dCp | cn | cn exact | ca | ca exact |
|---|---|---|---|---|---|---|
| 2 | 0 | 2.4e-05 | -0.00000 | 0.00000 | 0.01212 | 0.01212 |
| 2 | 4 | 5.4e-05 | 0.17965 | 0.17969 | 0.01226 | 0.01226 |
| 2 | 8 | 1.1e-04 | 0.36494 | 0.36504 | 0.01271 | 0.01271 |
| 3 | 0 | 1.8e-05 | -0.00000 | 0.00000 | 0.00746 | 0.00746 |
| 3 | 4 | 3.3e-05 | 0.11084 | 0.11085 | 0.00760 | 0.00760 |
| 3 | 8 | 6.3e-05 | 0.22604 | 0.22606 | 0.00802 | 0.00802 |
| 5 | 0 | 3.4e-05 | -0.00000 | -0.00000 | 0.00439 | 0.00439 |
| 5 | 4 | 9.0e-05 | 0.06672 | 0.06671 | 0.00462 | 0.00462 |
| 5 | 8 | 1.7e-04 | 0.13943 | 0.13941 | 0.00525 | 0.00525 |
| 8 | 0 | 6.4e-05 | 0.00000 | 0.00000 | 0.00283 | 0.00283 |
| 8 | 4 | 1.8e-04 | 0.04517 | 0.04516 | 0.00315 | 0.00315 |
| 8 | 8 | 3.3e-04 | 0.09846 | 0.09843 | 0.00402 | 0.00401 |

## Cone (15 deg) against Taylor-Maccoll at the faces' inclination (14.983 deg, 64 sides)
| Mach | Cp exact | Cp min | Cp max | Cp exact at 15 deg | starts at the tip |
|---|---|---|---|---|---|
| 2 | 0.20187 | 0.20173 | 0.20204 | 0.20225 | 100% |
| 3 | 0.17277 | 0.17265 | 0.17288 | 0.17311 | 100% |
| 5 | 0.15391 | 0.15380 | 0.15402 | 0.15424 | 100% |
| 8 | 0.14583 | 0.14572 | 0.14595 | 0.14614 | 100% |

## Cone-cylinder-flare against shock-expansion (cone, Prandtl-Meyer around the shoulder, oblique shock at the flare; faces' inclination)
| Mach | cone | exact | cylinder | exact | flare | exact | max abs dCp |
|---|---|---|---|---|---|---|---|
| 2 | 0.20190 | 0.20187 | -0.11569 | -0.11571 | 0.20180 | 0.20176 | 1.7e-04 |
| 3 | 0.17279 | 0.17277 | -0.05034 | -0.05034 | 0.16794 | 0.16792 | 1.2e-04 |
| 5 | 0.15393 | 0.15391 | -0.01760 | -0.01760 | 0.14021 | 0.14019 | 1.1e-04 |
| 8 | 0.14585 | 0.14583 | -0.00579 | -0.00579 | 0.11829 | 0.11827 | 1.2e-04 |

## Surface streamlines against the exact ODE
Largest distance of each traced path from the exact streamline through its first point, in median cell edges (median and worst over the sampled cells; cone paths up to 0.02 m from the apex).

| surface | grid | cells | median | worst | trace time (s) |
|---|---|---|---|---|---|
| cone 15 deg, alpha 10, beta 5 | 24 x 32 | 800 | 0.028 | 0.089 | 0.0011 |
| cone 15 deg, alpha 10, beta 5 | 48 x 64 | 3136 | 0.014 | 0.085 | 0.0019 |
| ellipsoid 0.5:0.15:0.25, alpha 10, beta 5 | 33 x 33 | 2048 | 0.143 | 0.996 | 0.0015 |
|  windward start points to the stagnation point | | 1991 | 0.154 | 0.486 | |
| ellipsoid 0.5:0.15:0.25, alpha 10, beta 5 | 65 x 65 | 8192 | 0.088 | 0.454 | 0.0054 |
|  windward start points to the stagnation point | | 8089 | 0.299 | 0.506 | |

Worst |dCp| per case: diamond 1.2e-07, biconvex 3.3e-04, cone 1.7e-04, cone-cylinder-flare 1.7e-04
