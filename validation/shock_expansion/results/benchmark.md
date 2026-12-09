# Benchmark: x59_model.vsp3

10 surfaces (Canard (Wing), Fuselage (Fuselage), HStab (Wing), TStab (Wing), VStab (Wing), Wing (Wing)), 14304 cells. Warm, best of 5, 16 threads.

| step | time (ms) |
|---|---|
| OpenVSP grids (vspscript, once) | 2647 |
| grid geometry (once) | 11.2 |
| start tables, per Mach | 5.6 |
| trace, per flow direction | 8.9 |
| march, per Mach and direction | 1.47 |
| sweep of 798 conditions (19 Mach x 21 alpha x 2 beta; altitude is free) | 2011 |

Trace stops at Mach 2, alpha 4: tip 51.2%, ridge 45.5%, boundary 3.0%, stagnation 0.3%, unfinished 0.0%; cells past at least one compression corner 12.3%.
