"""OpenVSP model fitting without nTop or OpenVSP: Slice Body's contour axes and wings on tilted span axes."""
from __future__ import annotations

import numpy as np
import pytest

from vsp_ntop import fit as F
from vsp_ntop.run_model import contours, slicer_basis

# Slice Body's in-plane axes (u, v) for these slicing directions, measured in nTop 6.3.3 (cubes cut through the
# origin with a frame of (x X n, x) or arbitrary in-plane axes: nTop ignores them).
MEASURED = [
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    ((0, 0.866, 0.5), (0, -0.5, 0.866), (1, 0, 0)), ((0, -0.866, 0.5), (1, 0, 0), (0, 0.5, 0.866)),
    ((0, -0.866, -0.5), (1, 0, 0), (0, -0.5, 0.866)), ((0, 0.866, -0.5), (0, 0.5, 0.866), (1, 0, 0)),
    ((0, 0.5, 0.866), (1, 0, 0), (0, 0.866, -0.5)), ((0, 0.5, -0.866), (0, 0.866, 0.5), (1, 0, 0)),
    ((0.9, 0.3, 0.316), (-0.283, 0.954, -0.099), (-0.331, 0, 0.944)),
    ((-0.8, 0.4, 0.447), (0.488, 0, 0.873), (0.349, 0.916, -0.195)),
    ((0.3, 0.9, 0.3), (0, -0.316, 0.949), (0.953, -0.286, -0.095)),
    ((0.2, -0.5, 0.84), (0.98, 0.103, -0.172), (0, 0.859, 0.511)),
    ((0.5, -0.7, 0.2), (0.824, 0.544, -0.156), (0, 0.275, 0.962)),
    ((-0.6, 0.2, -0.7), (0, 0.962, 0.275), (0.772, 0.175, -0.612)),
    ((0, 1, 1), (0, -0.707, 0.707), (1, 0, 0)), ((0, -1, 1), (1, 0, 0), (0, 0.707, 0.707)),
    ((1, 1, 1), (-0.408, 0.816, -0.408), (-0.707, 0, 0.707)), ((1, 0, -1), (0, 1, 0), (0.707, 0, 0.707)),
]


@pytest.mark.parametrize("n, u, v", MEASURED)
def test_slicer_basis_measured(n, u, v):
    n = np.array(n, float) / np.linalg.norm(n)
    bu, bv = slicer_basis(n)
    assert np.allclose(bu, u, atol=2e-3) and np.allclose(bv, v, atol=2e-3)


def _write_cli(path, layers):
    """ASCII CLI as nTop writes it: units of 1e-3 mm, closed polylines."""
    lines = ["$$HEADERSTART", "$$ASCII", "$$UNITS/.001", "$$HEADEREND", "$$GEOMETRYSTART"]
    for z, loop in layers:
        q = np.rint(np.vstack([loop, loop[:1]]) * 1e6).astype(int)
        lines += [f"$$LAYER/{z * 1e6:.0f}", f"$$POLYLINE/1,1,{len(q)}," + ",".join(map(str, q.ravel()))]
    open(path, "w").write("\n".join(lines + ["$$GEOMETRYEND"]) + "\n")


@pytest.mark.parametrize("span", [(0, 1, 0), (0, -1, 0), (0, 0, -1), (0, 0.866, 0.5), (0, -0.866, 0.5),
                                  (0, -0.866, -0.5), (0, 0.5, 0.866), (0, -0.5, -0.866), (0, 1, 1), (0, -1, 1)])
def test_tilted_fin(tmp_path, span):
    """A swept NACA 0010 fin along ``span``, sliced as nTop would: chord along +x, no twist, the leading edge where
    it was put."""
    s = np.array(span, float) / np.linalg.norm(span)
    frame = F.wing_frame((0.3, -0.02, 0.05), s)
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 1000)))
    t = 0.5 * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    t[-1] = 0.0
    section = np.vstack([np.column_stack([x, t]), np.column_stack([x, -t])[-2:0:-1]])  # (x/c, thickness/c)
    zs = np.linspace(0.05, 0.25, 11)
    bu, bv = slicer_basis(s)
    layers = []
    for z in zs:
        chord, le = 0.1 - 0.2 * (z - 0.05), 0.4 * z
        world = (frame.origin + z * s + np.outer(le + chord * section[:, 0], [1, 0, 0])
                 + np.outer(chord * section[:, 1], frame.ex))
        layers.append((z, (world - frame.origin) @ np.column_stack([bu, bv])))
    path = tmp_path / "fin.cli"
    _write_cli(path, layers)
    f = F.fit_wing(contours({"file": str(path), "name": "fin"}, frame), frame)
    for st in f.stations:
        assert abs(st.twist) < 0.05
        assert st.chord == pytest.approx(0.1 - 0.2 * (st.z - 0.05), rel=2e-3)
        assert frame.point(st.le[0], st.le[1], st.z)[0] == pytest.approx(0.3 + 0.4 * st.z, abs=2e-4)


@pytest.mark.parametrize("corners, te_thick", [([(-5, -50), (5, -50), (5, 50), (-5, 50)], 0.1),
                                              ([(-0.25, -50), (0.25, -50), (0.25, 50), (-0.25, 50)], 0.005),
                                              ([(0, -50), (1, 0), (0, 50), (-1, 0)], 0.0)])
@pytest.mark.parametrize("twist", [0.0, 4.0])
def test_polygon_section(corners, te_thick, twist):
    """Box and diamond sections arrive as their corners only: the chord runs between the middles of a box's flat
    ends, and the twist is the section's."""
    a = np.radians(twist)
    loop = np.array(corners, float) * 1e-3 @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    le, chord, tw, upper, lower, thick, te = F._airfoil(loop, 41)
    assert chord == pytest.approx(0.1, rel=2e-3)
    assert tw == pytest.approx(twist, abs=1e-3)
    assert te == pytest.approx(te_thick, abs=1e-4)
    assert np.allclose(le, np.array([0, -0.05]) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]),
                       atol=1e-6)
