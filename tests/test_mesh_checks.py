"""Checks of the mesh driver that need no nTop."""
from __future__ import annotations

import numpy as np
import pytest

from vsp_ntop.common import DriverError
from vsp_ntop.run_local_inclination import component_of, mesh_faces, read_stl, select_faces, unit_normals, write_stl


def _cube_faces():
    """Vector areas of the six faces of a unit cube, centred at the origin (outward)."""
    return np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)


def test_matching_body_normals_pass():
    s = _cube_faces()
    n = unit_normals(s * 3.0, s, lambda msg: None)  # gradients of any length
    assert np.allclose(n, s)


def test_body_normals_not_matching_the_mesh_are_refused():
    """The Body evaluated somewhere else than the Mesh (wrong units, moved body): all normals point one way."""
    s = _cube_faces()
    gradients = np.tile([1.0, 0.2, 0.1], (6, 1))
    with pytest.raises(DriverError, match="do not match the faces"):
        unit_normals(gradients, s, lambda msg: None)


def test_no_body_takes_the_face_normals():
    s = _cube_faces() * 2.0
    assert np.allclose(unit_normals(None, s, lambda msg: None), s / 2.0)


def _cube(centre):
    """Vertices (8, 3) and outward triangles (12, 3) of a unit cube."""
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) - 0.5 + centre
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def _model(inward=False):
    """A fuselage cube (Pod) and a wing of two cubes (Fin and its mirror copy), tagged as OpenVSP's CompGeom does."""
    parts = [_cube((0, 0, 0)), _cube((5, 2, 0)), _cube((5, -2, 0))]
    xyz = np.vstack([v for v, _ in parts])
    tris = np.vstack([t + 8 * i for i, (_, t) in enumerate(parts)])
    if inward:
        tris = tris[:, ::-1]
    return xyz, tris, np.repeat([1, 2, 3], 12), {1: "Pod_S_Surf0", 2: "Fin_S_Surf0", 3: "Fin_S_Surf1"}


@pytest.mark.parametrize("inward", [False, True])
@pytest.mark.parametrize("components, kept, n", [("wings", ["Fin"], 24), ("bodies", ["Pod"], 12),
                                                 ("all", ["Fin", "Pod"], 36)])
def test_model_faces_by_component(inward, components, kept, n):
    xyz, tris, tags, names = _model(inward)
    tri, part, names_kept = select_faces(xyz, tris, tags, names, {"Pod": "Fuselage", "Fin": "Wing"}, components)
    assert names_kept == kept and len(tri) == n
    assert [names_kept[p] for p in part] == ["Pod" if t == 1 else "Fin" for t in tags if (t == 1) == (kept != ["Fin"])
                                             or components == "all"]
    vec = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    c = tri.mean(axis=1)
    centres = np.array([(0, 0, 0), (5, 2, 0), (5, -2, 0)], float)
    outward = c - centres[np.argmin(np.linalg.norm(c[:, None] - centres, axis=2), axis=1)]
    assert ((vec * outward).sum(axis=1) > 0).all()


def test_model_without_wings_is_refused():
    xyz, tris, tags, names = _model()
    with pytest.raises(DriverError, match="no wings"):
        select_faces(xyz, tris, tags, names, {"Pod": "Fuselage", "Fin": "Fuselage"}, "wings")


def test_tag_names_take_the_longest_component_name():
    kinds = {"Fin": "Wing", "Fin_Big": "Fuselage"}
    assert component_of("Fin_Big_S_Surf1", kinds) == "Fin_Big"
    assert component_of("Fin_S_Surf0", kinds) == "Fin"
    with pytest.raises(DriverError):
        component_of("Nose_S_Surf0", kinds)


def test_stl_round_trip(tmp_path):
    xyz, tris, _, _ = _model()
    write_stl(tmp_path / "m.stl", xyz[tris])
    assert np.allclose(read_stl(str(tmp_path / "m.stl")), xyz[tris])


def test_mesh_faces_lists_an_exported_mesh(tmp_path):
    """Local Inclination on Mesh's faces step: nTop's STL (mm) gives one part, Mesh, and its non-degenerate faces."""
    xyz, tris, _, _ = _model()
    tri = np.concatenate([xyz[tris], xyz[tris][:1, [0, 0, 1]]])  # plus one degenerate face
    base = str(tmp_path / "case")
    write_stl(base + ".ntvsp.mesh.stl", tri)
    assert mesh_faces(base) == len(tris)
    assert open(base + ".ntvsp.mesh_part_names.txt").read() == "Mesh\n"
    assert open(base + ".ntvsp.mesh_scope.txt").read() == "mesh\n\n"
    assert np.loadtxt(base + ".ntvsp.mesh_parts.csv", ndmin=2).tolist() == [[0, 0]] * len(tris)
    faces = np.loadtxt(base + ".ntvsp.mesh_faces.csv", delimiter=",", ndmin=2)
    assert np.allclose(faces[:, :3], xyz[tris].mean(axis=1), atol=1e-4)
