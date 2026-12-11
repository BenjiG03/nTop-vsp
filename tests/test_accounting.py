"""Force Accounting in the face-summing solvers, on a cylinder with one fin extended into it (OpenVSP, scripted here;
the accounting files written as OpenVSP Model writes them)."""
from __future__ import annotations

import os
import subprocess

import numpy as np
import pandas as pd
import pytest

from conftest import VSP
from vsp_ntop import accounting as AC
from vsp_ntop import run_local_inclination as rli
from vsp_ntop import run_shock_expansion as rse
from vsp_ntop import shock_expansion as se
from vsp_ntop.common import Settings

R, LENGTH, X_FIN = 0.02, 0.3, 0.2  # body radius, length, fin root leading edge (m)
SPAN, CHORD, TIP, EXT = 0.05, 0.06, 0.03, 0.012  # exposed span, root and tip chords, extension into the body
REF = (0.01, 0.1, 0.1, (0.15, 0.0, 0.0))
EXTENSION_SIDES = EXT * (2 * CHORD + (TIP - CHORD) * EXT / (SPAN + EXT))  # both sides of the buried taper
CONDS = pd.DataFrame({"Mach": [3.0, 3.0, 5.0], "AoA": [0.0, 6.0, 6.0], "Beta": [0.0, 0.0, 2.0]})
AXES = rli.frame([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])


def script(path):
    """A cone-cylinder Fuselage along x and a diamond-section Wing along +y, its root EXT inside the body."""
    span = SPAN + EXT
    return "\n".join([
        "void main()", "{",
        '    string f = AddGeom( "FUSELAGE", "" );', '    SetGeomName( f, "Body" );',
        f'    SetParmVal( f, "Length", "Design", {LENGTH} );', "    string fs = GetXSecSurf( f, 0 );",
        "    while ( GetNumXSec( fs ) > 3 ) { CutXSec( f, 1 ); }",
        "    ChangeXSecShape( fs, 0, XS_POINT );", "    ChangeXSecShape( fs, 1, XS_CIRCLE );", "    ChangeXSecShape( fs, 2, XS_CIRCLE );",
        '    SetParmVal( GetXSecParm( GetXSec( fs, 1 ), "XLocPercent" ), 0.25 );',
        *(f'    SetParmVal( GetXSecParm( GetXSec( fs, {i} ), "Circle_Diameter" ), {2 * R} );' for i in (1, 2)),
        "    for ( int i = 1; i < 3; i++ ) { string x = GetXSec( fs, i ); SetParmVal( GetXSecParm( x, \"AllSym\" ), 1 );",
        *(f'      SetParmVal( GetXSecParm( x, "Top{s}AngleSet" ), 1 ); SetParmVal( GetXSecParm( x, "Top{s}Angle" ), 0.0 );'
          for s in "LR"), "    }",
        '    SetParmVal( f, "CapUMaxOption", "EndCap", 1 );', '    SetParmVal( f, "Tess_W", "Shape", 33 );',
        '    string w = AddGeom( "WING", "" );', '    SetGeomName( w, "Fin" );',
        '    SetParmVal( w, "Sym_Planar_Flag", "Sym", 0 );',
        f'    SetParmVal( w, "X_Rel_Location", "XForm", {X_FIN} );',
        f'    SetParmVal( w, "Y_Rel_Location", "XForm", {R - EXT} );',
        "    SetDriverGroup( w, 1, SPAN_WSECT_DRIVER, ROOTC_WSECT_DRIVER, TIPC_WSECT_DRIVER );",
        f'    SetParmVal( w, "Root_Chord", "XSec_1", {CHORD} );', f'    SetParmVal( w, "Tip_Chord", "XSec_1", {TIP} );',
        f'    SetParmVal( w, "Span", "XSec_1", {span} );', '    SetParmVal( w, "Sweep", "XSec_1", 0.0 );',
        '    SetParmVal( w, "SectTess_U", "XSec_1", 12 );', '    SetParmVal( w, "Tess_W", "Shape", 25 );',
        "    Update();", "    string ws = GetXSecSurf( w, 0 );",
        "    for ( int i = 0; i < 2; i++ ) { ChangeXSecShape( ws, i, XS_WEDGE ); "
        'SetParmVal( GetXSecParm( GetXSec( ws, i ), "ThickChord" ), 0.06 ); }',
        "    Update();", f'    WriteVSPFile( "{path}", SET_ALL );', '    Print( "NTVSP_OK" );', "}", ""])


def accounting_files(model, accounting, extended=EXT):
    """OpenVSP Model's .ntvsp.wings.csv and .ntvsp.carryover.csv for the fin."""
    stem = model[:-5]
    s, n = (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    pd.DataFrame([{"Name": "Fin", "Accounting": accounting, "Extended": extended, "Symmetry": "none", "Root_Span": R,
                   **dict(zip(("Sx", "Sy", "Sz"), s)), **dict(zip(("Nx", "Ny", "Nz"), n)),
                   "Qx": X_FIN, "Qy": R - EXT, "Qz": 0.0}]).to_csv(stem + ".ntvsp.wings.csv", index=False)
    rows = [] if accounting != "carryover" else [{
        "Name": "Fin", "Copy": 1, "Body": "Body", **dict(zip(("Sx", "Sy", "Sz"), s)), **dict(zip(("Nx", "Ny", "Nz"), n)),
        "Qx": X_FIN, "Qy": R, "Qz": 0.0, "Root": R, "Semispan": R + SPAN, "Root_Chord": CHORD, "Tip_Chord": TIP,
        "LE_Slope": 1000.0, "Planform": 0.5 * (CHORD + TIP) * SPAN,
        "Body_Width": 2 * R, "Body_Length": LENGTH - X_FIN}]
    pd.DataFrame(rows, columns=["Name", "Copy", "Body", "Sx", "Sy", "Sz", "Nx", "Ny", "Nz", "Qx", "Qy", "Qz", "Root",
                                "Semispan", "Root_Chord", "Tip_Chord", "LE_Slope", "Planform", "Body_Width",
                                "Body_Length"]).to_csv(stem + ".ntvsp.carryover.csv", index=False)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    folder = tmp_path_factory.mktemp("accounting")
    path = str(folder / "finned.vsp3").replace("\\", "/")
    with open(folder / "finned.vspscript", "w") as f:
        f.write(script(path))
    subprocess.run([os.path.join(VSP, "vspscript.exe"), "-script", "finned.vspscript"], cwd=folder,
                   capture_output=True, timeout=300)
    assert os.path.isfile(path), "OpenVSP wrote no model"
    return path


def se_faces(model, accounting, tmp_path, extended=EXT):
    accounting_files(model, accounting, extended)
    s = Settings.__new__(Settings)
    s.path, s.raw = "", {"model": model, "vsp_dir": VSP}
    return rse.model_faces(s, str(tmp_path / accounting), "all", lambda *_: None)


def fin_area(faces, owner):
    return np.linalg.norm(faces[2][owner == "Fin"], axis=1).sum()


def test_shock_expansion_whole_wing_counts_the_extension(model, tmp_path):
    """Whole Wing adds the buried extension's two sides (not its root cap) to the exposed fin; Exposed Strip is what
    CompGeom leaves; the body is the same in both."""
    g, exposed, owner_e = se_faces(model, "exposed", tmp_path)
    _, whole, owner_w = se_faces(model, "whole", tmp_path)
    added = fin_area(whole, owner_w) - fin_area(exposed, owner_e)
    assert added == pytest.approx(EXTENSION_SIDES, rel=0.02)
    body = lambda f, o: np.linalg.norm(f[2][o == "Body"], axis=1).sum()  # noqa: E731
    assert body(whole, owner_w) == pytest.approx(body(exposed, owner_e), rel=1e-12)
    lift = [se.coefficients(g, CONDS, AXES, REF, faces=f)[1, 2] for f in (exposed, whole)]
    assert lift[1] > lift[0] > 0.0


def test_whole_wing_without_an_extension_is_the_whole_surface(model, tmp_path):
    """Whole Wing with no Extension recorded still counts the wing's whole surface, inside the body too; its root
    cap, then not an extension's, stays."""
    _, exposed, owner_e = se_faces(model, "exposed", tmp_path)
    _, whole, owner_w = se_faces(model, "whole", tmp_path, extended=0.0)
    cap = 0.5 * 0.06 * CHORD * CHORD  # the wedge section's area
    assert fin_area(whole, owner_w) - fin_area(exposed, owner_e) == pytest.approx(EXTENSION_SIDES + cap, rel=0.02)


@pytest.mark.parametrize("solver", ["shock_expansion", "local_inclination"])
def test_carryover_adds_kbw_times_the_fin_normal_force(model, tmp_path, solver):
    """Exposed Strip + Carry-over: the exposed sums plus K_B(W) times the fin's own normal force, along its normal, at
    TR 1307's centre of the carried load."""
    g, faces, owner = se_faces(model, "carryover", tmp_path)
    fins = AC.read_carryover(model)
    carry = AC.Carry(fins, owner, faces[1], faces[2])
    on_fin = owner == "Fin"
    if solver == "shock_expansion":
        def run(c=None, mask=None):
            f = faces if mask is None else tuple(x[mask] for x in faces)
            return se.coefficients(g, CONDS, AXES, REF, faces=f, carry=c)
    else:
        normals = faces[2] / np.linalg.norm(faces[2], axis=1)[:, None]

        def run(c=None, mask=None):
            m = np.ones(len(owner), bool) if mask is None else mask
            out = rli.coefficients(faces[1][m], faces[2][m], normals[m], None, CONDS, "modified", AXES, REF,
                                   method="tangent_wedge", carry=c)
            return out[["CA", "CY", "CN", "Cl", "Cm", "Cn"]].to_numpy()
    plain, with_carry, fin = run(), run(carry), run(mask=on_fin)
    for q, mach in enumerate(CONDS["Mach"]):
        k, at, _ = AC.carry_load(fins[0], mach)
        d_cn = k * fin[q, 2]  # the fin lies in the body's x-y plane: its normal force is CN
        assert with_carry[q, 2] - plain[q, 2] == pytest.approx(d_cn, abs=1e-12)
        arm = at - REF[3]  # the moments of that force (body axes = model axes here), all over Sref cref
        assert with_carry[q, 3] - plain[q, 3] == pytest.approx(arm[1] * d_cn / REF[2], abs=1e-12)
        assert with_carry[q, 4] - plain[q, 4] == pytest.approx(-arm[0] * d_cn / REF[2], abs=1e-12)
        np.testing.assert_allclose(with_carry[q, [0, 1, 5]], plain[q, [0, 1, 5]], atol=1e-12)
    assert fin[1, 2] > 0.0 and 0.0 < AC.carry_load(fins[0], 3.0)[0] < 1.0


def test_local_inclination_whole_wing_faces(model, tmp_path):
    """The faces step: Whole Wing keeps the fin's own surface, flags the faces inside the body and leaves out the
    extended root's cap."""
    out = {}
    for accounting in ("exposed", "whole"):
        accounting_files(model, accounting)
        base = str(tmp_path / f"li_{accounting}")
        rli.model_faces(model, "all", VSP, base)
        c, s, _ = rli.faces(base + ".ntvsp.mesh.stl")
        parts = np.loadtxt(base + ".ntvsp.mesh_parts.csv", dtype=int, ndmin=2)
        names = np.array(rli.read_part_names(base))[parts[:, 0]]
        area = np.linalg.norm(s, axis=1) * 1e-6
        out[accounting] = area[names == "Fin"].sum(), area[parts[:, 1] == 1].sum(), c[parts[:, 1] == 1] * 1e-3
        assert open(base + ".ntvsp.mesh_scope.txt").read().splitlines() == ["all", os.path.abspath(model)]
    (exposed, none_buried, _), (whole, buried, points) = out["exposed"], out["whole"]
    assert none_buried == 0.0
    assert whole - exposed == pytest.approx(EXTENSION_SIDES, rel=0.02)
    assert 0.8 * EXTENSION_SIDES < buried <= whole - exposed  # by centroid: the row across the surface is split
    assert np.all(points[:, 1] < R)
