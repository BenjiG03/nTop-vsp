"""The E2E cases, shared by the tests and the local notebook generator."""
import numpy as np

MACHS = (3.0, 8.0)
ALPHAS = (0.0, 10.0, 30.0)
SREF = 0.01  # m^2, the plate's planform
CREF = 0.1  # m
SPHERE_R = 0.05  # m
PLATE = (0.1, 0.1, 0.002)  # m: chord (x), span (y), thickness (z)
CONE_HALF_ANGLE = 15.0  # deg
CONE_LENGTH = 0.1  # m
MODEL_CONE_TIP_MM = (0.0, 0.0, 300.0)  # the OpenVSP model's cone, clear of the plate
MODEL = "model.vsp3"  # the plate (a Wing) and that cone (a Fuselage), written by conftest.py
SPHERE_MODEL = "sphere.vsp3"  # the sphere (an Ellipsoid)
DIAMOND_MODEL = "diamond.vsp3"  # a diamond-section Wing: chord (x, LE at 0), span (y from 0), t/c
DIAMOND = (0.1, 0.1, 0.08)
DIAMOND_EXACT = ((3.0, 0.0), (8.0, 0.0), (8.0, 10.0))  # (Mach, alpha) below the start states' Newtonian blend
# the OpenVSP model of each body: (file, Components index (all, wings, bodies), Body given (else face normals))
ON_MODEL = {"sphere": (SPHERE_MODEL, 0, True), "plate": (MODEL, 1, False), "cone": (MODEL, 2, True),
            "diamond": (DIAMOND_MODEL, 0, False)}
FACTOR_CASE, CP_MAX_FACTOR = "mesh_sphere_factor", 0.8  # the one case given a Cp Max Factor
MESH_TOLERANCE = 0.002  # m, Mesh from Implicit Body for Local Inclination on Mesh
CP_TABLE = "sphere_cfd.csv"  # Cp Fit's reference: CP_WEIGHTS[0] x modified Newtonian + CP_WEIGHTS[1]
CP_WEIGHTS = (0.9, 0.03)
SPHERE_LOADS = ("sphere_loads.csv", 0.9)  # Cp Max Calibration on loads: CD = factor x Newtonian's, columns Mach, AoA, CD
SPHERE_EXTENT = (("Model.X_Min", -SPHERE_R), ("Model.Length", 2 * SPHERE_R))  # Cp Max Calibration's x/L frame (m)
CP_ALIASES = ("Mach = M; AoA = alpha", "x = x_mm; y = y_mm; z = z_mm; Cp = cp")
DEG = np.radians(1.0)

# (case name, block kind, body, Stagnation Pressure index, extra choice inputs: name -> index). Kinds: si (Modified
# Newtonian on the implicit), mesh (Local Inclination on Model), on_mesh (Local Inclination on Mesh), visc (body: the
# case whose exported pressures it takes), se
CASES = (
    ("si_sphere_classical", "si", "sphere", 1, {}),
    ("mesh_sphere_modified", "mesh", "sphere", 0, {}),
    ("on_mesh_sphere_modified", "on_mesh", "sphere", 0, {}),
    ("mesh_sphere_export", "mesh", "sphere", 0, {"Export Pressures": 1}),
    ("mesh_sphere_factor", "mesh", "sphere", 1, {}),
    ("mesh_plate_classical", "mesh", "plate", 1, {}),
    ("tw_plate", "mesh", "plate", 0, {"Method": 1}),
    ("tw_cone", "mesh", "cone", 0, {"Method": 2}),
    ("mesh_plate_export", "mesh", "plate", 0, {"Export Pressures": 1}),
    ("se_diamond", "se", "diamond", 0, {"Export Pressures": 1}),
    ("se_cone", "se", "cone", 0, {"Export Pressures": 1}),
    ("visc_plate_laminar", "visc", "mesh_plate_export", 0, {"Boundary Layer": 1}),
    ("visc_plate_turbulent", "visc", "mesh_plate_export", 0, {"Boundary Layer": 0}),
    ("visc_cone_wall", "visc", "se_cone", 0, {"Boundary Layer": 2, "Wall": 1}),
    ("se_cone_yawed", "se", "cone", 0, {"Tip Start": 1}),
)
WALL_T = 300.0  # K, the default Wall Temperature
TRANSITION_RE = 5e5  # the default Transition Reynolds Number
PLOT_DATABASE, CENTER_DATABASE = "db_tw_plate", "db_tw_cone"
READ_CASE = ("mesh_sphere_export", 2)
READ_ROWS = (0, 1, 2)
FAKE_JUMP = ((0.0, 0.0, 0.0, 0.0), (0.01, 0.0, 0.0, 0.1), (0.0, 0.02, 0.0, -0.05))  # x, y, z (m), Delta Cp
REFERENCE_PRESSURE = 1000.0  # Pa
FIELD_CASE = 2  # Mach 3, alpha 10
FIELD_POINTS_MM = ((-50.0, 0.0, 0.0), (0.0, 0.0, -50.0), (0.0, 0.0, 50.0), (0.0, -50.0, 0.0))

# Aero Fit on the plate: a synthetic reference (body axes, its own column names) mixing the tangent wedge and
# Newtonian normal forces, on a grid holding every flight condition
FIT_TABLE = "plate_cfd.csv"
FIT_WEIGHTS = {"Wedge": 0.9, "Newtonian": 0.1}
FIT_GRID = ((3.0, 5.0, 8.0, 10.0), tuple(range(0, 35, 5)))  # attached shocks only
FIT_ALIASES = ("Mach = M", "AoA = alpha_rad * 57.29577951308232", "CA = Axial; CN = Normal")
BASE_AREA = 2e-4  # m^2
BASE_CENTER_MM = (100.0, 0.0, -1.0)
# External Force: examples/external_force_template.py, copied to the run folder as INLET_TOOL
INLET_TOOL = "inlet_tool.py"
INLET_PARAMS = (("capture_area_m2", 0.001), ("design_mach", 5.0))
INLET_POINT_MM = (50.0, 0.0, 10.0)


def model_script(folder):
    """vspscript writing MODEL (the plate as a Wing of rectangular sections along +y, uniform chordwise points so
    the corners are kept; the cone as a Fuselage, a point and a circle skinned straight, at MODEL_CONE_TIP_MM),
    SPHERE_MODEL and DIAMOND_MODEL into ``folder``."""
    chord, span, thick = PLATE
    tip = [v / 1000.0 for v in MODEL_CONE_TIP_MM]
    lines = ['    string w = AddGeom( "WING", "" );', '    SetGeomName( w, "Plate" );',
             '    SetParmVal( w, "Sym_Planar_Flag", "Sym", 0 );',
             f'    SetParmVal( w, "X_Rel_Location", "XForm", {-chord / 2} );',
             f'    SetParmVal( w, "Y_Rel_Location", "XForm", {-span / 2} );',
             "    SetDriverGroup( w, 1, SPAN_WSECT_DRIVER, ROOTC_WSECT_DRIVER, TIPC_WSECT_DRIVER );",
             f'    SetParmVal( w, "Root_Chord", "XSec_1", {chord} );', f'    SetParmVal( w, "Tip_Chord", "XSec_1", {chord} );',
             f'    SetParmVal( w, "Span", "XSec_1", {span} );', '    SetParmVal( w, "Sweep", "XSec_1", 0.0 );',
             "    Update();", "    string ws = GetXSecSurf( w, 0 );",
             "    for ( int i = 0; i < 2; i++ ) { ChangeXSecShape( ws, i, XS_ROUNDED_RECTANGLE ); string x = GetXSec( ws, i );",
             f'      SetParmVal( GetXSecParm( x, "RoundedRect_Width" ), {chord} );',
             f'      SetParmVal( GetXSecParm( x, "RoundedRect_Height" ), {thick} );',
             '      SetParmVal( GetXSecParm( x, "RoundRectXSec_Radius" ), 0.0 ); }',
             '    SetParmVal( w, "LECluster", "WingGeom", 1.0 ); SetParmVal( w, "TECluster", "WingGeom", 1.0 );',
             '    string f = AddGeom( "FUSELAGE", "" );', '    SetGeomName( f, "Cone" );',
             *(f'    SetParmVal( f, "{c}_Rel_Location", "XForm", {v} );' for c, v in zip("XYZ", tip)),
             f'    SetParmVal( f, "Length", "Design", {CONE_LENGTH} );', "    string fs = GetXSecSurf( f, 0 );",
             "    while ( GetNumXSec( fs ) > 2 ) { CutXSec( f, 1 ); }",
             "    ChangeXSecShape( fs, 0, XS_POINT );", "    ChangeXSecShape( fs, 1, XS_CIRCLE );",
             f'    SetParmVal( GetXSecParm( GetXSec( fs, 1 ), "Circle_Diameter" ), '
             f"{float(2 * CONE_LENGTH * np.tan(np.radians(CONE_HALF_ANGLE)))!r} );",
             "    for ( int i = 0; i < 2; i++ ) { string x = GetXSec( fs, i );",
             '      SetParmVal( GetXSecParm( x, "AllSym" ), 1 );',
             *(f'      SetParmVal( GetXSecParm( x, "Top{s}AngleSet" ), 1 ); '
               f'SetParmVal( GetXSecParm( x, "Top{s}Angle" ), {CONE_HALF_ANGLE} );' for s in "LR"),
             "    }", '    SetParmVal( f, "CapUMaxOption", "EndCap", 1 );', '    SetParmVal( f, "Tess_W", "Shape", 65 );',
             "    Update();", f'    WriteVSPFile( "{folder}/{MODEL}", SET_ALL );', "    ClearVSPModel();",
             '    string s = AddGeom( "ELLIPSOID", "" );', '    SetGeomName( s, "Sphere" );',
             f'    SetParmVal( s, "X_Rel_Location", "XForm", {-SPHERE_R} );',
             *(f'    SetParmVal( s, "{c}_Radius", "Design", {SPHERE_R} );' for c in "ABC"),
             '    SetParmVal( s, "Tess_U", "Shape", 97 ); SetParmVal( s, "Tess_W", "Shape", 97 );',
             "    Update();", f'    WriteVSPFile( "{folder}/{SPHERE_MODEL}", SET_ALL );', "    ClearVSPModel();",
             *diamond_lines(), f'    WriteVSPFile( "{folder}/{DIAMOND_MODEL}", SET_ALL );', '    Print( "NTVSP_OK" );']
    return "void main()\n{\n" + "\n".join(lines) + "\n}\n"


def diamond_lines():
    """The diamond Wing: wedge sections (thickest at half chord), uniform chordwise points, LE at x = 0."""
    chord, span, tc = DIAMOND
    return ['    string d = AddGeom( "WING", "" );', '    SetGeomName( d, "Diamond" );',
            '    SetParmVal( d, "Sym_Planar_Flag", "Sym", 0 );',
            "    SetDriverGroup( d, 1, SPAN_WSECT_DRIVER, ROOTC_WSECT_DRIVER, TIPC_WSECT_DRIVER );",
            f'    SetParmVal( d, "Root_Chord", "XSec_1", {chord} );', f'    SetParmVal( d, "Tip_Chord", "XSec_1", {chord} );',
            f'    SetParmVal( d, "Span", "XSec_1", {span} );', '    SetParmVal( d, "Sweep", "XSec_1", 0.0 );',
            '    SetParmVal( d, "SectTess_U", "XSec_1", 8 );', '    SetParmVal( d, "Tess_W", "Shape", 41 );',
            '    SetParmVal( d, "LECluster", "WingGeom", 1.0 ); SetParmVal( d, "TECluster", "WingGeom", 1.0 );',
            "    Update();", "    string ds = GetXSecSurf( d, 0 );",
            "    for ( int i = 0; i < 2; i++ ) { ChangeXSecShape( ds, i, XS_WEDGE ); string x = GetXSec( ds, i );",
            f'      SetParmVal( GetXSecParm( x, "ThickChord" ), {tc} ); }}', "    Update();"]
