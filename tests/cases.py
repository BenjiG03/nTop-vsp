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
MESH_TOL = 0.5e-3  # m (finer takes many GB)
COARSE_TOL = 2e-3  # m, for the pressure export
USER_CP_MAX = 1.5
DEG = np.radians(1.0)

# (case name, block kind, body, Stagnation Pressure index, extra choice inputs: name -> index)
CASES = (
    ("si_sphere_classical", "si", "sphere", 1, {}),
    ("mesh_sphere_modified", "mesh", "sphere", 0, {}),
    ("mesh_sphere_export", "mesh", "sphere_coarse", 0, {"Export Pressures": 1}),
    ("mesh_sphere_user", "mesh", "sphere", 2, {}),
    ("mesh_plate_classical", "mesh", "plate", 1, {}),
    ("tw_plate", "tw", "plate", 0, {}),
    ("tw_cone", "tw", "cone", 0, {"Impact Method": 1}),
    ("visc_plate_laminar", "visc", "plate", 0, {"Inviscid Pressure": 1, "Boundary Layer": 1}),
    ("visc_plate_turbulent", "visc", "plate", 0, {"Inviscid Pressure": 1, "Boundary Layer": 0}),
    ("visc_cone_wall", "visc", "cone", 0, {"Boundary Layer": 2, "Wall": 1}),
)
WALL_T = 300.0  # K, the default Wall Temperature
TRANSITION_RE = 5e5  # the default Transition Reynolds Number
PLOT_DATABASE, CENTER_DATABASE = "db_tw_plate", "db_tw_cone"
READ_CASE = ("mesh_sphere_export", 2)
READ_ROWS = (0, 1, 2)
FAKE_JUMP = ((0.0, 0.0, 0.0, 0.0), (0.01, 0.0, 0.0, 100.0), (0.0, 0.02, 0.0, -50.0))  # x, y, z (m), Delta p (Pa)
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
