"""Template: your own force tool (here a supersonic inlet) as an External Force Contribution (VSP).

Copy this file, replace ``inlet_tool`` with a call to your tool, and give the block's Tool input
``<path to your copy>.py:force``. The block calls ``force`` once, with every flight condition as vectors; it owns the
line of action (point and direction) and turns the returned force into coefficients and moments.

Your tool's packages must import in the Python of NTOP_PYTHON_PATH (``.venv/Scripts/uv pip install <your package>``).
Modules next to this file import too: its folder is put on sys.path.

Check it on its own: ``.venv/Scripts/python examples/external_force_template.py``.
"""
import numpy as np

# from my_inlet_tools import spillage_drag   # <- your tool


def force(flight, params):
    """Force in newtons along the block's line of action, one per flight condition.

    flight: dict of numpy arrays, all of length n (the flight conditions within the block's Mach range, in the Flight
        Condition's order: flight point, then sideslip, then angle of attack fastest):
        Mach, Altitude (m), AoA (deg), Beta (deg), Temperature (K), Pressure (Pa), Density (kg/m^3), Velocity (m/s),
        Dynamic_Pressure (Pa), Re_cref (Reynolds number on the reference chord).
    params: dict of the block's Parameter Names -> Parameter Values (plain numbers: convert lengths to one unit first).

    Return: array of n forces (N), positive along the line of action's direction (Freestream frame: positive is drag).
    """
    return inlet_tool(mach=flight["Mach"], alpha_deg=flight["AoA"], q=flight["Dynamic_Pressure"],
                      capture_area=params["capture_area_m2"], design_mach=params["design_mach"])


def inlet_tool(mach, alpha_deg, q, capture_area, design_mach):
    """PLACEHOLDER for your tool (vector in, vector out): spillage drag q A_c Cd_spill, with the mass-flow ratio rising
    linearly from 0.6 at Mach 1 to 1 at the design Mach and a small angle-of-attack penalty. Not a validated model."""
    mfr = np.clip(0.6 + 0.4 * (mach - 1.0) / (design_mach - 1.0), 0.0, 1.0)
    cd_spill = 0.5 * (1.0 - mfr) + 0.002 * np.abs(alpha_deg)
    return q * capture_area * cd_spill


if __name__ == "__main__":
    n = 4
    demo = {"Mach": np.array([1.5, 2.0, 2.5, 3.0]), "AoA": np.zeros(n), "Dynamic_Pressure": np.full(n, 50e3)}
    f = force(demo, {"capture_area_m2": 0.01, "design_mach": 2.5})
    assert f.shape == (n,) and np.isfinite(f).all()
    print("force (N):", f)
