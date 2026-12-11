"""The drivers' numerics without nTop: the on-mesh kernels, the viscous correction, the aero database, flight
conditions and body lift, against closed forms, scipy, and the per-condition algorithms they replaced."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from ambiance import Atmosphere
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize_scalar

from analytic import (box, cp_max_rayleigh, deflection, oblique_shock_cp, prandtl_meyer_cp, skin_friction, sphere,
                      sutherland)
from vsp_ntop import local_methods as lm
from vsp_ntop import run_body_lift as bl
from vsp_ntop import run_database as db
from vsp_ntop import run_flight
from vsp_ntop import run_local_inclination as rm
from vsp_ntop import run_viscous as rv
from vsp_ntop.common import DriverError
from vsp_ntop.geometry import wind_axes

AXES = rm.frame([1, 0, 0], [0, 0, 1])  # the mesh's axes are the body's
REF = (0.02, 0.3, 0.15, (0.01, 0.0, -0.005))
COLS = ["CA", "CY", "CN", "Cl", "Cm", "Cn"]
LAWS = [("newtonian", {}), ("tangent_wedge", {}), ("tangent_cone", {}),
        ("tangent_wedge", {"expansion": "shadow"}), ("tangent_wedge", {"separated": "gabeaud"})]


def conditions(machs, alphas=(-20.0, -5.0, 0.0, 7.0, 25.0, 60.0), betas=(0.0, 6.0), altitudes=(0.0,)):
    atm = Atmosphere(list(altitudes))
    return pd.DataFrame([{"Mach": m, "Altitude": h, "AoA": a, "Beta": b, "Temperature": float(atm.temperature[i]),
                          "Pressure": float(atm.pressure[i])}
                         for m in machs for i, h in enumerate(altitudes) for b in betas for a in alphas])


def unit(va):
    return va / np.linalg.norm(va, axis=1)[:, None]


@pytest.fixture(scope="module")
def meshes():
    return {"sphere": sphere(0.05, 3), "box": box(np.array([0.1, 0.06, 0.02]), 6)}


# --- local inclination laws

@pytest.mark.parametrize("mach", [1.2, 2.0, 5.0, 15.0])
def test_oblique_shock_matches_brentq_and_linear_theory(mach):
    limit = lm.max_deflection(mach)
    widest = minimize_scalar(lambda b: -deflection(mach, b), bounds=(np.arcsin(1 / mach), np.pi / 2), method="bounded",
                             options={"xatol": 1e-13}).x
    assert limit == pytest.approx(deflection(mach, widest), abs=1e-10)
    d = np.linspace(1e-3, 0.999 * limit, 25)
    assert lm.oblique_shock_cp(d, mach) == pytest.approx([oblique_shock_cp(mach, x) for x in d], rel=1e-9)
    tiny = np.array([1e-9, 1e-7, 1e-5])  # where the closed-form cubic root cancelled
    assert lm.oblique_shock_cp(tiny, mach) == pytest.approx(2 * tiny / np.sqrt(mach**2 - 1), rel=1e-4)


# --- on-mesh pressure laws

def per_condition(cen, va, n, field, conds, mode, method, **kw):
    """The replaced algorithm: each condition's face Cp by the exact law, summed."""
    out = []
    for c in conds.to_dict("records"):
        cp = rm.face_cp(n, field, c, mode, method=method, **kw)
        out.append(np.concatenate([-(cp[:, None] * va).sum(0) / REF[0],
                                   -(cp[:, None] * np.cross(cen - REF[3], va)).sum(0) / (REF[0] * REF[2])]))
    return np.array(out)


@pytest.mark.parametrize("body", ["sphere", "box"])
@pytest.mark.parametrize("mode", ["modified", "classical"])
@pytest.mark.parametrize("method, kw", LAWS)
def test_mesh_laws_match_the_per_condition_sums(meshes, body, mode, method, kw):
    """Newtonian exactly (one sum per direction); the tangent laws to the tables' accuracy, above detachment too."""
    _, cen, va = meshes[body]
    n = unit(va)
    field = np.random.default_rng(0).uniform(0.8, 1.2, len(n))
    conds = conditions((0.6, 3.0) if method == "newtonian" else (1.5, 3.0, 8.0))
    got = rm.coefficients(cen, va, n, field, conds, mode, AXES, REF, method=method, **kw)
    want = per_condition(cen, va, n, field, conds, mode, method, **kw)
    assert (got[["Mach", "AoA", "Beta"]].to_numpy() == conds[["Mach", "AoA", "Beta"]].to_numpy()).all()
    tol = 1e-12 if method == "newtonian" else 2e-6
    assert np.abs(got[COLS].to_numpy() - want).max() <= tol * np.abs(want).max()


def test_cp_max_factor_multiplies_the_stagnation_value(meshes):
    """A constant Cp Max Factor scales Modified Newtonian's loads by itself."""
    _, cen, va = meshes["sphere"]
    conds = conditions((0.6, 3.0))
    one = rm.coefficients(cen, va, unit(va), None, conds, "modified", AXES, REF)[COLS].to_numpy()
    got = rm.coefficients(cen, va, unit(va), np.full(len(va), 1.3), conds, "modified", AXES, REF)[COLS].to_numpy()
    assert got == pytest.approx(1.3 * one, rel=1e-12, abs=1e-15)


def test_tangent_wedge_on_a_plate_is_the_oblique_shock_and_expansion():
    _, cen, va = box(np.array([0.1, 0.1, 0.002]), 1)
    planform, edge = 0.01 / REF[0], 0.0002 / REF[0]
    conds = conditions((3.0, 8.0), alphas=(0.0, 10.0, 30.0), betas=(0.0,))
    got = rm.coefficients(cen, va, unit(va), None, conds, "modified", AXES, REF, method="tangent_wedge")
    for r in got.itertuples():
        a = np.radians(r.AoA)
        assert r.CN == pytest.approx((oblique_shock_cp(r.Mach, a) - prandtl_meyer_cp(r.Mach, a)) * planform,
                                     rel=5e-6, abs=1e-14)  # tables: Prandtl-Meyer, then Cp(u)
        if r.AoA == 0.0:  # the leading edge at stagnation, the base separated (Cp 0)
            assert r.CA == pytest.approx(cp_max_rayleigh(r.Mach) * edge, rel=1e-9)


# --- viscous correction

@pytest.mark.parametrize("body", ["sphere", "box"])
@pytest.mark.parametrize("mode, inviscid, transition, wall_t", [
    ("modified", "newtonian", 5e5, None), ("classical", "newtonian", 0.0, None), ("classical", "newtonian", 1e300, None),
    ("modified", "freestream", 5e5, None), ("modified", "newtonian", 5e5, 300.0),
    ("modified", "newtonian", 1e6, 900.0)])
def test_friction_matches_the_ntop_graph(meshes, body, mode, inviscid, transition, wall_t):
    tri, cen, va = meshes[body]
    n = unit(va)
    field = np.random.default_rng(1).uniform(0.8, 1.2, len(n))
    verts = np.unique(tri.reshape(-1, 3), axis=0)
    conds = conditions((0.6, 2.0, 6.0), alphas=(-40.0, 0.0, 10.0, 25.0), altitudes=(0.0, 8000.0, 20000.0))

    def edge_cp(mach, aoa, beta):  # any analysis's exported Cp: here Modified Newtonian, or the freestream
        if inviscid == "freestream":
            return np.zeros(len(n))
        return rm.cp_max(mach, mode) * field * np.maximum(-(n @ wind_axes(aoa, beta)[0]), 0.0) ** 2
    got = rv.friction(cen, va, n, verts, edge_cp, conds, AXES, REF, transition, wall_t or 0.0)
    keys = ["Mach", "Altitude", "AoA", "Beta"]
    assert (got[keys].to_numpy() == conds[keys].to_numpy()).all()
    worst = 0.0
    for i, c in enumerate(conds.to_dict("records")):
        v = wind_axes(c["AoA"], c["Beta"])[0]
        raw = skin_friction(edge_cp(c["Mach"], c["AoA"], c["Beta"]), n, cen, np.linalg.norm(va, axis=1), v, (verts @ v).min(), c["Mach"], c["Pressure"],
                            c["Temperature"], cen - REF[3], transition, wall_t)
        want = np.concatenate([raw[:3] / REF[0], raw[3:] / (REF[0] * REF[2])])
        worst = max(worst, np.abs(got.loc[i, COLS].to_numpy(float) - want).max() / np.abs(want).max())
    assert worst < 1e-12


@pytest.mark.parametrize("layer, transition, cf", [
    ("laminar", 1e300, lambda re: 0.664 / np.sqrt(re)),  # Blasius
    ("turbulent", 0.0, lambda re: 0.455 / np.log(0.06 * re) ** 2)])  # White's incompressible
def test_low_speed_plate_friction(layer, transition, cf):
    tri, cen, va = box(np.array([1.0, 0.5, 0.001]), 40)
    n = unit(va)
    conds = conditions((0.05,), alphas=(0.0,), betas=(0.0,))
    ref = REF[:3] + ((0.0, 0.0, 0.0),)  # in the plate's plane
    got = rv.friction(cen, va, n, np.unique(tri.reshape(-1, 3), axis=0), lambda *_: np.zeros(len(n)), conds, AXES,
                      ref, transition)
    c = conds.iloc[0]
    rho, speed = c.Pressure / (287.05 * c.Temperature), 0.05 * np.sqrt(1.4 * 287.05 * c.Temperature)
    wet = np.abs(n[:, 0]) < 0.5  # leading edge at stagnation and the separated base carry no friction
    re = rho * speed * (cen[wet, 0] + 0.5) / sutherland(c.Temperature)
    want = (cf(re) * np.linalg.norm(va[wet], axis=1)).sum() / REF[0]
    assert got.CA[0] == pytest.approx(want, rel=2e-3)
    assert abs(got.CN[0]) < 1e-9 * want and abs(got.Cm[0]) < 1e-6 * want


def test_edge_pressures_from_an_analysis_export(tmp_path):
    """The edge Cp is read from another analysis's export: any case at the (Mach, alpha, beta), its first rows the
    faces; a condition without a file, or files on other points, is an error."""
    from vsp_ntop import pressure
    base = str(tmp_path / "li")
    _, cen, va = box(np.array([0.1, 0.06, 0.02]), 2)
    pressure.write_faces(base, cen, va, unit(va), ["Box"] * len(cen))
    conds = conditions((2.0, 4.0), alphas=(0.0, 5.0), betas=(0.0,), altitudes=(0.0, 10000.0))
    conds.insert(0, "Case", np.arange(1, len(conds) + 1))
    for r in conds.itertuples():
        if r.Altitude > 0.0:  # one altitude's cases are enough
            pressure.write(base, r.Case, np.vstack([cen, [[9.0, 9.0, 9.0]]]), np.append(r.Mach + r.AoA * cen[:, 0], 7.0))
    faces = pressure.read_faces(base)
    cp = rv.edge_pressures(base, conds, faces[0])
    np.testing.assert_allclose(cp(4.0, 5.0, 0.0), 4.0 + 5.0 * cen[:, 0])
    with pytest.raises(DriverError, match="no exported Cp at 2 of"):
        rv.edge_pressures(base, conditions((2.0, 3.0), alphas=(0.0,), betas=(0.0,)).assign(Case=[2, 99]), faces[0])
    with pytest.raises(DriverError, match="does not start with the Cp"):
        rv.edge_pressures(base, conds, faces[0] + 1.0)


# --- aero database

def test_grid_interpolation_matches_scipy():
    rng = np.random.default_rng(2)
    axes = [np.array([0.5, 1.5, 3.0, 8.0]), np.arange(-4.0, 21.0, 4.0), np.array([0.0, 5.0])]
    vals = rng.normal(size=tuple(len(a) for a in axes) + (6,))
    keys = np.array(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T
    grid = db.Grid("t", keys, vals.reshape(-1, 6))
    q = np.column_stack([rng.uniform(0.5, 8.0, 300), rng.uniform(-4, 20, 300), rng.uniform(0, 5, 300)])
    q[:20] = keys[rng.choice(len(keys), 20)]  # on grid points
    want = RegularGridInterpolator(axes, vals)(q)
    np.testing.assert_allclose(grid.at(*q.T), want, rtol=0, atol=1e-12)
    with pytest.raises(DriverError, match="covers alpha -4 to 20"):
        grid.at([1.0], [25.0], [0.0])
    holes = vals.copy()
    holes[1, 2] = np.nan
    gappy = db.Grid("t", keys, holes.reshape(-1, 6))
    np.testing.assert_allclose(gappy.at([1.5], [8.0], [5.0]), vals[[1], 3, 1])  # a grid point next to the hole
    with pytest.raises(DriverError, match="cannot interpolate there: it lacks Mach 1.5, alpha 4"):
        gappy.at([1.0], [5.0], [2.0])


def settings(path, lines):
    with open(path, "w") as f:
        f.writelines(f"{k} = {v}\n" for k, v in lines)
    return path


def flight_settings(path, machs, alts):
    work = os.path.dirname(path)
    return settings(path, [
        ("work_dir", work), ("case", "f"), ("mach", ";".join(map(str, machs))),
        ("altitude", ";".join(map(str, alts))), ("alpha", "-2;0;4.5"), ("beta", "0;3"), ("sref", 2), ("bref", 1),
        ("cref", 0.5), ("xref", 0.1), ("yref", 0), ("zref", 0)])


def test_flight_conditions_and_distinct_inviscid_ones(tmp_path):
    """Every Mach number at every altitude (altitude fastest), each at every sideslip and angle of attack."""
    work = str(tmp_path)
    machs, alts = (2.0, 0.8, 5.0), (0.0, 1000.0, 9000.0)
    run_flight.main(flight_settings(os.path.join(work, "f.txt"), machs, alts))
    pts = pd.read_csv(os.path.join(work, "f.ntvsp.points.csv"))
    rows = pd.read_csv(os.path.join(work, "f.ntvsp.flight.csv"))
    inv = pd.read_csv(os.path.join(work, "f.ntvsp.inviscid.csv"))
    assert list(zip(pts.Mach, pts.Altitude)) == [(m, h) for m in machs for h in alts]
    assert list(pts.Point) == list(range(1, 10))
    want = [(m, h, a, b) for m in machs for h in alts for b in (0.0, 3.0) for a in (-2.0, 0.0, 4.5)]
    assert list(zip(rows.Mach, rows.Altitude, rows.AoA, rows.Beta)) == want and list(rows.Case) == list(range(1, 55))
    assert list(zip(inv.Mach, inv.AoA, inv.Beta)) == list(dict.fromkeys((m, a, b) for m, _, a, b in want))
    assert (inv.Sref == 2).all() and (inv.Xref == 0.1).all()


@pytest.mark.parametrize("machs, alts", [((2.0, 0.8, 2.0), (0.0,)), ((2.0,), (0.0, 1000.0, 1000.0))])
def test_flight_values_given_twice(tmp_path, machs, alts):
    with pytest.raises(DriverError, match="given twice"):
        run_flight.main(flight_settings(os.path.join(str(tmp_path), "f.txt"), machs, alts))


def test_database_by_altitude_and_mach_range(tmp_path):
    work = str(tmp_path)
    run_flight.main(settings(os.path.join(work, "f.ntvsp.settings.txt"), [
        ("work_dir", work), ("case", "f"), ("mach", "2;4"), ("altitude", "0;5000"), ("alpha", "0;5;10"),
        ("beta", "0"), ("sref", 1), ("bref", 1), ("cref", 1), ("xref", 0), ("yref", 0), ("zref", 0)]))
    fl = os.path.join(work, "f")
    # a table by altitude on a coarser alpha grid, CN = alpha / 10 + altitude / 1e4, CA = 0.1
    t = pd.DataFrame([{"Mach": m, "Altitude": h, "AoA": a, "Beta": 0.0, "CA": 0.1, "CY": 0.0, "CN": a / 10 + h / 1e4,
                       "Cl": 0.0, "Cm": 0.0, "Cn": 0.0, "Sref": 1.0, "Bref": 1.0, "Cref": 1.0, "Xref": 0.0, "Yref": 0.0,
                       "Zref": 0.0} for m in (2, 4) for h in (0, 5000) for a in (0.0, 10.0)])
    t.to_csv(os.path.join(work, "part.ntvsp.coefficients.csv"), index=False)
    db.main(settings(os.path.join(work, "db.txt"), [
        ("work_dir", work), ("case", "db"), ("flight", fl), ("contribution.kind", "coefficients"),
        ("contribution.name", "Part"), ("contribution.results", os.path.join(work, "part")),
        ("contribution.mach_max", 3.0)]))
    out = pd.read_csv(os.path.join(work, "db.ntvsp.database.csv"))
    on = out.Mach < 3
    assert out.CN[on].to_numpy() == pytest.approx((out.AoA / 10 + out.Altitude / 1e4)[on].to_numpy(), abs=1e-12)
    assert (out.CA[on] == 0.1).all() and (out.loc[~on, ["CA", "CN", "CL_Part", "CD_Part"]] == 0.0).all().all()
    a = np.radians(out.AoA)
    assert out.CL.to_numpy() == pytest.approx((out.CN * np.cos(a) - out.CA * np.sin(a)).to_numpy(), abs=1e-12)
    cp = pd.read_csv(os.path.join(work, "db.ntvsp.center_of_pressure.csv"))
    assert list(cp.Defined) == list((out.CN.abs() >= 1e-6).astype(int))


# --- body lift

@pytest.mark.parametrize("a, b", [(1.0, 1.0), (0.3, 0.1)])
def test_section_apparent_mass_of_an_ellipse(a, b):
    """Per unit density: pi b^2 moving along y (semi-axis a), pi a^2 along z; scaled by the inscribed 64-gon's share of
    the ellipse's area."""
    t = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    m = bl.apparent_mass(np.column_stack([a * np.cos(t), b * np.sin(t)])[None])[0]
    gon = 32 / np.pi * np.sin(2 * np.pi / 64)
    assert m == pytest.approx(gon * np.array([[np.pi * b * b, 0.0], [0.0, np.pi * a * a]]), rel=5e-4, abs=1e-9)


def test_slender_body_potential_normal_force():
    xs = np.linspace(0.0, 1.0, 51)
    areas = np.pi * (0.1 * np.minimum(xs / 0.4, 1.0)) ** 2  # a cone nose on a cylinder
    conds = pd.DataFrame({"Mach": 2.0, "AoA": [0.0, 4.0, 12.0], "Beta": 0.0})
    ref = (0.05, 1.0, 1.0, (0.0, 0.0, 0.0))
    out, _ = bl.body_loads(xs, areas, np.zeros((51, 2)), conds, ref, True, False)
    a = np.radians(conds.AoA)
    want = np.sin(2 * a) * np.cos(a / 2) * areas[-1] / ref[0]
    assert out.CN.to_numpy() == pytest.approx(want.to_numpy(), abs=1e-14)
    assert (out.CY == 0.0).all() and (out.CA == 0.0).all()


# --- tables

@pytest.mark.parametrize("pyarrow", [True, False])
def test_tables_round_trip(tmp_path, monkeypatch, pyarrow):
    """write_table with pyarrow or, without it, pandas: exact floats, integers, appending."""
    import sys
    from vsp_ntop.common import write_table
    if not pyarrow:
        monkeypatch.setitem(sys.modules, "pyarrow", None)  # import pyarrow raises ImportError
    t = pd.DataFrame({"Case": [1, 2], "x": [0.1, -2.0], "y": [1 / 3, 1e-300]})
    path = str(tmp_path / "t.csv")
    write_table(path, t)
    write_table(path, t, append=True)
    assert open(path).readline() == "Case,x,y\n"
    back = pd.read_csv(path)
    assert back.equals(pd.concat([t, t], ignore_index=True))
