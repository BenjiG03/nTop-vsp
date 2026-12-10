"""Cp Fit and Apply Cp Fit on spheroids with made-up method pressures: a reference built from the methods and the local
variables must be recovered, and its loads reproduced."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from vsp_ntop import cpfit as cf
from vsp_ntop import pressure
from vsp_ntop.geometry import wind_axes
from vsp_ntop import run_apply_cp_fit, run_cp_fit
from vsp_ntop.run_local_inclination import cp_max

CONDS = [(m, a) for m in (3.0, 5.0) for a in (0.0, 8.0)]
P, Q = 1.0e5, 5.0e5
SHAPES = {"A": (0.5, 0.10), "B": (0.4, 0.12)}


def spheroid(a, b, rows=20, around=36):
    """Centroids and outward vector areas of a triangulated spheroid along x (nose at -a)."""
    t, p = np.linspace(0.0, np.pi, rows + 1), np.linspace(0.0, 2.0 * np.pi, around + 1)
    T, F = np.meshgrid(t, p, indexing="ij")
    v = np.stack([-a * np.cos(T), b * np.sin(T) * np.cos(F), b * np.sin(T) * np.sin(F)], -1)
    tri = []
    for i in range(rows):
        for j in range(around):
            tri += [(v[i, j], v[i + 1, j], v[i + 1, j + 1]), (v[i, j], v[i + 1, j + 1], v[i, j + 1])]
    tri = np.array(tri)
    S = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    keep = np.linalg.norm(S, axis=1) > 1e-14
    c, S = tri[keep].mean(axis=1), S[keep]
    return c, S * np.sign((c * S).sum())


def newtonian(c, S, mach, alpha):
    n = S / np.linalg.norm(S, axis=1)[:, None]
    return 1.8 * np.maximum(-(n @ wind_axes(alpha, 0.0)[0]), 0.0) ** 2


def write_flight(base):
    with open(base + ".ntvsp.settings.txt", "w") as f:
        f.write("sref = 0.0314\nbref = 0.2\ncref = 0.2\nxref = 0\nyref = 0\nzref = 0\n")
    pd.DataFrame([{"Point": 1, "Mach": m, "Altitude": 0.0, "Pressure": P, "Dynamic_Pressure": Q, "Re_cref": 1e6}
                  for m in (3.0, 5.0)]).to_csv(base + ".ntvsp.points.csv", index=False)
    pd.DataFrame([{"Case": i + 1, "Mach": m, "Altitude": 0.0, "AoA": a, "Beta": 0.0, "Pressure": P,
                   "Dynamic_Pressure": Q} for i, (m, a) in enumerate(CONDS)]).to_csv(base + ".ntvsp.flight.csv",
                                                                                    index=False)


def write_method(base, flight, c, S, cp_of):
    with open(base + ".ntvsp.settings.txt", "w") as f:
        f.write(f"flight = {flight}\naft_x = 1\naft_y = 0\naft_z = 0\nup_x = 0\nup_y = 0\nup_z = 1\n")
    pressure.write_faces(base, c, S, S / np.linalg.norm(S, axis=1)[:, None], ["Body"] * len(c))
    for i, (m, a) in enumerate(CONDS):
        pressure.write(base, i + 1, c, cp_of(c, S, m, a))


def reference(c, S, mach, alpha):
    """The 'CFD': 0.85 x Newtonian + 0.3 sin(delta) x Newtonian + 0.04 + base, base the second method's -0.02."""
    n = S / np.linalg.norm(S, axis=1)[:, None]
    sin_d = -(n @ wind_axes(alpha, 0.0)[0])
    cn = newtonian(c, S, mach, alpha)
    return 0.85 * cn + 0.3 * sin_d * cn + 0.04 - 0.02


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("cp_fit")
    flight = str(d / "flight")
    write_flight(flight)
    for name, (a, b) in SHAPES.items():
        c, S = spheroid(a, b)
        write_method(str(d / f"{name}_newt"), flight, c, S, newtonian)
        cf2, S2 = spheroid(a, b, 28, 50)  # the base method on finer faces: mapped by nearest centroid
        write_method(str(d / f"{name}_base"), flight, cf2, S2, lambda c, S, m, al: np.full(len(c), -0.02))
        rows = [pd.DataFrame({"M": m, "alpha": al, "x_mm": c[:, 0] * 1e3, "y_mm": c[:, 1] * 1e3,
                              "z_mm": c[:, 2] * 1e3, "cp": reference(c, S, m, al)}) for m, al in CONDS]
        pd.concat(rows).to_csv(d / f"{name}_cfd.csv", index=False)
    return d


def contributions(d, name):
    return "".join(f"contribution.kind = coefficients\ncontribution.name = {m}\ncontribution.results = "
                   f"{d / f'{name}_{m}'}\n" for m in ("newt", "base"))


def fit(d, case, **kw):
    lines = {"work_dir": str(d), "case": case, "model": "linear", "inputs": "methods", "basis": "1;sin(delta)",
             "offsets": "1", "regression": "least_squares", "validation": "configuration", "max_points": "1500", **kw}
    text = "".join(f"{k} = {v}\n" for k, v in lines.items())
    for name in SHAPES:
        text += (f"case.name = {name}\ncase.table = {d / f'{name}_cfd.csv'}\ncase.unit = mm\ncase.aliases = Mach = M; "
                 f"AoA = alpha; x = x_mm; y = y_mm; z = z_mm; Cp = cp\n" + contributions(d, name))
    path = d / f"{case}.settings.txt"
    path.write_text(text)
    run_cp_fit.main(str(path))
    return json.load(open(d / f"{case}.ntvsp.cp_recipe.json"))


def weights(recipe):
    return {(t["method"], t["basis"]): t["weight"] for t in recipe["terms"]}


def test_methods_recovers_the_mix(work):
    r = fit(work, "mix")
    w = weights(r)
    assert w[("newt", "1")] == pytest.approx(0.85, abs=1e-6)
    assert w[("newt", "sin(delta)")] == pytest.approx(0.3, abs=1e-6)
    assert r["errors"]["Cp"]["cross_validated"]["rmse"] < 1e-6
    assert r["errors"]["CA"]["cross_validated"]["rmse"] < 1e-6
    assert r["errors"]["CN"]["fit"]["rmse"] < 1e-6


def test_residual_keeps_the_baseline(work):
    """Residual: reference minus every method, modelled by the offsets alone; the methods sit at weight 1."""
    r = fit(work, "residual", inputs="residual", basis="1;sin(delta);cos(phi)")
    w = weights(r)
    assert w[("newt", "1")] == 1.0 and w[("base", "1")] == 1.0
    assert r["errors"]["Cp"]["fit"]["rmse"] < r["errors"]["Cp"]["sum_of_methods"]["rmse"] / 3
    loads = pd.read_csv(work / "residual.ntvsp.cp_fit_loads.csv")
    assert len(loads) == 2 * len(CONDS) * 6


def test_kriging_reference_only(work):
    """Kriging of the local variables alone interpolates its points and, held out, beats their mean (the Gaussian
    correlation fits the kink at delta = 0 badly: its length runs to the bound)."""
    r = fit(work, "kriging", model="kriging", inputs="reference", max_points="200", validation="points")
    assert r["model"] == "kriging" and r["state"]["trend"] == ["1"]
    e = r["errors"]["Cp"]
    assert e["fit"]["rmse"] < 1e-3 and e["cross_validated"]["r2"] > 0.0


def test_apply_reproduces_the_loads(work):
    fit(work, "mix_apply")
    path = work / "apply.settings.txt"
    path.write_text(f"work_dir = {work}\ncase = applied\nrecipe = {work / 'mix_apply.ntvsp.cp_recipe.json'}\n"
                    f"export_pressure = 1\ncase.name = applied\n" + contributions(work, "A"))
    run_apply_cp_fit.main(str(path))
    out = pd.read_csv(work / "applied.ntvsp.coefficients.csv")
    loads = pd.read_csv(work / "mix_apply.ntvsp.cp_fit_loads.csv")
    ref = loads[loads["Case"] == "A"].pivot_table(index=["Mach", "AoA"], columns="Coefficient", values="Reference")
    for row in out.itertuples():
        for c in ("CA", "CN", "Cm"):
            assert getattr(row, c) == pytest.approx(ref.loc[(row.Mach, row.AoA), c], abs=1e-6)
    c, _ = spheroid(*SHAPES["A"])
    pts, cp = pressure.read(str(work / "applied"), 2, len(c))
    assert np.allclose(cp, reference(c, _, 3.0, 8.0), atol=1e-6)
    assert os.path.isfile(pressure.faces_path(str(work / "applied")))


# --- Cp Max Calibration: the reference is Newtonian with Cp Max Factor 0.9 + 0.05 P + 0.1 x/L on the pitot Cp_max

CP_MAX_P = {"A": 1.0, "B": 3.0}


def cp_max_reference(c, S, mach, alpha, p, a):
    n = S / np.linalg.norm(S, axis=1)[:, None]
    sin_d = np.maximum(-(n @ wind_axes(alpha, 0.0)[0]), 0.0)
    u = (c[:, 0] + a) / (2 * a)
    return (0.9 + 0.05 * p + 0.1 * u) * cp_max(mach, "modified") * sin_d**2


def cp_max_lines(name, p, a):
    return (f"case.name = {name}\ncase.param_names = P; Model.X_Min; Model.Length\n"
            f"case.param_values = {p}; {-a}; {2 * a}\n")


def test_cp_max_calibration(work):
    from vsp_ntop import run_apply_cp_max, run_cp_max_fit
    text = (f"work_dir = {work}\ncase = cpmax\nmodel = linear\nbasis = 1;x/L\nregression = least_squares\n"
            "validation = points\nmax_points = 1500\nparameters = P\n")
    for name, (a, b) in SHAPES.items():
        c, S = spheroid(a, b)
        rows = [pd.DataFrame({"M": m, "alpha": al, "x_mm": c[:, 0] * 1e3, "y_mm": c[:, 1] * 1e3,
                              "z_mm": c[:, 2] * 1e3, "cp": cp_max_reference(c, S, m, al, CP_MAX_P[name], a)})
                for m, al in CONDS]
        pd.concat(rows).to_csv(work / f"{name}_cpmax.csv", index=False)
        text += (cp_max_lines(name, CP_MAX_P[name], a) + f"case.table = {work / f'{name}_cpmax.csv'}\ncase.unit = mm\n"
                 "case.aliases = Mach = M; AoA = alpha; x = x_mm; y = y_mm; z = z_mm; Cp = cp\n"
                 + contributions(work, name))
    (work / "cpmax.txt").write_text(text)
    run_cp_max_fit.main(str(work / "cpmax.txt"))
    r = json.load(open(work / "cpmax.ntvsp.cp_max_recipe.json"))
    assert r["errors"]["Cp"]["cross_validated"]["rmse"] < 1e-9
    assert r["errors"]["CN"]["fit"]["rmse"] < 1e-9 < r["errors"]["CN"]["method: newt"]["rmse"]
    assert r["stagnation"] == "modified"
    assert os.path.isfile(work / "cpmax_charts" / "Cp_max_factors.png")
    assert os.path.isfile(work / "cpmax_charts" / "parity.png")
    a = 0.45
    (work / "cpmax_apply.txt").write_text(f"work_dir = {work}\ncase = cpmax_applied\nrecipe = "
                                          f"{work / 'cpmax.ntvsp.cp_max_recipe.json'}\n" + cp_max_lines("new", 2.0, a))
    run_apply_cp_max.main(str(work / "cpmax_apply.txt"))
    f = pd.read_csv(work / "cpmax_applied.ntvsp.cp_max_factor.csv").iloc[0]
    assert [f.X_Min, f.Length] == pytest.approx([-a, 2 * a])
    assert [f.C0, f.C1, f.C2] == pytest.approx([1.0, 0.1, 0.0], abs=1e-9)


def test_cp_max_calibration_on_loads(work):
    """Fit To Forces and Moments: reference CL, CD, Cm of the same Newtonian law, integrated by hand, give back the
    factor."""
    from vsp_ntop import reference, run_apply_cp_max, run_cp_max_fit
    sref, cref = 0.0314, 0.2  # write_flight's
    text = (f"work_dir = {work}\ncase = cpmax_loads\nfit_to = loads\ncoefficients = CL;CD;Cm\nmodel = linear\n"
            "basis = 1;x/L\nregression = least_squares\nvalidation = points\nparameters = P\n")
    for name, (a, b) in SHAPES.items():
        c, S = spheroid(a, b)
        data = {k: [] for k in ("Mach", "AoA", "Beta", "CL", "CD", "Cm")}
        for m, al in CONDS:
            cp = cp_max_reference(c, S, m, al, CP_MAX_P[name], a)
            force = -(cp @ S) / sref
            t = np.radians(al)
            data["Mach"].append(m), data["AoA"].append(al), data["Beta"].append(0.0)
            data["CD"].append(force @ [np.cos(t), 0.0, np.sin(t)])
            data["CL"].append(force @ [-np.sin(t), 0.0, np.cos(t)])
            data["Cm"].append(-(cp @ np.cross(c, S))[1] / (sref * cref))
        base = str(work / f"{name}_loads_ref")
        reference.write(base, {k: np.array(v) for k, v in data.items()}, ["CL", "CD", "Cm"],
                        (sref, cref, cref, (0.0, 0.0, 0.0)), "test")
        text += cp_max_lines(name, CP_MAX_P[name], a) + f"case.reference = {base}\n" + contributions(work, name)
    (work / "cpmax_loads.txt").write_text(text)
    run_cp_max_fit.main(str(work / "cpmax_loads.txt"))
    r = json.load(open(work / "cpmax_loads.ntvsp.cp_max_recipe.json"))
    assert r["fit_to"] == "loads" and set(r["errors"]) == {"CL", "CD", "Cm"}
    for e in r["errors"].values():
        assert e["fit"]["rmse"] < 1e-9 < e["method: Newtonian"]["rmse"]
    assert os.path.isfile(work / "cpmax_loads_charts" / "loads_parity.png")
    a = 0.45
    (work / "cpmax_loads_apply.txt").write_text(
        f"work_dir = {work}\ncase = cpmax_loads_applied\nrecipe = {work / 'cpmax_loads.ntvsp.cp_max_recipe.json'}\n"
        + cp_max_lines("new", 2.0, a))
    run_apply_cp_max.main(str(work / "cpmax_loads_apply.txt"))
    f = pd.read_csv(work / "cpmax_loads_applied.ntvsp.cp_max_factor.csv").iloc[0]
    assert [f.C0, f.C1, f.C2] == pytest.approx([1.0, 0.1, 0.0], abs=1e-9)
