"""Reference tables, Aero Fit, its recipe and Base Drag, in Python (no nTop): synthetic methods and a reference built
from a known recipe, which the fit must recover."""
from __future__ import annotations

import csv
import json
import os

import numpy as np
import pytest

from vsp_ntop import aerofit as af
from vsp_ntop import surrogates as sg
from vsp_ntop import reference as rf
from vsp_ntop import run_apply_fit, run_base_drag, run_database, run_fit, run_flight, run_reference
from vsp_ntop.common import DriverError
from vsp_ntop.geometry import wind_axes

MACHS = (1.5, 2.0, 3.0, 4.0)
ALPHAS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
REF = (0.02, 0.16, 0.16, (0.3, 0.0, 0.0))  # Sref, bref, cref, moment point (m)
CONFIGS = {"A": 1.0, "B": 1.4, "C": 0.7, "D": 1.2}  # size factor of each configuration; D is held out
TRUTH = {"CL": [("wedge", "1", 0.85), ("cone", "alpha", 0.03)],
         "CD": [("wedge", "1", 1.1), ("cone", "1", 0.6), (None, "1", 0.004)],
         "Cm": [("wedge", "Mach", 0.2), ("cone", "1", 0.9)]}


def methods(k, mach, alpha):
    """Six wind coefficients (CL, CD, CY, Cl, Cm, Cn) of the two synthetic methods of configuration size ``k``."""
    a = np.radians(alpha)
    s = np.sqrt(mach**2 - 1.0)
    wedge = np.array([4 * a / s * k, 0.01 * k + 4 * a**2 / s * k, 0, 0, -1.2 * a / s * k, 0])
    cone = np.array([k * np.sin(2 * a) * np.cos(a / 2), 0.02 * k / mach, 0, 0, -0.4 * k * np.sin(2 * a), 0])
    return {"wedge": wedge, "cone": cone}


def truth(k, mach, alpha):
    v = methods(k, mach, alpha)
    out = np.zeros(6)
    for c, terms in TRUTH.items():
        j = af.COEFFICIENTS.index(c)
        out[j] = sum(w * af.basis(b, mach, alpha) * (1.0 if m is None else v[m][j]) for m, b, w in terms)
    return out


def settings(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(f"{k} = {v}" if not k.startswith("\n") else k[1:] for k, v in lines) + "\n")
    return path


def flight(work, name, machs=MACHS, alphas=ALPHAS, betas=(0.0,)):
    p = settings(os.path.join(work, name + ".ntvsp.settings.txt"), [
        ("work_dir", work), ("case", name), ("mach", ";".join(map(str, machs))), ("altitude", "0"),
        ("alpha", ";".join(map(str, alphas))), ("beta", ";".join(map(str, betas))), ("sref", REF[0]),
        ("bref", REF[1]), ("cref", REF[2]), ("xref", REF[3][0]), ("yref", REF[3][1]), ("zref", REF[3][2])])
    run_flight.main(p)
    return os.path.join(work, name)


def method_tables(work, fl, k):
    """Coefficient tables (wind axes) of both methods on flight ``fl``: their contribution settings lines."""
    lines = []
    for m in ("wedge", "cone"):
        rows = []
        with open(fl + ".ntvsp.inviscid.csv", newline="") as f:
            for r in csv.DictReader(f):
                M, a, b = float(r["Mach"]), float(r["AoA"]), float(r["Beta"])
                cl, cd, cy, rl, rm, rn = methods(k, M, a)[m]
                rows.append([M, 0.0, a, b, cd, cy, cl, rl, rm, rn, REF[0], REF[1], REF[2], *REF[3]])
        base = f"{fl}_{m}"
        with open(base + ".ntvsp.coefficients.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow("Mach,Altitude,AoA,Beta,CD,CY,CL,Cl,Cm,Cn,Sref,Bref,Cref,Xref,Yref,Zref".split(","))
            w.writerows(rows)
        lines += [("contribution.kind", "coefficients"), ("contribution.name", m), ("contribution.results", base),
                  ("contribution.use", "all"), ("contribution.mach_min", 0), ("contribution.mach_max", 1000),
                  ("contribution.scale", 1)]
    return lines


def reference_table(work, name, k, machs=MACHS, alphas=np.arange(-2.0, 12.5, 1.0), noise=0.0, gain=1.0):
    """A CFD-style table with its own column names (alpha in radians, a moment point 0.1 m further aft); ``gain``
    scales the wedge's weight in CL."""
    rng = np.random.default_rng(1)
    path = os.path.join(work, name + ".csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Mach_Number", "alpha_rad", "Lift_Coefficient", "Drag_Coefficient", "Pitch_Moment"])
        for m in machs:
            for a in alphas:
                v = truth(k, m, a) + noise * rng.standard_normal(6)
                v[0] += (gain - 1.0) * TRUTH["CL"][0][2] * methods(k, m, a)["wedge"][0]
                # move Cm to the table's moment point, 0.1 m aft: Cm' = Cm + (dx x F)_y / cref with F body
                dv, lift, _ = wind_axes(a, 0.0)
                force = v[1] * dv + v[0] * lift
                cm = v[4] + np.cross([-0.1, 0.0, 0.0], force)[1] / REF[2]
                w.writerow([m, np.radians(a), v[0], v[1], cm])
    return path


def import_reference(work, name, path):
    p = settings(os.path.join(work, name + ".ref.txt"), [
        ("work_dir", work), ("case", name), ("table", path),
        ("aliases", "Mach = Mach_Number; AoA = alpha_rad * 57.29577951308232;CL=Lift_Coefficient"
                    ";CD = Drag_Coefficient; Cm = Pitch_Moment"),
        ("sref", REF[0]), ("bref", REF[1]), ("cref", REF[2]), ("xref", REF[3][0] + 0.1), ("yref", 0), ("zref", 0)])
    run_reference.main(p)
    return os.path.join(work, name)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    work = str(tmp_path_factory.mktemp("fit"))
    cases = {}
    for name, k in CONFIGS.items():
        fl = flight(work, "flight_" + name)
        ref = import_reference(work, "ref_" + name, reference_table(work, "cfd_" + name, k))
        cases[name] = {"flight": fl, "reference": ref, "contributions": method_tables(work, fl, k)}
    return work, cases


def case_lines(name, c, database=""):
    out = [("case.name", name), ("case.reference", c["reference"]), ("case.flight", c["flight"] if not database else ""),
           ("case.database", database)]
    return out + ([] if database else c["contributions"])


def run_fit_case(work, cases, name, regression="least_squares", basis="1;alpha;Mach", offsets=1, charts=0, **extra):
    lines = [("work_dir", work), ("case", name), ("basis", basis), ("offsets", offsets), ("regression", regression),
             ("charts", charts)] + list(extra.items())
    for n in ("A", "B", "C"):
        lines += case_lines(n, cases[n])
    run_fit.main(settings(os.path.join(work, name + ".fit.txt"), lines))
    return af.load_recipe(os.path.join(work, name + ".ntvsp.recipe.json"))


def fitted_terms(recipe):
    return {c: m for c, (kind, m) in recipe["models"].items()}


def weights(recipe, c):
    return {(t.method, t.basis): t.weight for t in fitted_terms(recipe)[c]}


# --- reference tables

def test_aliases():
    a = rf.parse_aliases(["CL = Lift_Coefficient", "AoA = a_rad * 57.3; Cn = yaw / -2\nBeta=beta"])
    assert a == {"CL": ("Lift_Coefficient", 1.0), "AoA": ("a_rad", 57.3), "Cn": ("yaw", -0.5), "Beta": ("beta", 1.0)}
    with pytest.raises(DriverError, match="case matters"):
        rf.parse_aliases(["cl = x"])


def test_reference_body_axes(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("M\talpha\tAxial\tNormal\n2\t10\t0.1\t0.5\n")
    data, given = rf.canonical(str(p), rf.parse_aliases(["Mach=M; AoA=alpha; CA=Axial; CN=Normal"]))
    a = np.radians(10)
    assert given == ["CL", "CD"]
    assert data["CL"][0] == pytest.approx(0.5 * np.cos(a) - 0.1 * np.sin(a))
    assert data["CD"][0] == pytest.approx(0.5 * np.sin(a) + 0.1 * np.cos(a))


def test_reference_matches_database(setup):
    """The reference at a flight's conditions equals what Aero Database makes of the same table."""
    work, cases = setup
    ref = rf.Reference(cases["A"]["reference"])
    fl = run_database.Flight(cases["A"]["flight"])
    got = ref.at(fl.conditions, fl.ref)
    part = run_database.Contribution({"kind": "coefficients", "results": cases["A"]["reference"]}, print)
    f, m, ok = part.on(fl.ref, fl.table)
    want = run_database.coefficients(f, m, fl.table["AoA"], fl.table["Beta"])
    assert ok.all()
    np.testing.assert_allclose(got[:, [0, 1, 4]], want[:, [0, 1, 4]], atol=1e-12)
    assert np.isnan(got[:, [2, 3, 5]]).all()
    # and it is the truth at the flight's moment point (the table's alpha grid holds the flight's alphas)
    expect = np.array([truth(1.0, c["Mach"], c["AoA"]) for c in fl.conditions])
    np.testing.assert_allclose(got[:, [0, 1, 4]], expect[:, [0, 1, 4]], atol=1e-12)


def test_reference_interpolates_and_leaves_out(tmp_path):
    work = str(tmp_path)
    path = reference_table(work, "cfd", 1.0, machs=(2.0, 3.0), alphas=np.array([0.0, 5.0, 10.0]))
    ref = rf.Reference(import_reference(work, "r", path))
    conds = [{"Mach": 2.5, "AoA": 2.5, "Beta": 0.0}, {"Mach": 3.5, "AoA": 2.0, "Beta": 0.0},
             {"Mach": 2.0, "AoA": 1.0, "Beta": 4.0}]
    raw = ref.raw(conds)
    corners = [truth(1.0, m, a) for m in (2.0, 3.0) for a in (0.0, 5.0)]
    want_cl = np.mean([c[0] for c in corners])  # bilinear at the cell centre
    assert raw[0, 0] == pytest.approx(want_cl, rel=1e-12)
    assert np.isnan(raw[1]).all() and np.isnan(raw[2]).all()  # outside Mach; beta not in the table


# --- fit

def test_fit_recovers_the_recipe(setup):
    work, cases = setup
    r = run_fit_case(work, cases, "ls")
    for c, terms in TRUTH.items():
        got = weights(r, c)
        for m, b, w in terms:
            assert got.pop((m, b)) == pytest.approx(w, rel=1e-7, abs=1e-9)
        assert all(abs(v) < 1e-7 for v in got.values()), got
        assert r["coefficients"][c]["errors"]["cross_validated"]["rmse"] < 1e-9
    assert set(fitted_terms(r)) == set(TRUTH)  # the tables give CL, CD and Cm only


def test_stepwise_picks_the_true_terms(setup):
    work, cases = setup
    r = run_fit_case(work, cases, "step", regression="stepwise", charts=1)
    for c, terms in TRUTH.items():
        assert set(weights(r, c)) == {(m, b) for m, b, _ in terms}
    charts = os.listdir(os.path.join(work, "step_charts"))
    assert "summary.png" in charts and "CL_selection.png" in charts and "Cm_curves.png" in charts


@pytest.mark.parametrize("regression", ["ridge", "lasso"])
def test_regularized_fits_come_close(setup, regression):
    work, cases = setup
    r = run_fit_case(work, cases, regression, regression=regression, basis="1;alpha", offsets=0)
    e = r["coefficients"]["CL"]["errors"]
    assert e["cross_validated"]["rmse"] < 0.02 * e["sum_of_methods"]["rmse"]


def test_nonnegative_and_max_terms(setup):
    work, cases = setup
    r = run_fit_case(work, cases, "pos", regression="lasso", positive=1, max_terms=2)
    assert all(t.weight >= 0 for ts in fitted_terms(r).values() for t in ts)
    assert all(len(ts) <= 2 for ts in fitted_terms(r).values())


PRIOR = {"shrink": "baseline", "baseline_methods": "wedge; cone"}


def test_strong_ridge_shrinks_to_the_prior(setup):
    work, cases = setup
    for name, extra, want in (("ridge0", {}, 0.0), ("ridge1", PRIOR, 1.0)):
        r = run_fit_case(work, cases, name, regression="ridge", strength=1e4, basis="1;alpha", offsets=0, **extra)
        w = weights(r, "CL")
        assert w.get(("wedge", "1"), 0.0) == pytest.approx(want, abs=1e-3)
        assert w.get(("cone", "1"), 0.0) == pytest.approx(want, abs=1e-3)
        assert abs(w.get(("cone", "alpha"), 0.0)) < 1e-3


def test_stepwise_starts_from_the_prior():
    """A reference equal to the prior's sum: no term added, the recipe is the prior."""
    rng = np.random.default_rng(3)
    X = rng.uniform(0.5, 2.0, (40, 4))
    w0 = np.array([1.0, 0.0, 1.0, 0.0])
    terms = [af.Term(m, "1") for m in "abcd"]
    f = af.fit(X, X @ w0, terms, af.folds(np.zeros(40), "points"), "stepwise", prior=w0)
    assert f.path["chosen"] == 0
    assert {t.method: t.weight for t in f.terms} == pytest.approx({"a": 1.0, "c": 1.0})
    assert np.max(np.abs(f.cross_validated - X @ w0)) < 1e-12


@pytest.mark.parametrize("regression", ["least_squares", "ridge", "lasso", "stepwise"])
def test_nonnegative_with_a_prior(setup, regression):
    work, cases = setup
    r = run_fit_case(work, cases, "pp_" + regression, regression=regression, positive=1, **PRIOR)
    assert all(t.weight >= -1e-12 for ts in fitted_terms(r).values() for t in ts)


def test_prior_adds_the_constant_term(setup):
    work, cases = setup
    r = run_fit_case(work, cases, "pa", regression="ridge", strength=1e4, basis="alpha", offsets=0, **PRIOR)
    assert weights(r, "CD")[("wedge", "1")] == pytest.approx(1.0, abs=1e-3)


def test_baseline_names_a_contribution(setup):
    """Baseline Methods must be contribution Names; empty means every method."""
    work, cases = setup
    with pytest.raises(DriverError, match="baseline method"):
        run_fit_case(work, cases, "pbad", shrink="baseline", baseline_methods="nope")
    every = run_fit_case(work, cases, "pall", regression="ridge", strength=1e4, basis="alpha", offsets=0,
                         shrink="baseline", baseline_methods="")
    assert weights(every, "CD") == pytest.approx(weights(run_fit_case(
        work, cases, "pnamed", regression="ridge", strength=1e4, basis="alpha", offsets=0, **PRIOR), "CD"))


@pytest.mark.parametrize("model", ["linear", "kriging"])
def test_residual_keeps_the_methods(setup, model):
    """Fit Inputs Residual: the methods at weight 1 plus a model of the rest from Mach and alpha alone; applying
    reproduces the fit."""
    work, cases = setup
    name = "res_" + model
    r = run_fit_case(work, cases, name, model=model, inputs="residual", basis="1;alpha;Mach;sin(alpha)")
    if model == "linear":
        w = weights(r, "CL")
        assert w[("wedge", "1")] == 1.0 and w[("cone", "1")] == 1.0
        assert {k for k in w if k[0] is not None} == {("wedge", "1"), ("cone", "1")}
    else:
        assert r["coefficients"]["CL"]["state"]["trend"] == ["1"]
        assert r["coefficients"]["CL"]["state"]["prior"] == ["wedge", "cone"]
    e = r["coefficients"]["CL"]["errors"]
    assert e["fit"]["rmse"] < e["sum_of_methods"]["rmse"]
    assert set(af.needed_methods(r)) == {"wedge", "cone"}
    fitted = {(q["Mach"], q["AoA"]): q["Fit"] for q in run_database.read_table(
        os.path.join(work, name + ".ntvsp.fit_points.csv")) if q["Case"] == "A" and q["Coefficient"] == "CL"}
    for q in apply_to_d(work, cases, name, name + "_applied_a", config="A"):
        assert q["CL"] == pytest.approx(fitted[(q["Mach"], q["AoA"])], rel=1e-9, abs=1e-12)


def test_physics_basis():
    a = np.array([0.0, 30.0, -30.0])
    assert af.basis("sin(alpha)", [2.0] * 3, a) == pytest.approx([0.0, 0.5, -0.5])
    assert af.basis("sin(alpha)|sin(alpha)|", [2.0] * 3, a) == pytest.approx([0.0, 0.25, -0.25])
    assert af.basis("1/sqrt(|Mach^2-1|)", [0.6, 1.0, 2.0], a) == pytest.approx([1.25, 1 / 0.3, 1 / np.sqrt(3.0)])


def test_holdout_validates_a_fifth(setup):
    """80/20 holdout: one split, the held-out fifth carries the validated values, the rest none."""
    tr, te = af.folds(np.zeros(50), "holdout")[0]
    assert len(te) == 10 and len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == 50
    work, cases = setup
    r = run_fit_case(work, cases, "hold", validation="holdout")
    rows = [q for q in run_database.read_table(os.path.join(work, "hold.ntvsp.fit_points.csv"))
            if q["Coefficient"] == "CL"]
    held = np.isfinite([q["Cross_Validated"] for q in rows])
    assert 0.15 < held.mean() < 0.25
    assert np.isfinite(r["coefficients"]["CL"]["errors"]["cross_validated"]["rmse"])


def test_pre_run_database_gives_the_same_fit(setup):
    work, cases = setup
    lines = [("work_dir", work), ("case", "dbfit"), ("basis", "1;alpha;Mach"), ("offsets", 1), ("charts", 0)]
    for n in ("A", "B", "C"):
        db = settings(os.path.join(work, f"db_{n}.ntvsp.settings.txt"), [("work_dir", work), ("case", f"db_{n}"),
                                                          ("flight", cases[n]["flight"])] + cases[n]["contributions"])
        run_database.main(db)
        lines += case_lines(n, cases[n], database=os.path.join(work, f"db_{n}"))
    run_fit.main(settings(os.path.join(work, "dbfit.fit.txt"), lines))
    a = af.load_recipe(os.path.join(work, "dbfit.ntvsp.recipe.json"))
    b = run_fit_case(work, cases, "ls2")
    for c in TRUTH:
        assert weights(a, c) == pytest.approx(weights(b, c), rel=1e-9, abs=1e-12)


def test_apply_on_a_new_configuration(setup):
    work, cases = setup
    run_fit_case(work, cases, "ls3")
    d = cases["D"]
    run_apply_fit.main(settings(os.path.join(work, "apply.txt"), [
        ("work_dir", work), ("case", "applied"), ("recipe", os.path.join(work, "ls3.ntvsp.recipe.json"))]
        + case_lines("D", d)))
    rows = run_database.read_table(os.path.join(work, "applied.ntvsp.coefficients.csv"))
    for r in rows:
        want = truth(CONFIGS["D"], r["Mach"], r["AoA"])
        assert [r["CL"], r["CD"], r["Cm"]] == pytest.approx(want[[0, 1, 4]], abs=1e-9)
        assert r["CY"] == 0.0 and r["Cl"] == 0.0  # not fitted: the sum of the methods (zero here)


def test_apply_needs_the_trained_methods(setup):
    work, cases = setup
    run_fit_case(work, cases, "ls4")
    lines = case_lines("D", cases["D"])
    lines = [(k, "other" if (k == "contribution.name" and v == "cone") else v) for k, v in lines]
    with pytest.raises(DriverError, match="needs methods cone"):
        run_apply_fit.main(settings(os.path.join(work, "apply2.txt"), [
            ("work_dir", work), ("case", "applied2"), ("recipe", os.path.join(work, "ls4.ntvsp.recipe.json"))] + lines))


# --- geometry parameters and Hierarchical Bayes: the wedge's CL weight varies with a parameter P

GAIN_P = {"A": 1.0, "B": 3.0, "C": 2.0, "D": 2.5}


def gain(p):
    return 1.0 + 0.2 * (p - 2.0)


@pytest.fixture(scope="module")
def varied(tmp_path_factory, setup):
    work, cases = setup
    work = str(tmp_path_factory.mktemp("varied"))
    out = {}
    for n, c in cases.items():
        ref = import_reference(work, "ref_" + n, reference_table(work, "cfd_" + n, CONFIGS[n], gain=gain(GAIN_P[n])))
        out[n] = {**c, "reference": ref, "params": [("case.param_names", "P"), ("case.param_values", GAIN_P[n])]}
    return work, out


def varied_fit(work, cases, name, **extra):
    lines = [("work_dir", work), ("case", name), ("basis", "1;alpha;Mach"), ("offsets", 1), ("charts", 0),
             ("coefficients", "CL")] + list(extra.items())
    for n in ("A", "B", "C"):
        lines += case_lines(n, cases[n])[:4] + cases[n]["params"] + cases[n]["contributions"]
    run_fit.main(settings(os.path.join(work, name + ".fit.txt"), lines))
    return os.path.join(work, name + ".ntvsp.recipe.json")


def varied_apply(work, cases, recipe, name, known=""):
    d = cases["D"]
    run_apply_fit.main(settings(os.path.join(work, name + ".txt"), [
        ("work_dir", work), ("case", name), ("recipe", recipe)] + case_lines("D", d)[:4] + d["params"]
        + [("case.known", known)] + d["contributions"]))
    rows = run_database.read_table(os.path.join(work, name + ".ntvsp.coefficients.csv"))
    want = np.array([truth(CONFIGS["D"], r["Mach"], r["AoA"])[0] + (gain(GAIN_P["D"]) - 1.0) * TRUTH["CL"][0][2]
                     * methods(CONFIGS["D"], r["Mach"], r["AoA"])["wedge"][0] for r in rows])
    return np.array([r["CL"] for r in rows]), want


def test_geometry_parameter_term(varied):
    work, cases = varied
    plain = varied_fit(work, cases, "nop")
    got, want = varied_apply(work, cases, plain, "nop_applied")
    assert np.abs(got - want).max() > 1e-3  # without P the weight cannot follow the configuration
    with_p = varied_fit(work, cases, "withp", parameters="P", charts=1)
    assert os.path.isfile(os.path.join(work, "withp_charts", "CL_terms.png"))
    r = af.load_recipe(with_p)
    assert r["parameters"]["P"][:2] == pytest.approx([2.0, np.std([1.0, 3.0, 2.0])])
    w = {(t.method, t.basis, t.parameter): t.weight for t in r["models"]["CL"][1]}
    assert w[("wedge", "1", "P")] == pytest.approx(0.85 * 0.2 * r["parameters"]["P"][1], rel=1e-6)
    got, want = varied_apply(work, cases, with_p, "withp_applied")
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_parameter_must_be_given(varied):
    work, cases = varied
    with pytest.raises(DriverError, match="geometry parameter Q is not given"):
        varied_fit(work, cases, "noq", parameters="Q")
    recipe = varied_fit(work, cases, "withp2", parameters="P")
    d = {**cases["D"], "params": []}
    with pytest.raises(DriverError, match="needs geometry parameters P"):
        varied_apply(work, {"D": d}, recipe, "noparam")


def test_bayes_learns_the_spread_and_updates(varied):
    """Without P, the configurations' wedge weights differ: the spread is learned, and a few known points of the
    new configuration pull its prediction to the truth."""
    work, cases = varied
    recipe = varied_fit(work, cases, "bayes", model="bayes", basis="1;alpha", offsets=0, reveal=3, charts=1)
    charts = sorted(os.listdir(os.path.join(work, "bayes_charts")))
    assert charts == ["CL_configurations.png", "CL_curves.png", "CL_parity.png", "CL_terms.png", "summary.png"]
    st = af.load_recipe(recipe)["models"]["CL"][1]
    spread = {af.Term(**t).label(): np.sqrt(d) for t, d in zip(st["random"], st["D"])}
    assert spread["wedge"] > 0.05 and spread["cone x alpha"] < 0.1 * spread["wedge"]
    known = import_reference(work, "known_D", reference_table(work, "few_D", CONFIGS["D"], machs=(2.0,),
                                                              alphas=(4.0, 6.0, 8.0), gain=gain(GAIN_P["D"])))
    prior, want = varied_apply(work, cases, recipe, "bayes_prior")
    sd_prior = run_database.frame(os.path.join(work, "bayes_prior.ntvsp.fit_sd.csv"))["CL"].to_numpy()
    post, _ = varied_apply(work, cases, recipe, "bayes_post", known)
    sd_post = run_database.frame(os.path.join(work, "bayes_post.ntvsp.fit_sd.csv"))["CL"].to_numpy()
    e0, e1 = np.sqrt(np.mean((prior - want) ** 2)), np.sqrt(np.mean((post - want) ** 2))
    assert e1 < 0.05 * e0
    assert np.median(sd_post) < 0.5 * np.median(sd_prior)
    with_p = varied_fit(work, cases, "bayes_p", model="bayes", basis="1;alpha", offsets=0, parameters="P")
    got, want = varied_apply(work, cases, with_p, "bayes_p_applied")
    np.testing.assert_allclose(got, want, atol=1e-6)  # P explains the spread: the family mean is the truth


def test_recipe_is_plain_json(setup):
    work, cases = setup
    run_fit_case(work, cases, "ls5")
    doc = json.load(open(os.path.join(work, "ls5.ntvsp.recipe.json")))
    assert doc["format"] == af.FORMAT and doc["methods"] == ["wedge", "cone"]
    assert {t["basis"] for t in doc["coefficients"]["CL"]["terms"]} <= set(af.BASIS)


# --- kriging and PySR

def apply_to_d(work, cases, recipe, case, contributions=True, config="D"):
    """Apply ``recipe`` to configuration D (or ``config``): its rows (with or without its methods)."""
    lines = case_lines(config, cases[config])
    if not contributions:
        lines = [(k, v) for k, v in lines if not k.startswith("contribution.")]
    run_apply_fit.main(settings(os.path.join(work, case + ".txt"), [
        ("work_dir", work), ("case", case), ("recipe", os.path.join(work, recipe + ".ntvsp.recipe.json"))] + lines))
    return run_database.read_table(os.path.join(work, case + ".ntvsp.coefficients.csv"))


def error_on_d(rows, j, c):
    want = np.array([truth(CONFIGS["D"], r["Mach"], r["AoA"])[j] for r in rows])
    return float(np.sqrt(np.mean((np.array([r[c] for r in rows]) - want) ** 2)))


def test_kriging_interpolates():
    """Ordinary kriging of a smooth function of Mach and alpha: near exact at held-out points, the trend a constant."""
    rng = np.random.default_rng(0)
    cond = {"Mach": rng.uniform(1.5, 4.0, 40), "AoA": rng.uniform(0.0, 10.0, 40), "Beta": np.zeros(40)}
    f = lambda c: np.sin(np.radians(c["AoA"])) * 2.0 / np.sqrt(c["Mach"] ** 2 - 1.0)  # noqa: E731
    state = sg.kriging_fit(cond, {}, f(cond))
    test = {"Mach": np.array([2.2, 3.1]), "AoA": np.array([3.3, 7.7]), "Beta": np.zeros(2)}
    assert sg.kriging_predict(state, test, {}) == pytest.approx(f(test), rel=2e-3)
    assert state["inputs"] == ["Mach", "AoA"] and state["trend"] == ["1"]


def test_kriging_with_methods(setup):
    """Universal kriging: the methods as trend terms, the correlated residual on top; transfers to configuration D."""
    work, cases = setup
    r = run_fit_case(work, cases, "kr", model="kriging", validation="configuration", charts=1)
    assert {"CL_kriging.png", "CL_parity.png", "CL_curves.png", "summary.png"} <= set(os.listdir(
        os.path.join(work, "kr_charts")))
    for c, j in (("CL", 0), ("CD", 1), ("Cm", 4)):
        e = r["coefficients"][c]["errors"]
        assert r["coefficients"][c]["model"] == "kriging"
        assert e["cross_validated"]["rmse"] < 0.05 * e["sum_of_methods"]["rmse"], (c, e)
    rows = apply_to_d(work, cases, "kr", "kr_applied")
    for c, j in (("CL", 0), ("CD", 1), ("Cm", 4)):
        want = np.array([truth(CONFIGS["D"], q["Mach"], q["AoA"])[j] for q in rows])
        assert error_on_d(rows, j, c) < 0.02 * np.std(want)


def test_kriging_prior_leaves_the_trend(setup):
    work, cases = setup
    r = run_fit_case(work, cases, "krp", model="kriging", **PRIOR)
    state = r["coefficients"]["CL"]["state"]
    assert state["trend"] == ["1"] and state["prior"] == ["wedge", "cone"]


def test_reference_only_needs_no_methods(setup):
    """Fit Inputs Reference Only: linear offsets x basis or kriging on Mach and alpha; applying needs only the flight."""
    work, cases = setup
    for model in ("linear", "kriging"):
        name = "ro_" + model
        r = run_fit_case(work, cases, name, model=model, inputs="reference")
        assert af.needed_methods(r) == []
        if model == "linear":
            assert all(t.method is None for ts in fitted_terms(r).values() for t in ts)
        rows = apply_to_d(work, cases, name, name + "_applied", contributions=False)
        assert len(rows) == len(MACHS) * len(ALPHAS) and np.isfinite([q["CL"] for q in rows]).all()


def test_pysr_beats_the_sum(setup):
    """PySR over the methods (a short search): CD better than the methods' sum, held out and on configuration D; the
    recipe's equation reproduces the fit."""
    work, cases = setup
    r = run_fit_case(work, cases, "sr", model="pysr", coefficients="CD", validation="configuration",
                     pysr_iterations=15, charts=1)
    assert os.path.isfile(os.path.join(work, "sr_charts", "CD_pysr.png"))
    e = r["coefficients"]["CD"]["errors"]
    assert e["cross_validated"]["rmse"] < 0.5 * e["sum_of_methods"]["rmse"], e
    assert set(af.needed_methods(r)) <= {"wedge", "cone"}
    rows = apply_to_d(work, cases, "sr", "sr_applied")
    sums = [{"Mach": q["Mach"], "AoA": q["AoA"], "CD": sum(methods(CONFIGS["D"], q["Mach"], q["AoA"])[m][1] for m in ("wedge", "cone"))} for q in rows]
    assert error_on_d(rows, 1, "CD") < 0.5 * error_on_d(sums, 1, "CD")
    fitted = {(q["Mach"], q["AoA"]): q["Fit"] for q in run_database.read_table(
        os.path.join(work, "sr.ntvsp.fit_points.csv")) if q["Case"] == "A"}
    for q in apply_to_d(work, cases, "sr", "sr_applied_a", config="A"):
        assert q["CD"] == pytest.approx(fitted[(q["Mach"], q["AoA"])], rel=1e-9)


# --- base drag

def test_base_cp():
    assert run_base_drag.base_cp([0.5, 2.0], "fleeman") == pytest.approx([-(0.12 + 0.13 * 0.25), -0.125])
    assert run_base_drag.base_cp([2.0], "gabeaud") == pytest.approx([-0.25])
    assert run_base_drag.base_cp([2.0], "vacuum") == pytest.approx([-2.0 / (1.4 * 4.0)])
    assert run_base_drag.base_cp([1.5, 9.0], "table", ([1.0, 2.0], [-0.3, -0.2])) == pytest.approx([-0.25, -0.2])
    with pytest.raises(DriverError, match="supersonic only"):
        run_base_drag.base_cp([0.8], "gabeaud")


def test_base_drag_in_a_database(tmp_path):
    work = str(tmp_path)
    fl = flight(work, "fl", machs=(2.0,), alphas=(0.0, 10.0))
    run_base_drag.main(settings(os.path.join(work, "bd.txt"), [
        ("work_dir", work), ("case", "base"), ("flight", fl), ("base_area", 0.005), ("method", "gabeaud"),
        ("base_x", 1.0), ("base_y", 0.0), ("base_z", -0.02)]))
    run_database.main(settings(os.path.join(work, "db.txt"), [
        ("work_dir", work), ("case", "db"), ("flight", fl), ("contribution.kind", "coefficients"),
        ("contribution.name", "Base"), ("contribution.results", os.path.join(work, "base"))]))
    rows = run_database.read_table(os.path.join(work, "db.ntvsp.database.csv"))
    ca = 0.25 * 0.005 / REF[0]
    for r in rows:
        a = np.radians(r["AoA"])
        assert r["CA"] == pytest.approx(ca) and r["CN"] == pytest.approx(0.0, abs=1e-15)
        assert r["CD"] == pytest.approx(ca * np.cos(a)) and r["CL"] == pytest.approx(-ca * np.sin(a))
        assert r["Cm"] == pytest.approx(-0.02 * ca / REF[2])  # (r x F)_y = dz Fx, base 0.02 m below the moment point
