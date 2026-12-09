"""Aero Fit recipes. Linear: each coefficient C = sum over terms of weight x basis(Mach, alpha) x C_method (an offset
term has no method: weight x basis). Kriging and PySR: see surrogates.py."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

import numpy as np
from numba import njit
from scipy.optimize import lsq_linear, nnls

from . import bayes
from . import surrogates as sg
from .common import DriverError
from .geometry import compressibility

COEFFICIENTS = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
BASIS = ("1", "alpha", "alpha^2", "Mach", "Mach^2", "sqrt(Mach^2-1)", "sin(alpha)", "sin(alpha)|sin(alpha)|",
         "1/sqrt(|Mach^2-1|)")  # alpha in degrees
REGRESSIONS = ("least_squares", "ridge", "lasso", "stepwise")
MODELS = ("linear", "pysr", "kriging", "bayes")
INPUTS = ("methods", "reference", "residual")  # methods as inputs; the reference alone; reference minus the baseline
STRENGTHS = np.logspace(-6, 1, 36)  # relative regularization strengths searched by cross-validation
PARSIMONY = 0.01  # stepwise keeps the fewest terms within 1% of the best cross-validated error
FORMAT = "ntvsp-aero-fit"


def basis(name, mach, alpha):
    mach, alpha = np.asarray(mach, float), np.asarray(alpha, float)
    if name == "1":
        return np.ones_like(mach)
    if name == "alpha":
        return alpha
    if name == "alpha^2":
        return alpha**2
    if name == "Mach":
        return mach
    if name == "Mach^2":
        return mach**2
    if name == "sqrt(Mach^2-1)":
        return np.sqrt(np.maximum(mach**2 - 1.0, 0.0))  # 0 subsonic
    if name == "sin(alpha)":
        return np.sin(np.radians(alpha))
    if name == "sin(alpha)|sin(alpha)|":
        s = np.sin(np.radians(alpha))
        return s * np.abs(s)
    if name == "1/sqrt(|Mach^2-1|)":
        return compressibility(mach)
    raise DriverError(f"unknown basis function {name}: expected one of {', '.join(BASIS)}")


@dataclass
class Term:
    method: str | None  # None: an offset term
    basis: str
    weight: float = 0.0
    parameter: str | None = None  # a geometry parameter multiplying the term

    def label(self):
        b = "" if self.basis == "1" else self.basis
        out = ("offset" if self.method is None else self.method) + (f" x {b}" if b else "")
        return out + (f" x {self.parameter}" if self.parameter else "")

    def column(self, values, columns, params):
        v = columns[self.basis] * (1.0 if self.method is None else values[self.method])
        return v * params[self.parameter] if self.parameter else v


def design(values, columns, methods, bases, offsets, prior=(), params=None):
    """Columns basis x method value (methods with nonzero values only), then offsets, each also times every geometry
    parameter: (X, terms, w0). ``values``: method -> array; ``columns``: basis name -> array; ``params``: parameter ->
    array. ``prior``: methods whose constant term starts at weight 1 (w0; the term is added if basis 1 is off)."""
    n = len(next(iter(columns.values())))
    cols, terms, w0 = [], [], []
    for m in methods:
        v = values[m]
        if not np.any(v):
            continue
        for b in bases + (["1"] if m in prior and "1" not in bases else []):
            cols.append((columns[b] if b in columns else np.ones(n)) * v)
            terms.append(Term(m, b))
            w0.append(1.0 if m in prior and b == "1" else 0.0)
    if offsets:
        for b in bases:
            cols.append(columns[b])
            terms.append(Term(None, b))
            w0.append(0.0)
    for p, v in (params or {}).items():
        for i in range(len(terms) if p else 0):
            if terms[i].parameter is None:
                cols.append(cols[i] * v)
                terms.append(Term(terms[i].method, terms[i].basis, parameter=p))
                w0.append(0.0)
    keep = [i for i, c in enumerate(cols) if np.any(c)]
    X = np.column_stack([cols[i] for i in keep]) if keep else np.zeros((n, 0))
    return X, [terms[i] for i in keep], np.array([w0[i] for i in keep])


def aero_columns(bases, mach, alpha):
    """basis name -> basis(name, Mach, alpha) for ``bases`` and the constant."""
    return {b: basis(b, mach, alpha) for b in set(bases) | {"1"}}


def folds(groups, mode, k=5, holdout=0.2):
    """(train, test) index pairs: one per group (leave one configuration out), k shuffled folds (points), or one
    random split holding out a ``holdout`` share of the points (holdout); rows in no test set are not validated."""
    groups = np.asarray(groups)
    n = len(groups)
    labels = list(dict.fromkeys(groups.tolist()))
    if mode == "configuration" and len(labels) >= 2:
        return [(np.flatnonzero(groups != g), np.flatnonzero(groups == g)) for g in labels]
    order = np.random.default_rng(0).permutation(n)
    if mode == "holdout" and n >= 2:
        test = np.sort(order[:max(1, int(round(holdout * n)))])
        return [(np.setdiff1d(order, test), test)]
    parts = np.array_split(order, min(k, n))
    return [(np.setdiff1d(order, p), np.sort(p)) for p in parts if len(p)]


def metrics(y, p):
    """RMS, R^2 and largest error of ``p`` against ``y`` where ``p`` is not NaN (a holdout's untested rows)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    keep = ~np.isnan(p)
    if not keep.any():
        return {"rmse": float("nan"), "max_error": float("nan"), "r2": float("nan")}
    p, y = p[keep], y[keep]
    r = p - y
    ss = np.sum((y - np.mean(y)) ** 2)
    return {"rmse": float(np.sqrt(np.mean(r**2))), "max_error": float(np.max(np.abs(r))),
            "r2": float(1.0 - np.sum(r**2) / ss) if ss > 0 else float("nan")}


# --- solvers on scaled columns; ``lower``: None (unbounded) or each weight's lower bound

def _lsq(X, y, lower):
    if X.shape[1] == 0:
        return np.zeros(0)
    if lower is None:
        return np.linalg.lstsq(X, y, rcond=None)[0]
    if not np.any(lower):
        return nnls(X, y, maxiter=50 * X.shape[1] + 100)[0]
    return lsq_linear(X, y, bounds=(lower, np.inf), method="bvls").x


def _ridge(X, y, strength, lower):
    k = X.shape[1]
    if lower is None:
        return np.linalg.solve(X.T @ X + strength * len(y) * np.eye(k), X.T @ y)
    return _lsq(np.vstack([X, np.sqrt(strength * len(y)) * np.eye(k)]), np.concatenate([y, np.zeros(k)]), lower)


def _lasso(X, y, strength, lower):
    if lower is None or not np.any(lower):
        from sklearn.linear_model import Lasso
        return Lasso(alpha=strength, fit_intercept=False, positive=lower is not None, max_iter=100000,
                     tol=1e-10).fit(X, y).coef_
    return _bounded_lasso(np.ascontiguousarray(X.T, float), np.asarray(y, float), float(strength),
                          np.asarray(lower, float))


@njit(cache=True)
def _bounded_lasso(XT, y, strength, lower):
    """Coordinate descent on sklearn's objective |y - Xw|^2 / 2n + strength |w|_1 with w >= lower (X transposed)."""
    k, n = XT.shape
    w = np.maximum(np.zeros(k), lower)
    r = y - XT.T @ w
    z = np.sum(XT**2, axis=1) / n
    for _ in range(100000):
        step = 0.0
        for j in range(k):
            if z[j] == 0.0:
                continue
            rho = XT[j] @ r / n + z[j] * w[j]
            new = max(np.sign(rho) * max(abs(rho) - strength, 0.0) / z[j], lower[j])
            if new != w[j]:
                r -= XT[j] * (new - w[j])
                step = max(step, abs(new - w[j]))
                w[j] = new
        if step < 1e-10:
            break
    return w


def _oof(X, y, splits, solve):
    """Out-of-fold predictions (NaN where no fold tests the row)."""
    p = np.full_like(y, np.nan)
    for train, test in splits:
        p[test] = X[test] @ solve(X[train], y[train])
    return p


@dataclass
class Fit:
    terms: list
    fitted: np.ndarray  # predictions on the training rows
    cross_validated: np.ndarray  # out-of-fold predictions with the chosen terms and strength
    path: dict  # the selection: x (strengths or term counts), cv and train errors, chosen x
    note: str = ""
    kind: str = "linear"
    state: dict | None = None  # kriging or PySR: the model


def model_inputs(kind, base, params=None):
    """Kriging's or PySR's inputs: ``base`` plus the geometry parameters (PySR: names made identifiers)."""
    params = params or {}
    if kind == "kriging":
        return {**base, **params}
    return {**base, **{"g_" + re.sub(r"\W", "_", p): v for p, v in params.items()}}


def aero_inputs(kind, cond, params=None):
    """A model's inputs from the conditions (Mach, AoA, Beta in degrees): kriging takes them as they are, PySR the
    physics-shaped features (angles in radians); and the geometry parameters."""
    if kind != "pysr":
        return model_inputs(kind, dict(cond), params)
    a = np.radians(cond["AoA"])
    s = np.sin(a)
    return model_inputs(kind, {"Mach": cond["Mach"], "alpha": a, "sin_alpha": s, "crossflow": s * np.abs(s),
                               "pg": compressibility(cond["Mach"]), "sideslip": np.radians(cond["Beta"])}, params)


def surrogate_predict(kind, state, inputs, values):
    """Kriging or PySR: the baseline methods' sum plus the model. ``inputs``: the model's inputs (name -> array);
    ``values``: method name -> values."""
    n = len(next(iter(inputs.values())))
    base = sum((values[m] for m in state["prior"]), np.zeros(n))
    model = sg.kriging_predict if kind == "kriging" else sg.pysr_predict
    return base + model(state, inputs, values)


def fit_surrogate(kind, inputs, values, used, prior, y, splits, complexity=20, iterations=40):
    """Kriging or PySR on ``y`` minus the ``prior`` methods' sum. ``used`` methods (of ``values``, name -> array) enter
    the model: kriging trend terms (the prior ones excluded) or PySR inputs."""
    base = sum((values[m] for m in prior), np.zeros(len(y)))
    terms = [m for m in used if kind != "kriging" or m not in prior]

    def train(rows):
        c = {k: v[rows] for k, v in inputs.items()}
        u = {m: values[m][rows] for m in terms}
        if kind == "kriging":
            state = sg.kriging_fit(c, u, y[rows] - base[rows])
        else:
            state = sg.pysr_fit(c, u, y[rows] - base[rows], complexity, iterations)
        return {**state, "prior": list(prior)}

    def predict(state, rows):
        return surrogate_predict(kind, state, {k: v[rows] for k, v in inputs.items()},
                                 {m: v[rows] for m, v in values.items()})

    every = np.arange(len(y))
    state = train(every)
    oof = np.full_like(y, np.nan)
    for tr, te in splits:
        oof[te] = predict(train(tr), te)
    return Fit([], predict(state, every), oof, {}, "", kind, state)


def fit_model(y, values, columns, inputs, splits, settings, log=print, label="", groups=None, params=None):
    """One target ``y`` by ``settings`` (model, inputs, shrink, baseline, basis, offsets, regression, strength,
    max_terms, positive, pysr_complexity, pysr_iterations, reveal). ``values``: method -> array (the zero ones are left
    out); ``columns``: basis name -> array (linear, bayes); ``inputs``: the surrogates' inputs (name -> array);
    ``groups``: each row's configuration (bayes); ``params``: geometry parameter -> array (linear, bayes).
    Fit Inputs: methods (they enter the model; Shrink Toward Baseline starts from the baseline's sum), reference (Mach,
    alpha, ... alone), residual (y minus the baseline's sum, modelled without the methods). The baseline: the named
    Baseline Methods, or every method."""
    mode, kind = settings["inputs"], settings["model"]
    methods = [m for m, v in values.items() if np.any(v)] if mode != "reference" else []
    named = settings["baseline"]
    missing = [m for m in named if m not in methods]
    if missing and mode != "reference":
        log(f"{label}: baseline method {', '.join(missing)} gives no {label}; left out")
    baseline = [m for m in named if m in methods] if named else list(methods)
    shrink = settings["shrink"] and mode == "methods" and kind != "bayes"
    if settings["shrink"] and not shrink:
        log(f"{label}: note: Shrink Toward applies to Fit Inputs Method Contributions, and not to Hierarchical Bayes")
    prior = baseline if shrink or mode == "residual" else []
    if kind in ("pysr", "kriging"):
        return fit_surrogate(kind, inputs, values, methods if mode == "methods" else [], prior, y, splits,
                             settings["pysr_complexity"], settings["pysr_iterations"])
    if mode == "methods":
        X, terms, w0 = design(values, columns, methods, settings["basis"], settings["offsets"], prior, params)
        if not terms:
            return None
    else:
        X, terms, w0 = design({}, columns, [], settings["basis"], True, params=params)
    base = sum((values[m] for m in baseline), np.zeros(len(y))) if mode == "residual" else np.zeros(len(y))
    if kind == "bayes":
        f = fit_bayes(X, terms, y - base, np.asarray(groups), splits, settings.get("reveal", 0))
    else:
        lin = (settings["regression"], settings["strength"], settings["max_terms"], settings["positive"])
        f = fit(X, y - base, terms, splits, *lin, w0 if shrink else None)
    if mode == "residual":
        add = [Term(m, "1", 1.0) for m in baseline]
        if kind == "bayes":
            f.state["baseline"] = [asdict(t) for t in add]
        else:
            f.terms += add
        f.fitted, f.cross_validated = f.fitted + base, f.cross_validated + base
    return f


def fit_bayes(X, terms, y, groups, splits, reveal):
    """Hierarchical Bayes (bayes.py): fixed effects every term, random effects the terms without a parameter."""
    z = [i for i, t in enumerate(terms) if t.parameter is None]
    state = bayes.fit(X, X[:, z], y, groups)
    fixed = [Term(t.method, t.basis, float(w), t.parameter) for t, w in zip(terms, state["beta"])]
    state.update({"fixed": [asdict(t) for t in fixed], "random": [asdict(terms[i]) for i in z], "baseline": [],
                  "reveal": int(reveal)})
    labels, u, sd = bayes.random_effects(state, X, X[:, z], y, groups)
    state["configurations"] = {"groups": labels.tolist(), "deviation": u.tolist(), "sd": sd.tolist()}
    fitted = bayes.in_sample(state, X, X[:, z], y, groups)
    cv = bayes.cross_validate(X, X[:, z], y, groups, splits, reveal)
    return Fit(fixed, fitted, cv, {}, f"EM: {state['iterations']} iterations", "bayes", state)


def bayes_terms(state):
    return [Term(**t) for t in state["fixed"]], [Term(**t) for t in state["random"]], [Term(**t) for t in
                                                                                      state["baseline"]]


def bayes_predict(state, values, columns, params, known=None, y=None):
    """(mean, standard deviation) of a Hierarchical Bayes model for one configuration, updated by its ``known`` rows
    of ``y`` (none: the family's prior)."""
    fixed, random, baseline = bayes_terms(state)
    X = np.column_stack([t.column(values, columns, params) for t in fixed])
    Z = np.column_stack([t.column(values, columns, params) for t in random])
    base = sum((t.column(values, columns, params) for t in baseline), np.zeros(len(X)))
    k = np.asarray(known if known is not None else [], int)
    mean, sd = bayes.posterior(state, X, Z, X[k], Z[k], None if y is None else y[k] - base[k])
    return mean + base, sd


def describe(fit):
    if fit.kind == "bayes":
        st = fit.state
        spread = ", ".join(f"{Term(**t).label()} {np.sqrt(d):.3g}" for t, d in zip(st["random"], st["D"]))
        return (" + ".join(f"{t.weight:.4g} x {t.label()}" for t in fit.terms)
                + f"; configuration spread (SD) {spread}; scatter {np.sqrt(st['sigma2']):.3g}")
    if fit.kind == "kriging":
        return sg.describe_kriging(fit.state)
    if fit.kind == "pysr":
        return sg.describe_pysr(fit.state)
    return " + ".join(f"{t.weight:.4g} x {t.label()}" for t in fit.terms)


def fit(X, y, terms, splits, regression="least_squares", strength=0.0, max_terms=0, positive=False, prior=None):
    """Weights of ``terms`` for ``y`` ~ X w, chosen as the regression asks; errors are RMS in units of y.
    ``prior`` (weights w0): fit the deviation from X w0 instead, so ridge and lasso shrink toward w0 and stepwise
    starts from it (0 terms = w0); Nonnegative bounds w0 + deviation."""
    if regression not in REGRESSIONS:
        raise DriverError(f"regression = {regression}: expected one of {', '.join(REGRESSIONS)}")
    n, k = X.shape
    scale = np.sqrt(np.mean(X**2, axis=0)) if k else np.ones(0)
    scale[scale == 0] = 1.0
    ys = float(np.sqrt(np.mean(y**2))) or 1.0
    w0 = np.zeros(k) if prior is None else np.asarray(prior, float) * scale / ys
    Xs = X / scale
    base = Xs @ w0  # the prior's prediction
    yy = y / ys - base
    lower = -w0 if positive else None
    sub = lambda cols: None if lower is None else lower[cols]  # noqa: E731
    note, path = "", {}

    def rms(p):
        return float(np.sqrt(np.nanmean((p - yy) ** 2))) * ys

    if regression in ("ridge", "lasso"):
        grid = [strength] if strength > 0 else list(STRENGTHS)
        solve_at = (lambda s: lambda A, b: _ridge(A, b, s, lower)) if regression == "ridge" else \
            (lambda s: lambda A, b: _lasso(A, b, s, lower))
        rows = []
        for s in grid:
            w = solve_at(s)(Xs, yy)
            nnz = int(np.sum(np.abs(w) > 1e-12))
            rows.append((s, rms(_oof(Xs, yy, splits, solve_at(s))), rms(Xs @ w), nnz, w))
        allowed = [r for r in rows if not max_terms or regression == "ridge" or r[3] <= max_terms] or rows[-1:]
        best = min(allowed, key=lambda r: r[1])
        if max_terms and regression == "ridge":
            note = "Max Terms does not apply to ridge (it keeps every term)"
        w, chosen = best[4], best[0]
        oof = _oof(Xs, yy, splits, solve_at(chosen))
        path = {"x": [r[0] for r in rows], "cv": [r[1] for r in rows], "train": [r[2] for r in rows],
                "terms": [r[3] for r in rows], "chosen": chosen, "kind": "strength"}
    elif regression == "stepwise":
        none = _oof(Xs[:, :0], yy, splits, lambda A, b: np.zeros(0))  # no terms: 0 on the tested rows
        chosen_cols, rows, left = [], [(0, rms(none), rms(np.zeros(n)), None)], list(range(k))
        limit = min(max_terms or k, k)
        steps = [list(chosen_cols)]
        while left and len(chosen_cols) < limit:
            score = []
            for c in left:
                cols = chosen_cols + [c]
                score.append(rms(_oof(Xs[:, cols], yy, splits, lambda A, b: _lsq(A, b, sub(cols)))))
            c = left[int(np.argmin(score))]
            chosen_cols.append(c)
            left.remove(c)
            w = _lsq(Xs[:, chosen_cols], yy, sub(chosen_cols))
            rows.append((len(chosen_cols), min(score), rms(Xs[:, chosen_cols] @ w), terms[c].label()))
            steps.append(list(chosen_cols))
        best = min(r[1] for r in rows)
        size = next(r[0] for r in rows if r[1] <= best * (1.0 + PARSIMONY) + 1e-9 * ys)  # floor: round-off
        cols = steps[size]
        w = np.zeros(k)
        if cols:
            w[cols] = _lsq(Xs[:, cols], yy, sub(cols))
        oof = _oof(Xs[:, cols], yy, splits, lambda A, b: _lsq(A, b, sub(cols))) if cols else none
        path = {"x": [r[0] for r in rows], "cv": [r[1] for r in rows], "train": [r[2] for r in rows],
                "added": [r[3] for r in rows], "chosen": size, "kind": "terms"}
    else:
        w = _lsq(Xs, yy, lower)
        oof = _oof(Xs, yy, splits, lambda A, b: _lsq(A, b, lower))
        if max_terms:
            note = "Max Terms applies to stepwise and lasso only"
        if k and np.linalg.cond(Xs) > 1e8:
            note = (note + "; " if note else "") + "nearly collinear terms: the weights are not unique (try ridge or stepwise)"
    weights = (w + w0) / scale * ys
    out = [Term(t.method, t.basis, float(v), t.parameter) for t, v in zip(terms, weights) if abs(v) > 0.0]
    return Fit(out, X @ weights, (oof + base) * ys, path, note)


# --- recipes

def evaluate(kind, model, values, columns, inputs, params=None):
    """A fitted model at new points. Linear (``model`` its terms): sum of weight x term column; Hierarchical Bayes
    (``model`` its state): the family's mean; kriging or PySR (``model`` its state): see surrogate_predict.
    ``values``: method -> array; ``params``: geometry parameter -> array."""
    if kind == "bayes":
        return bayes_predict(model, values, columns, params or {})[0]
    if kind != "linear":
        return surrogate_predict(kind, model, inputs, values)
    n = len(next(iter(columns.values())))
    return sum((t.weight * t.column(values, columns, params) for t in model), np.zeros(n))


def model_methods(kind, model):
    """Methods a fitted model reads."""
    if kind == "linear":
        return {t.method for t in model if t.method is not None}
    if kind == "bayes":
        return {t.method for ts in bayes_terms(model) for t in ts if t.method is not None}
    return set(sg.needs(kind, model)) | set(model["prior"])


def save_recipe(path, recipe):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(recipe, f, indent=1)


def recipe(fits, methods, training, settings):
    """The recipe document: per fitted coefficient its model (linear terms, or a kriging or PySR state) and errors;
    other coefficients are the plain sum of the methods."""
    def entry(f):
        fit = f["fit"]
        model = {"terms": [asdict(t) for t in fit.terms]} if fit.kind == "linear" else {"state": fit.state}
        return {"model": fit.kind, **model, "errors": f["errors"]}
    return {"format": FORMAT, "version": 2, "alpha_unit": "deg", "basis": list(BASIS), "methods": list(methods),
            "coefficients": {c: entry(f) for c, f in fits.items()},
            "other_coefficients": "sum of the methods", "training": training, "settings": settings}


def load_recipe(path):
    try:
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
    except (OSError, ValueError) as e:
        raise DriverError(f"recipe {path}: {e}")
    if r.get("format") != FORMAT:
        raise DriverError(f"{path} is not an Aero Fit recipe")
    r["models"] = {c: ("linear", [Term(**t) for t in v["terms"]]) if v.get("model", "linear") == "linear"
                   else (v["model"], v["state"]) for c, v in r["coefficients"].items()}
    return r


def needed_methods(r):
    """Methods the recipe's fitted coefficients read."""
    return sorted(set().union(*(model_methods(kind, m) for kind, m in r["models"].values())))


def apply(r, values, mach, alpha, beta, params=None, known=None):
    """(n, 6) CL, CD, CY, Cl, Cm, Cn by the recipe and their standard deviations (Hierarchical Bayes; NaN for other
    models); coefficients it does not fit are the sum of every method. ``params``: geometry parameter -> array (scaled
    as in training); ``known``: (n, 6) reference values of this configuration (NaN where unknown), which update a
    Hierarchical Bayes model."""
    n = len(mach)
    out, sd = np.zeros((n, 6)), np.full((n, 6), np.nan)
    cond = {"Mach": np.asarray(mach, float), "AoA": np.asarray(alpha, float), "Beta": np.asarray(beta, float)}
    columns = aero_columns(BASIS, cond["Mach"], cond["AoA"])
    for j, c in enumerate(COEFFICIENTS):
        if c not in r["models"]:
            out[:, j] = sum((v[:, j] for v in values.values()), np.zeros(n))
            continue
        kind, m = r["models"][c]
        v = {k: x[:, j] for k, x in values.items()}
        if kind == "bayes":
            y = None if known is None else known[:, j]
            k = np.flatnonzero(np.isfinite(y)) if y is not None else None
            out[:, j], sd[:, j] = bayes_predict(m, v, columns, params or {}, k, y)
        else:
            out[:, j] = evaluate(kind, m, v, columns, aero_inputs(kind, cond, params), params)
    return out, sd
