"""Aero Fit recipes. Linear: each coefficient C = sum over terms of weight x basis(Mach, alpha) x C_method (an offset
term has no method: weight x basis). Kriging and PySR: see surrogates.py."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
from numba import njit
from scipy.optimize import lsq_linear, nnls

from . import surrogates as sg
from .common import DriverError

COEFFICIENTS = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
BASIS = ("1", "alpha", "alpha^2", "Mach", "Mach^2", "sqrt(Mach^2-1)")  # alpha in degrees
REGRESSIONS = ("least_squares", "ridge", "lasso", "stepwise")
MODELS = ("linear", "pysr", "kriging")
INPUTS = ("methods", "reference")  # fit the reference with the methods, or the reference alone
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
    raise DriverError(f"unknown basis function {name}: expected one of {', '.join(BASIS)}")


@dataclass
class Term:
    method: str | None  # None: an offset term
    basis: str
    weight: float = 0.0

    def label(self):
        b = "" if self.basis == "1" else self.basis
        if self.method is None:
            return "offset" + (f" x {b}" if b else "")
        return self.method + (f" x {b}" if b else "")


def design(values, j, mach, alpha, methods, bases, offsets, prior=()):
    """Columns basis x method coefficient ``j`` (methods with nonzero values only), then offsets: (X, terms, w0).
    ``prior``: methods whose constant term starts at weight 1 (w0; the term is added if basis 1 is off)."""
    cols, terms, w0 = [], [], []
    for m in methods:
        v = values[m][:, j]
        if not np.any(v):
            continue
        for b in bases + (["1"] if m in prior and "1" not in bases else []):
            cols.append(basis(b, mach, alpha) * v)
            terms.append(Term(m, b))
            w0.append(1.0 if m in prior and b == "1" else 0.0)
    if offsets:
        for b in bases:
            cols.append(basis(b, mach, alpha))
            terms.append(Term(None, b))
            w0.append(0.0)
    keep = [i for i, c in enumerate(cols) if np.any(c)]
    X = np.column_stack([cols[i] for i in keep]) if keep else np.zeros((len(mach), 0))
    return X, [terms[i] for i in keep], np.array([w0[i] for i in keep])


def folds(groups, mode, k=5):
    """(train, test) index pairs: one per group (leave one configuration out) or k shuffled folds."""
    groups = np.asarray(groups)
    n = len(groups)
    labels = list(dict.fromkeys(groups.tolist()))
    if mode == "configuration" and len(labels) >= 2:
        return [(np.flatnonzero(groups != g), np.flatnonzero(groups == g)) for g in labels]
    order = np.random.default_rng(0).permutation(n)
    parts = np.array_split(order, min(k, n))
    return [(np.setdiff1d(order, p), np.sort(p)) for p in parts if len(p)]


def metrics(y, p):
    r = np.asarray(p) - np.asarray(y)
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
    """Out-of-fold predictions."""
    p = np.zeros_like(y)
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


def surrogate_predict(kind, state, cond, methods):
    """Kriging or PySR: the prior methods' sum plus the model. ``cond``: Mach, AoA, Beta; ``methods``: name -> values."""
    base = sum((methods[m] for m in state["prior"]), np.zeros(len(cond["Mach"])))
    model = sg.kriging_predict if kind == "kriging" else sg.pysr_predict
    return base + model(state, cond, methods)


def fit_surrogate(kind, cond, methods, prior, y, splits, complexity=20, iterations=40):
    """Kriging or PySR on ``y`` minus the ``prior`` methods' sum. ``methods`` (name -> values of this coefficient) are
    kriging trend terms (the prior ones excluded) or PySR inputs."""
    base = sum((methods[m] for m in prior), np.zeros(len(y)))

    def train(rows):
        c = {k: v[rows] for k, v in cond.items()}
        if kind == "kriging":
            state = sg.kriging_fit(c, {m: v[rows] for m, v in methods.items() if m not in prior}, y[rows] - base[rows])
        else:
            state = sg.pysr_fit(c, {m: v[rows] for m, v in methods.items()}, y[rows] - base[rows], complexity,
                                iterations)
        return {**state, "prior": list(prior)}

    def predict(state, rows):
        return surrogate_predict(kind, state, {k: v[rows] for k, v in cond.items()},
                                 {m: v[rows] for m, v in methods.items()})

    every = np.arange(len(y))
    state = train(every)
    oof = np.zeros_like(y)
    for tr, te in splits:
        oof[te] = predict(train(tr), te)
    return Fit([], predict(state, every), oof, {}, "", kind, state)


def describe(fit):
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
        return float(np.sqrt(np.mean((p - yy) ** 2))) * ys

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
        chosen_cols, rows, left = [], [(0, rms(np.zeros(n)), rms(np.zeros(n)), None)], list(range(k))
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
        oof = _oof(Xs[:, cols], yy, splits, lambda A, b: _lsq(A, b, sub(cols))) if cols else np.zeros(n)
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
    out = [Term(t.method, t.basis, float(v)) for t, v in zip(terms, weights) if abs(v) > 0.0]
    return Fit(out, X @ weights, (oof + base) * ys, path, note)


# --- recipes

def predict(terms, values, mach, alpha, j):
    """sum of weight x basis x method value (column ``j``) over ``terms``."""
    out = np.zeros(len(mach))
    for t in terms:
        b = basis(t.basis, mach, alpha)
        out += t.weight * b * (1.0 if t.method is None else values[t.method][:, j])
    return out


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
    out = set()
    for kind, m in r["models"].values():
        out |= {t.method for t in m if t.method is not None} if kind == "linear" else             set(sg.needs(kind, m)) | set(m["prior"])
    return sorted(out)


def apply(r, values, mach, alpha, beta):
    """(n, 6) CL, CD, CY, Cl, Cm, Cn by the recipe; coefficients it does not fit are the sum of every method."""
    n = len(mach)
    out = np.zeros((n, 6))
    cond = {"Mach": np.asarray(mach, float), "AoA": np.asarray(alpha, float), "Beta": np.asarray(beta, float)}
    for j, c in enumerate(COEFFICIENTS):
        if c not in r["models"]:
            out[:, j] = sum((v[:, j] for v in values.values()), np.zeros(n))
            continue
        kind, m = r["models"][c]
        if kind == "linear":
            out[:, j] = predict(m, values, mach, alpha, j)
        else:
            out[:, j] = surrogate_predict(kind, m, cond, {k: v[:, j] for k, v in values.items()})
    return out
