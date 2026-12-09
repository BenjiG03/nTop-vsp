"""Aero Fit's nonlinear models, one per coefficient: classical kriging and PySR symbolic regression.

Both fit the reference minus the sum of any prior methods. Kriging: Gaussian correlation over Mach, alpha and beta
(those that vary, scaled to the training range), a nugget for scatter between configurations, a trend of a constant
and (with methods) each remaining method's coefficient, every hyperparameter by maximum likelihood. PySR: an equation
over physics-shaped features of Mach and alpha (and the methods' coefficients), operators + - * /.
"""
from __future__ import annotations

import re
import shutil
import tempfile

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

from .common import DriverError

CONDITIONS = ("Mach", "AoA", "Beta")
LOG_THETA = (-3.0, 3.0)  # correlation 1 / length^2 on unit-scaled inputs
LOG_NUGGET = (-10.0, 0.0)  # relative to the process variance
PG_FLOOR = 0.3  # 1 / sqrt(|M^2 - 1|) is held at 1 / 0.3 near Mach 1
FEATURES = ("Mach", "alpha", "sin_alpha", "crossflow", "pg", "sideslip")


def _active(cond):
    return [k for k in CONDITIONS if np.ptp(cond[k]) > 0]


# --- kriging

def _corr(a, b, theta):
    return np.exp(-np.einsum("ijk,k->ij", (a[:, None, :] - b[None, :, :]) ** 2, theta))


def _likelihood(p, x, F, y):
    """Concentrated negative log-likelihood, GLS trend weights and R^-1 (y - F beta), for log10 [theta..., nugget]."""
    n = len(y)
    R = _corr(x, x, 10.0 ** p[:-1]) + (10.0 ** p[-1] + 1e-12) * np.eye(n)
    try:
        c = cho_factor(R, lower=True)
    except np.linalg.LinAlgError:
        return 1e30, None, None
    L = np.tril(c[0])
    Ft, yt = solve_triangular(L, F, lower=True), solve_triangular(L, y, lower=True)
    beta = np.linalg.lstsq(Ft, yt, rcond=None)[0]
    r = yt - Ft @ beta
    nll = 0.5 * n * np.log(max(float(r @ r) / n, 1e-300)) + float(np.sum(np.log(np.diag(L))))
    return nll, beta, cho_solve(c, y - F @ beta)


def kriging_fit(cond, trend, y):
    """``cond``: Mach, AoA, Beta arrays; ``trend``: name -> array (the constant is added). Returns the model state."""
    names = _active(cond)
    lo = np.array([cond[k].min() for k in names])
    span = np.array([np.ptp(cond[k]) for k in names])
    x = (np.column_stack([cond[k] for k in names]) - lo) / span if names else np.zeros((len(y), 0))
    cols = ["1"] + list(trend)
    F = np.column_stack([np.ones(len(y))] + [trend[m] for m in trend])
    fs = np.sqrt(np.mean(F**2, axis=0))
    fs[fs == 0] = 1.0
    ys = float(np.sqrt(np.mean(y**2))) or 1.0
    Fs, yy = F / fs, y / ys
    d = x.shape[1]
    bounds = [LOG_THETA] * d + [LOG_NUGGET]
    starts = [np.r_[np.full(d, t), -6.0] for t in (-1.0, 0.0, 1.0)] + [np.r_[np.full(d, 0.0), -2.0]]
    best = None
    for s in starts:
        r = minimize(lambda p: _likelihood(p, x, Fs, yy)[0], s, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    _, beta, gamma = _likelihood(best.x, x, Fs, yy)
    if beta is None:
        raise DriverError("kriging: the correlation matrix is singular at every hyperparameter tried")
    return {"inputs": names, "lo": lo.tolist(), "span": span.tolist(), "theta": (10.0 ** best.x[:-1]).tolist(),
            "nugget": float(10.0 ** best.x[-1]), "trend": cols, "weights": (beta / fs * ys).tolist(),
            "gamma": (gamma * ys).tolist(), "x": x.tolist()}


def kriging_predict(state, cond, trend):
    names = state["inputs"]
    n = len(cond["Mach"])
    x = (np.column_stack([cond[k] for k in names]) - state["lo"]) / state["span"] if names else np.zeros((n, 0))
    F = np.column_stack([np.ones(n)] + [trend[m] for m in state["trend"][1:]])
    xt = np.asarray(state["x"], float).reshape(-1, len(names))
    return F @ np.asarray(state["weights"]) + _corr(x, xt, np.asarray(state["theta"])) @ np.asarray(state["gamma"])


def describe_kriging(state):
    length = ", ".join(f"{k} {s / np.sqrt(t):.3g}" for k, s, t in zip(state["inputs"], state["span"], state["theta"]))
    trend = " + ".join(f"{w:.4g}" + ("" if c == "1" else f" x {c}") for c, w in zip(state["trend"], state["weights"]))
    return f"trend {trend}; correlation lengths {length or 'none'}; nugget {state['nugget']:.3g}"


# --- PySR

def features(cond):
    """PySR's physics-shaped inputs (alpha, sideslip in radians)."""
    a = np.radians(cond["AoA"])
    s = np.sin(a)
    return {"Mach": cond["Mach"], "alpha": a, "sin_alpha": s, "crossflow": s * np.abs(s),
            "pg": 1.0 / np.maximum(np.sqrt(np.abs(cond["Mach"] ** 2 - 1.0)), PG_FLOOR),
            "sideslip": np.radians(cond["Beta"])}


def _inputs(cond, methods, names):
    f = features(cond)
    f.update({f"m{i + 1}": methods[m] for i, m in enumerate(names)})
    return f


def pysr_fit(cond, methods, y, complexity, iterations, seed=0):
    """An equation for ``y`` over the features that vary and ``methods`` (name -> array, called m1, m2, ...)."""
    try:
        from pysr import PySRRegressor
    except ImportError:
        raise DriverError("PySR is not installed in this Python: pip install pysr")
    names = list(methods)
    cols = {k: v for k, v in _inputs(cond, methods, names).items() if np.ptp(v) > 0}
    ym, ys = float(np.mean(y)), float(np.std(y)) or 1.0
    out = tempfile.mkdtemp(prefix="ntvsp_pysr_")
    try:
        r = PySRRegressor(binary_operators=["+", "-", "*", "/"], maxsize=int(complexity), niterations=int(iterations),
                          populations=8, population_size=40, model_selection="best", random_state=seed,
                          deterministic=True, parallelism="serial", progress=False, verbosity=0,
                          output_directory=out)
        r.fit(np.column_stack(list(cols.values())), (y - ym) / ys, variable_names=list(cols))
        equation = str(r.sympy())
    finally:
        shutil.rmtree(out, ignore_errors=True)
    return {"equation": equation, "variables": list(cols), "methods": {f"m{i + 1}": m for i, m in enumerate(names)},
            "scale": ys, "offset": ym}


def pysr_predict(state, cond, methods):
    import sympy
    syms = {v: sympy.Symbol(v) for v in state["variables"]}
    f = sympy.lambdify(list(syms.values()), sympy.sympify(state["equation"], locals=syms), "numpy")
    named = {k: methods[m] for k, m in state["methods"].items()}
    cols = {**features(cond), **named}
    n = len(cond["Mach"])
    with np.errstate(all="ignore"):
        v = np.broadcast_to(np.asarray(f(*(cols[k] for k in state["variables"])), float), (n,))
    return state["offset"] + state["scale"] * v


def describe_pysr(state):
    eq = state["equation"]
    for k, m in state["methods"].items():
        eq = re.sub(rf"\b{k}\b", f"[{m}]", eq)
    return f"{state['offset']:.6g} + {state['scale']:.6g} x ({eq})"


def needs(kind, state):
    """Method names a model reads (besides its prior)."""
    if kind == "kriging":
        return state["trend"][1:]
    return list(state["methods"].values())

