"""Hierarchical Bayesian linear model (a linear mixed model) for Aero Fit and Cp Fit.

y = X beta + Z u_g + e for configuration g, u_g ~ N(0, diag D), e ~ N(0, sigma^2). X: every term (geometry-parameter
terms included); Z: the terms without a parameter, so each configuration deviates from the family in its own weights.
beta, D and sigma^2 by maximum likelihood (EM, Woodbury algebra: cost per iteration independent of the rows). A
configuration's known points give its posterior u_g; with none, the family mean X beta.
"""
from __future__ import annotations

import numpy as np

ITERATIONS = 2000
TOLERANCE = 1e-5  # change of the variances, relative to the largest, that ends EM
FLOOR = 1e-12  # smallest variance, relative to y's


def _sums(X, Z, y, rows):
    x, z, v = X[rows], Z[rows], y[rows]
    return {"XtX": x.T @ x, "Xty": x.T @ v, "ZtZ": z.T @ z, "ZtX": z.T @ x, "Zty": z.T @ v, "yty": v @ v,
            "n": len(rows)}


def em(X, Z, y, groups):
    """(beta, D, sigma2, iterations) on scaled columns."""
    labels = np.unique(groups)
    sums = [_sums(X, Z, y, np.flatnonzero(groups == g)) for g in labels]
    n, q = len(y), Z.shape[1]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    sigma2 = max(float(np.mean((y - X @ beta) ** 2)), FLOOR)
    D = np.full(q, sigma2)
    for it in range(ITERATIONS):
        A, b = np.zeros((X.shape[1],) * 2), np.zeros(X.shape[1])
        inv = []
        for s in sums:
            Mi = np.linalg.inv(s["ZtZ"] + sigma2 * np.diag(1.0 / D))
            inv.append(Mi)
            A += s["XtX"] - s["ZtX"].T @ Mi @ s["ZtX"]
            b += s["Xty"] - s["ZtX"].T @ Mi @ s["Zty"]
        beta = np.linalg.lstsq(A, b, rcond=1e-10)[0]
        newD, ss = np.zeros(q), 0.0
        for s, Mi in zip(sums, inv):
            Ztr = s["Zty"] - s["ZtX"] @ beta
            u = Mi @ Ztr
            C = sigma2 * Mi
            rr = s["yty"] - 2.0 * beta @ s["Xty"] + beta @ s["XtX"] @ beta
            ss += rr - 2.0 * u @ Ztr + u @ s["ZtZ"] @ u + np.sum(C * s["ZtZ"])
            newD += u * u + np.diag(C)
        newD = np.maximum(newD / len(sums), FLOOR)
        new_sigma2 = max(ss / n, FLOOR)
        change = np.max(np.abs(np.r_[newD - D, new_sigma2 - sigma2])) / (D.max() + sigma2)
        D, sigma2 = newD, new_sigma2
        if change < TOLERANCE:
            break
    return beta, D, sigma2, it + 1


def fit(X, Z, y, groups):
    """The model state on unscaled columns: beta, D, sigma2."""
    sx = np.sqrt(np.mean(X**2, axis=0)) if X.shape[1] else np.ones(0)
    sx[sx == 0] = 1.0
    sz = np.sqrt(np.mean(Z**2, axis=0)) if Z.shape[1] else np.ones(0)
    sz[sz == 0] = 1.0
    ys = float(np.sqrt(np.mean(y**2))) or 1.0
    beta, D, sigma2, its = em(X / sx, Z / sz, y / ys, groups)
    return {"beta": (beta * ys / sx).tolist(), "D": (D * ys**2 / sz**2).tolist(), "sigma2": float(sigma2 * ys**2),
            "iterations": its}


def posterior(state, X, Z, Xk=None, Zk=None, yk=None):
    """(mean, standard deviation) at the rows X, Z of one configuration, given its known rows Xk, Zk, yk (none: the
    family's prior)."""
    beta, D, s2 = np.asarray(state["beta"]), np.asarray(state["D"]), state["sigma2"]
    if yk is not None and len(yk):
        C = s2 * np.linalg.inv(Zk.T @ Zk + s2 * np.diag(1.0 / D))
        u = C @ Zk.T @ (yk - Xk @ beta) / s2
    else:
        C, u = np.diag(D), np.zeros(len(D))
    var = np.einsum("ij,jk,ik->i", Z, C, Z) + s2
    return X @ beta + Z @ u, np.sqrt(var)


def random_effects(state, X, Z, y, groups):
    """Each configuration's posterior deviation from the family's weights: (labels, means, standard deviations)."""
    beta, D, s2 = np.asarray(state["beta"]), np.asarray(state["D"]), state["sigma2"]
    labels = np.unique(groups)
    means, sds = [], []
    for g in labels:
        r = groups == g
        C = s2 * np.linalg.inv(Z[r].T @ Z[r] + s2 * np.diag(1.0 / D))
        means.append(C @ Z[r].T @ (y[r] - X[r] @ beta) / s2)
        sds.append(np.sqrt(np.diag(C)))
    return labels, np.array(means), np.array(sds)


def in_sample(state, X, Z, y, groups):
    """Each configuration's posterior mean given all its rows."""
    out = np.zeros(len(y))
    for g in np.unique(groups):
        r = np.flatnonzero(groups == g)
        out[r] = posterior(state, X[r], Z[r], X[r], Z[r], y[r])[0]
    return out


def cross_validate(X, Z, y, groups, splits, reveal, seed=0):
    """Out-of-fold predictions: refit per split; a test row's known rows are its configuration's training rows, or,
    when a configuration is held out whole, ``reveal`` of its rows picked at random (NaN there: not validated)."""
    rng = np.random.default_rng(seed)
    out = np.full(len(y), np.nan)
    for tr, te in splits:
        st = fit(X[tr], Z[tr], y[tr], groups[tr])
        for g in np.unique(groups[te]):
            rows = te[groups[te] == g]
            known = tr[groups[tr] == g]
            if not len(known) and reveal:
                shown = rng.choice(rows, min(reveal, len(rows) - 1), replace=False)
                known, rows = shown, np.setdiff1d(rows, shown)
            out[rows] = posterior(st, X[rows], Z[rows], X[known], Z[known], y[known])[0]
    return out
