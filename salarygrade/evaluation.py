"""Evaluation helpers.

With n=12 a train/test split is meaningless (the original notebook-style
`train_test_split(test_size=0.2)` leaves 3 test points). Everything here is
leave-one-out, and hyperparameters are tuned *inside* each LOO fold so the
reported error isn't optimistic.
"""

import warnings

import numpy as np
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, LeaveOneOut

from .models import build_model, grid_for

# ---------------------------------------------------------------- metrics

def rmsle(y, p):
    p = np.clip(p, 1.0, None)  # a model can predict <=0 on raw scale (poly, svr)
    return float(np.sqrt(np.mean((np.log(p) - np.log(y)) ** 2)))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def ape(y, p):
    return np.abs(np.asarray(p) - np.asarray(y)) / np.asarray(y)


def summarise(y, p):
    a = ape(y, p)
    return {
        "rmsle": rmsle(y, p),
        "median_ape": float(np.median(a)),
        "max_ape": float(np.max(a)),
        "rmse_usd": rmse(y, p),
    }


def _neg_sq_log_err(y, p):
    p = np.clip(p, 1.0, None)
    return -float(np.mean((np.log(p) - np.log(y)) ** 2))


# squared log error per point; RMSLE itself isn't additive across LOO folds
LOG_SCORER = make_scorer(_neg_sq_log_err)


# ---------------------------------------------------------------- fitting

def fit(name, target, X, y, tune=False, seed=0):
    model = build_model(name, target, seed)
    grid = grid_for(name, target) if tune else None
    if not grid or len(y) < 4:
        return model.fit(X, y)
    search = GridSearchCV(model, grid, cv=LeaveOneOut(), scoring=LOG_SCORER, n_jobs=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X, y)
    return search.best_estimator_


def loo_predict(name, target, X, y, tune=False, seed=0):
    """Out-of-fold prediction for every row. If tune=True this is nested LOO."""
    preds = np.empty_like(y, dtype=float)
    for train, test in LeaveOneOut().split(X):
        m = fit(name, target, X[train], y[train], tune=tune, seed=seed)
        preds[test] = m.predict(X[test])
    return preds


def forward_chain(name, target, X, y, start=6, tune=False, seed=0):
    """Extrapolation test: train on the k lowest grades, predict grade k+1.

    This is the realistic use case for a pay-scale model (pricing a new,
    higher band) and it's where tree models fall over, since they can
    never predict above the max salary they've seen.
    """
    rows = []
    for k in range(start, len(y)):
        m = fit(name, target, X[:k], y[:k], tune=tune, seed=seed)
        p = float(m.predict(X[k : k + 1])[0])
        rows.append({"train_upto_grade": int(X[k - 1, 0]), "target_grade": int(X[k, 0]),
                     "y": y[k], "pred": p, "log_err": float(np.log(max(p, 1.0)) - np.log(y[k]))})
    return rows


# ---------------------------------------------------------------- intervals

def jackknife_plus(name, target, X, y, X_new, alpha=0.1, seed=0):
    """Jackknife+ prediction intervals (Barber, Candes, Ramdas, Tibshirani 2021).

    Done in log space, so the band is multiplicative in salary, which is the
    only thing that makes sense when the target spans 17k to 4M.
    Returns (lo, hi) on the salary scale.
    """
    n = len(y)
    X_new = np.atleast_2d(X_new)
    ly = np.log(y)
    lo_parts, hi_parts = [], []
    for train, test in LeaveOneOut().split(X):
        m = build_model(name, target, seed).fit(X[train], y[train])
        r = abs(ly[test][0] - np.log(max(m.predict(X[test])[0], 1.0)))
        mu = np.log(np.clip(m.predict(X_new), 1.0, None))
        lo_parts.append(mu - r)
        hi_parts.append(mu + r)
    lo_parts, hi_parts = np.array(lo_parts), np.array(hi_parts)

    k = int(np.ceil((1 - alpha) * (n + 1)))
    if k > n:
        raise ValueError(f"alpha={alpha} is too small for n={n}; need alpha >= {1 / (n + 1):.3f}")
    hi = np.sort(hi_parts, axis=0)[k - 1]
    lo = -np.sort(-lo_parts, axis=0)[k - 1]
    return np.exp(lo), np.exp(hi)


def jackknife_plus_coverage(name, target, X, y, alpha=0.2, seed=0):
    """Hold each point out, build a jackknife+ interval from the other n-1,
    and check whether the held-out salary lands inside it."""
    hits, widths = [], []
    for train, test in LeaveOneOut().split(X):
        lo, hi = jackknife_plus(name, target, X[train], y[train], X[test], alpha=alpha, seed=seed)
        hits.append(bool(lo[0] <= y[test][0] <= hi[0]))
        widths.append(float(hi[0] / lo[0]))
    return float(np.mean(hits)), float(np.median(widths)), hits
