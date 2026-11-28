"""Runs every experiment in the README and writes tables + figures to results/.

    python experiments/run_experiments.py            # everything (~1-2 min on a laptop)
    python experiments/run_experiments.py --only benchmark extrapolation

Each stage is independent so you can rerun one without the rest.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salarygrade import plots
from salarygrade.data import growth_per_grade, load_data, missing_grades, xy
from salarygrade.evaluation import (
    forward_chain,
    jackknife_plus,
    jackknife_plus_coverage,
    loo_predict,
    rmsle,
    summarise,
)
from salarygrade.models import build_model

OUT = Path(__file__).resolve().parents[1] / "results"
FIG = OUT / "figures"
SEED = 0
GRID = np.linspace(0.5, 15, 300).reshape(-1, 1)


def md_table(df, floatfmt=".3f"):
    # avoid the tabulate dependency, pandas' to_markdown needs it
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def stage_data(df, X, y):
    g = growth_per_grade(df)
    slope = np.polyfit(X[:, 0], np.log(y), 1)[0]
    info = {
        "rows": len(df),
        "grades": df.grade.astype(int).tolist(),
        "missing_grades": missing_grades(df),
        "salary_range": [float(y.min()), float(y.max())],
        "max_over_min": float(y.max() / y.min()),
        "loglinear_growth_per_grade": float(np.exp(slope) - 1),
        "step_growth": {k: round(float(v), 4) for k, v in g.items()},
    }
    (OUT / "data_summary.json").write_text(json.dumps(info, indent=2))
    print(f"  {info['rows']} rows, salary x{info['max_over_min']:.0f} top/bottom, "
          f"~{info['loglinear_growth_per_grade']:.1%} per grade")


def stage_benchmark(df, X, y):
    rows, preds = [], {}
    configs = [("linear", "raw"), ("linear", "log"), ("svr_unscaled", "raw")]
    configs += [(m, t) for m in ["svr", "dt", "rf"] for t in ["raw", "log"]]
    for name, target in configs:
        for tune in ([False, True] if name in ("svr", "dt", "rf") else [False]):
            t0 = time.time()
            p = loo_predict(name, target, X, y, tune=tune, seed=SEED)
            preds[f"{name}|{target}|{'tuned' if tune else 'default'}"] = p
            rows.append({"model": name, "target": target, "tuning": "nested" if tune else "default",
                         **summarise(y, p), "seconds": round(time.time() - t0, 1)})
            print(f"  {name:12s} {target:3s} {'nested' if tune else 'default':7s} rmsle={rows[-1]['rmsle']:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "loo_benchmark.csv", index=False)
    pd.DataFrame(preds, index=df.grade.astype(int)).assign(salary=y).to_csv(OUT / "loo_predictions.csv")

    pretty = res.copy()
    pretty["median_ape"] = (pretty.median_ape * 100).round(1).astype(str) + "%"
    pretty["max_ape"] = (pretty.max_ape * 100).round(0).astype(int).astype(str) + "%"
    pretty["rmse_usd"] = pretty.rmse_usd.map(lambda v: f"{v:,.0f}")
    (OUT / "loo_benchmark.md").write_text(md_table(pretty.drop(columns="seconds")))

    # the figure uses the honest numbers: nested tuning where there is tuning
    best = res[(res.tuning == "nested") | (res.model == "linear")]
    plots.loo_bars(best, FIG / "loo_rmsle.png")


def stage_curves(df, X, y):
    curves = {"raw": {}, "log": {}}
    for target in ["raw", "log"]:
        names = ["linear", "svr", "dt", "rf"] + (["svr_unscaled"] if target == "raw" else [])
        for name in names:
            m = build_model(name, target, SEED).fit(X, y)
            curves[target][name] = (GRID[:, 0], m.predict(GRID))
    plots.fitted_curves(X, y, curves, FIG / "fitted_curves.png", missing=missing_grades(df))

    # grade 11 isn't in the data. No ground truth, but we can see how much
    # the models disagree, and compare to the geometric midpoint of 10 and 12.
    s = dict(zip(df.grade.astype(int), y))
    geo_mid = float(np.sqrt(s[10] * s[12]))
    rows = []
    for target in ["raw", "log"]:
        for name in ["linear", "svr", "dt", "rf"]:
            p11, p14 = build_model(name, target, SEED).fit(X, y).predict([[11.0], [14.0]])
            rows.append({"model": name, "target": target, "grade_11": round(float(p11)),
                         "vs_geo_midpoint": f"{(p11 / geo_mid - 1) * 100:+.1f}%",
                         "grade_14": round(float(p14)), "grade_14_over_13": round(float(p14 / s[13]), 2)})
    g11 = pd.DataFrame(rows)
    g11.to_csv(OUT / "unseen_grades.csv", index=False)
    (OUT / "unseen_grades.md").write_text(
        f"Geometric midpoint of grade 10 and 12: {geo_mid:,.0f}\n\n" + md_table(g11))


def stage_extrapolation(df, X, y):
    rows = []
    for name in ["linear", "svr", "dt", "rf"]:
        for target in ["raw", "log"]:
            for r in forward_chain(name, target, X, y, start=6, tune=True, seed=SEED):
                rows.append({"model": name, "target": target, **r})
    fc = pd.DataFrame(rows)
    fc.to_csv(OUT / "extrapolation.csv", index=False)
    summary = (fc.assign(abs_log_err=fc.log_err.abs(), under=fc.log_err < 0)
                 .groupby(["model", "target"], sort=False)
                 .agg(mean_abs_log_err=("abs_log_err", "mean"), share_underpredicted=("under", "mean"))
                 .reset_index())
    # exp(mean |log error|) reads as "off by a factor of ..."
    summary["typical_factor_off"] = np.exp(summary.mean_abs_log_err).round(2).astype(str) + "x"
    (OUT / "extrapolation.md").write_text(md_table(summary))
    plots.extrapolation(fc[fc.target == "log"], FIG / "extrapolation.png")
    print(summary.to_string(index=False))


def stage_svr_grid(df, X, y):
    Cs = [0.1, 1, 10, 100, 1000]
    gammas = [0.01, 0.05, 0.1, 0.5, 1, 5]
    Z = np.zeros((len(Cs), len(gammas)))
    for i, C in enumerate(Cs):
        for j, gm in enumerate(gammas):
            m = build_model("svr", "log", SEED)
            m.set_params(regressor__svr__C=C, regressor__svr__gamma=gm, regressor__svr__epsilon=0.05)
            p = cross_val_predict(m, X, y, cv=LeaveOneOut())
            Z[i, j] = rmsle(y, p)
    pd.DataFrame(Z, index=pd.Index(Cs, name="C"), columns=gammas).to_csv(OUT / "svr_grid.csv")
    plots.heatmap(Z, Cs, gammas, FIG / "svr_sensitivity.png", "gamma (on standardised grade)", "C",
                  "SVR on log(salary), epsilon=0.05")
    i, j = np.unravel_index(np.argmin(Z), Z.shape)
    print(f"  best C={Cs[i]} gamma={gammas[j]} rmsle={Z[i, j]:.3f} (this is optimistic, see nested results)")

    # and the "original bug": raw SVR with default everything
    p = loo_predict("svr_unscaled", "raw", X, y)
    full = build_model("svr_unscaled", "raw").fit(X, y).predict(X)
    (OUT / "svr_unscaled.md").write_text(
        "Default `SVR()` fit directly on (grade, salary):\n\n"
        f"- in-sample prediction range: {full.min():,.0f} to {full.max():,.0f}\n"
        f"- spread of predictions / spread of salaries: {np.ptp(full) / np.ptp(y):.2e}\n"
        f"- LOO RMSLE: {rmsle(y, p):.3f}\n")


def stage_intervals(df, X, y):
    rows, bands = [], {}
    for name in ["linear", "svr", "rf"]:
        for alpha in (0.2, 0.1):
            cov, width, _ = jackknife_plus_coverage(name, "log", X, y, alpha=alpha, seed=SEED)
            lo, hi = jackknife_plus(name, "log", X, y, [[11.0]], alpha=alpha, seed=SEED)
            rows.append({"model": name, "nominal": f"{1 - alpha:.0%}", "loo_coverage": round(cov, 3),
                         "median_hi_over_lo": round(width, 2), "grade_11_interval": f"{lo[0]:,.0f} - {hi[0]:,.0f}"})
        mid = build_model(name, "log", SEED).fit(X, y).predict(GRID)
        lo8, hi8 = jackknife_plus(name, "log", X, y, GRID, alpha=0.2, seed=SEED)
        lo9, hi9 = jackknife_plus(name, "log", X, y, GRID, alpha=0.1, seed=SEED)
        if name != "rf":
            bands[name] = (GRID[:, 0], mid, lo8, hi8, lo9, hi9)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "intervals.csv", index=False)
    (OUT / "intervals.md").write_text(md_table(res))
    plots.intervals(X, y, bands, FIG / "intervals.png")
    print(res.to_string(index=False))


STAGES = {
    "data": stage_data,
    "benchmark": stage_benchmark,
    "curves": stage_curves,
    "extrapolation": stage_extrapolation,
    "svr_grid": stage_svr_grid,
    "intervals": stage_intervals,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(STAGES), help="run a subset of stages")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    df = load_data()
    X, y = xy(df)
    for name in args.only or STAGES:
        print(f"[{name}]")
        STAGES[name](df, X, y)


if __name__ == "__main__":
    main()
