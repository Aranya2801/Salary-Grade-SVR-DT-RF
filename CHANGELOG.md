# Changelog

## 1.0.0 (2026-11)

Rewrote the project around the data that's actually in the repo.

- The old README described a 12,000-row synthetic dataset, a Streamlit app, a
  `src/` package and a test suite that were never committed. Removed all of that.
- `pyproject.toml`, `CONTRIBUTING.md` and the old changelog were copied from my
  Salary-Simple-Linear-Regression repo and referred to that project. Replaced.
- Fixed SVR: the default `SVR()` on unscaled grade/salary predicted ~$200k for
  every grade. SVR now gets a scaled input and either a scaled or log target.
- Replaced the train/test split (2-3 test rows) with leave-one-out, with nested
  LOO for anything that gets tuned.
- Added: log-linear baseline, log-target versions of every model, forward-chaining
  extrapolation test, SVR sensitivity grid, jackknife+ prediction intervals.
- Added `salarygrade` package, `experiments/run_experiments.py`, figures and
  tables in `results/`, pytest suite and GitHub Actions.

## 0.1.0 (2026-05)

- Excel sheet with grade/salary data and SVR, decision tree, random forest
  regression.
