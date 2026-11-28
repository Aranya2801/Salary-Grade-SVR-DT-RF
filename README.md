# Salary vs Grade: SVR, Decision Tree and Random Forest on a 12-row pay scale

[![tests](https://github.com/Aranya2801/Salary-Grade-SVR-DT-RF/actions/workflows/ci.yml/badge.svg)](https://github.com/Aranya2801/Salary-Grade-SVR-DT-RF/actions/workflows/ci.yml)

This started as the usual "fit SVR / decision tree / random forest to position-salary data" exercise. When I went back to it I realised the interesting question isn't which model wins, it's how you evaluate *anything* honestly when you have 12 data points and the target grows 235x from the first row to the last.

So this repo is now a small study of that. Short version of what I found:

1. **The target scale matters more than the model.** Moving from raw salary to `log(salary)` takes SVR's nested-LOO RMSLE from 2.84 to 0.22 and a plain linear fit from 5.16 to 0.11. The trees barely notice the change either way.
2. **A one-parameter log-linear model beats all three ML models** (LOO RMSLE 0.113, median error 4.3%). Salary here grows about 56% per grade, so the curve is almost a straight line in log space.
3. **Trees can't extrapolate, and pay scales are an extrapolation problem.** When asked to price the next grade up, the decision tree and random forest under-predicted in every single case, by a factor of 1.7x to 2.1x.
4. **The default `SVR()` predicts a flat line** at ~$200k for every grade. That was the bug in the first version of this repo (see below).
5. With jackknife+ you can put an honest interval on a prediction even with n=12. For the grade that's missing from the data (grade 11), the log-linear model gives an 80% interval of **$1.18M to $1.66M**.

All numbers in this README come from `python experiments/run_experiments.py` and are saved under [`results/`](results/).

---

## The data

[`data/salary_grades.csv`](data/salary_grades.csv) (exported from the original [Excel file](data/raw/Salary_Grade_SVR_DT_RF.xlsx); its three sheets are identical copies).

| grade | position | salary |
|---:|---|---:|
| 1 | New Associate | 17,000 |
| 2 | Associate | 27,000 |
| 3 | Analyst | 40,000 |
| 4 | Senior Analyst | 65,000 |
| 5 | Team Lead | 100,000 |
| 6 | Associate Manager | 150,000 |
| 7 | Manager | 250,000 |
| 8 | Senior Manager | 400,000 |
| 9 | Leadership | 650,000 |
| 10 | Senior Leadership | 1,000,000 |
| 12 | Global Leadership | 1,800,000 |
| 13 | Executive Leadership | 4,000,000 |

Two things to notice:

- **There is no grade 11.** That gives a natural interpolation test with no ground truth, which is a nice stress test for uncertainty estimates.
- Step-to-step growth is fairly steady (48-67% per grade) up to grade 10, slows to about 34% per grade across the 10 -> 12 gap, then jumps 122% from 12 to 13. That last point is the hardest one for every model.

## Setup

```bash
git clone https://github.com/Aranya2801/Salary-Grade-SVR-DT-RF.git
cd Salary-Grade-SVR-DT-RF
pip install -r requirements.txt

pytest -q                                   # 32 tests, ~2s
python experiments/run_experiments.py       # all tables + figures, ~2-3 min on a laptop
python -m salarygrade.predict 11 14 --interval 0.8
```

```
grade 11:      1,463,503   [1,183,389 - 1,662,468]
grade 14:      5,570,196   [4,480,013 - 6,204,594]
```

## How things are evaluated

With 12 rows a train/test split leaves 2-3 test points, which tells you almost nothing (the first version of this repo did exactly that). Instead:

- **Leave-one-out (LOO)** for every reported error.
- **Nested LOO** when a model has hyperparameters: for each held-out row, the grid search runs its own inner LOO on the remaining 11 rows. Without the nesting, the SVR number below would be 0.148 instead of 0.223, which is just the tuning leaking into the score.
- **RMSLE** (root mean squared error of log salary) as the main metric. Plain RMSE in dollars is dominated by the $4M row and basically ranks models by how well they guess one point. I still report it.
- **Forward chaining** for extrapolation: train on the lowest k grades, predict grade k+1, for k = 6..11.
- **Jackknife+** ([Barber et al., 2021](https://arxiv.org/abs/1905.02928)) for prediction intervals, built in log space so the intervals are multiplicative.

Models live in [`salarygrade/models.py`](salarygrade/models.py). Each one can be trained on raw or log salary through a `TransformedTargetRegressor`, so the comparison is like for like. SVR always gets a `StandardScaler` on the grade, and on the target too when training on raw salary.

## Results

### 1. Leave-one-out error

![Nested LOO RMSLE by model and target](results/figures/loo_rmsle.png)

| model | target | tuning | RMSLE | median abs % error | max abs % error | RMSE ($) |
|---|---|---|---:|---:|---:|---:|
| linear | raw | - | 5.156 | 202.1% | 5471% | 919,280 |
| **log-linear** | **log** | - | **0.113** | 4.3% | **38%** | **268,165** |
| SVR, no scaling | raw | default | 1.879 | 94.0% | 1371% | 1,251,825 |
| SVR | raw | nested | 2.842 | 25.5% | 238% | 628,090 |
| SVR | log | nested | 0.223 | **3.7%** | 49% | 604,414 |
| decision tree | raw | nested | 0.528 | 38.0% | 122% | 908,397 |
| decision tree | log | nested | 0.546 | 38.0% | 122% | 908,416 |
| random forest | raw | nested | 0.416 | 14.9% | 117% | 805,105 |
| random forest | log | nested | 0.432 | 25.2% | 97% | 775,346 |

Full table incl. untuned variants: [`results/loo_benchmark.md`](results/loo_benchmark.md).

A few notes:

- Tuned SVR on log salary actually has the lowest *median* error (3.7%), so on a typical interior grade it's as good as the log-linear fit. It loses on the end points, where an RBF kernel has nothing to lean on.
- The log transform barely matters for the trees. That makes sense: a tree prediction is an average of training targets, and averaging in log space vs dollar space only changes things inside a leaf.
- Tuning didn't help the trees. The inner searches picked either an unrestricted tree or `max_depth=4`, which with 11 training points comes to roughly the same thing: something close to a lookup table.
- Raw-target SVR got *worse* with nested tuning (0.90 -> 2.84). The inner grid search, scored in log space, kept picking settings that fit the big salaries well but predicted -$23k for grade 1 and $77k for grade 2 (true: $17k and $27k). At the bottom of the scale a few tens of thousands of dollars is a huge relative error.

### 2. What the fitted curves look like

![Fitted curves, raw vs log target](results/figures/fitted_curves.png)

Left: trained on raw salary. The straight line goes negative below grade ~4 (clipped at $1k on the log axis), and the grey dashed line is the default `SVR()` sitting at $200k. Right: trained on log salary, where the log-linear model is a straight line through almost every point. The step shapes of the tree and forest are visible in both, and so is the flat-line behaviour past grade 13.

### 3. Extrapolating to the next grade

![Forward chaining error](results/figures/extrapolation.png)

| model | target | mean abs log error | share under-predicted | typical miss |
|---|---|---:|---:|---:|
| log-linear | log | 0.114 | 83% | 1.12x |
| SVR (nested) | log | 0.202 | 67% | 1.22x |
| SVR (nested) | raw | 0.214 | 83% | 1.24x |
| decision tree | log | 0.547 | 100% | 1.73x |
| random forest | raw | 0.707 | 100% | 2.03x |
| random forest | log | 0.753 | 100% | 2.12x |

"Typical miss" is `exp(mean |log error|)`, i.e. off by about that factor. The tree models can only ever return a salary they've already seen, so the next grade up is always under-priced. If someone actually wanted to use a model like this to set a band for a new senior role, the trees would be the worst choice even though they look fine in-sample.

Every model misses grade 13 on the low side, because the 12 -> 13 jump is roughly double the usual rate. Nothing trained on grades 1-12 can see that coming.

### 4. The missing grade (11)

There's no true value, but the [geometric midpoint](https://en.wikipedia.org/wiki/Geometric_mean) of grades 10 and 12 ($1.34M) is a sensible reference for a scale that grows multiplicatively.

| model | target | grade 11 | vs midpoint | grade 14 | grade 14 / grade 13 |
|---|---|---:|---:|---:|---:|
| log-linear | log | 1,463,503 | +9.1% | 5,570,196 | 1.39 |
| SVR | log | 1,407,082 | +4.9% | 5,039,252 | 1.26 |
| decision tree | log | 1,000,000 | -25.5% | 4,000,000 | 1.00 |
| random forest | log | 1,155,447 | -13.9% | 3,061,710 | 0.77 |

The random forest predicts that grade 14 pays *less* than grade 13. Bootstrap samples that leave out the top row can't reach $4M, so averaging over trees pulls the top end down.

### 5. SVR hyperparameters

![SVR sensitivity](results/figures/svr_sensitivity.png)

LOO RMSLE over C and gamma (epsilon = 0.05, log target). The best region is large C and small gamma, which is a very wide RBF kernel, i.e. an almost linear function of grade in log space. In other words SVR does best when it's allowed to turn into the log-linear model. The best cell (0.148) is optimistic since it was picked by looking at the same LOO scores; 0.223 from the nested run is the number to trust.

**About the default SVR.** Fitting `SVR()` directly on (grade, salary) gives predictions between $199,996 and $200,004 for every grade. Salaries are in the hundreds of thousands, so with `C=1` the penalty for missing a point is tiny compared to the cost of a non-flat function, and the model settles on a constant near the median. Scaling X and y (or modelling log salary) fixes it. There's a regression test for this in [`tests/`](tests/test_salarygrade.py).

### 6. Prediction intervals

![Jackknife+ intervals](results/figures/intervals.png)

To check the intervals I held out each row in turn, built a jackknife+ interval from the other 11, and counted how often the held-out salary landed inside.

| model | nominal | LOO coverage | median width (hi / lo) | grade 11 interval |
|---|---|---:|---:|---|
| log-linear | 80% | 0.833 | 1.41 | 1,183,389 - 1,662,468 |
| log-linear | 90% | 0.917 | 1.90 | 1,140,957 - 2,166,841 |
| SVR | 80% | 0.833 | 3.38 | 722,025 - 3,207,090 |
| SVR | 90% | 0.917 | 8.84 | 514,409 - 4,568,985 |
| random forest | 80% | 0.833 | 4.44 | 582,267 - 2,413,507 |
| random forest | 90% | 0.917 | 8.19 | 411,446 - 3,171,227 |

Coverage is at or above nominal for all three (with 12 points it can only move in steps of 1/12, so I wouldn't read much into the exact values). The useful comparison is width: the log-linear intervals are 2-3x tighter than SVR's and RF's for the same coverage. SVR's band also blows up past grade 13, which is honest: it really doesn't know what happens there.

## Limitations

- **12 rows.** Every conclusion here is about this pay scale. Results on a different company's bands could look different, especially if growth isn't close to geometric.
- **Grade is the only feature.** That's what makes a log-linear model so hard to beat. With real HR data (experience, location, function) the trees would have more to work with.
- **The top of the scale isn't geometric.** Grade 12 sits below the log-linear trend and grade 13 well above it. A piecewise or slightly convex model in log space would probably fit better, but with one point at the top I can't tell that apart from noise.
- **LOO coverage on 12 points is coarse.** The jackknife+ guarantee is the real reason to trust those intervals, not my empirical check.

## Repo layout

```
data/
  salary_grades.csv          cleaned data
  raw/Salary_Grade_SVR_DT_RF.xlsx   original sheet
salarygrade/
  data.py                    loading + small helpers
  models.py                  model definitions and tuning grids
  evaluation.py              metrics, (nested) LOO, forward chaining, jackknife+
  plots.py                   figures
  predict.py                 command-line predictions
experiments/
  run_experiments.py         reproduces everything in results/
results/                     tables (.csv/.md) and figures/
tests/                       pytest suite
```

## References

- R. F. Barber, E. J. Candès, A. Ramdas, R. J. Tibshirani. *Predictive inference with the jackknife+*. Annals of Statistics, 2021.
- G. C. Cawley, N. L. C. Talbot. *On over-fitting in model selection and subsequent selection bias in performance evaluation*. JMLR, 2010. (why the tuning is nested)
- A. J. Smola, B. Schölkopf. *A tutorial on support vector regression*. Statistics and Computing, 2004.

## License

MIT, see [LICENSE](LICENSE).
