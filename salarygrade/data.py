from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "salary_grades.csv"
DATA_XLSX = ROOT / "data" / "raw" / "Salary_Grade_SVR_DT_RF.xlsx"

GRADE_COL = "grade"
SALARY_COL = "salary"


def load_data(path=None):
    """Return the pay-scale table sorted by grade.

    Falls back to the original Excel sheet if the CSV is missing. The three
    sheets in the xlsx are identical copies, so only the first one is read.
    """
    path = Path(path) if path else DATA_CSV
    if path.suffix == ".xlsx" or not path.exists():
        df = pd.read_excel(DATA_XLSX if not path.exists() else path, sheet_name=0)
        df.columns = ["position", GRADE_COL, SALARY_COL]
    else:
        df = pd.read_csv(path)

    df = df.sort_values(GRADE_COL).reset_index(drop=True)
    if df[SALARY_COL].le(0).any():
        raise ValueError("salaries must be positive (we model log salary)")
    return df


def xy(df):
    X = df[[GRADE_COL]].to_numpy(dtype=float)
    y = df[SALARY_COL].to_numpy(dtype=float)
    return X, y


def missing_grades(df):
    """Grades inside the observed range that have no row (grade 11 here)."""
    g = df[GRADE_COL].astype(int)
    return sorted(set(range(g.min(), g.max() + 1)) - set(g))


def growth_per_grade(df):
    """Geometric mean salary ratio between consecutive observed grades,
    normalised per grade step (so the 10 -> 12 gap counts as two steps)."""
    g = df[GRADE_COL].to_numpy(float)
    s = np.log(df[SALARY_COL].to_numpy(float))
    steps = np.diff(s) / np.diff(g)
    return pd.Series(np.exp(steps) - 1, index=[f"{int(a)}->{int(b)}" for a, b in zip(g[:-1], g[1:])])
