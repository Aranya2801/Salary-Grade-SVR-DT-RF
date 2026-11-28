"""Quick predictions from the command line.

    python -m salarygrade.predict 11 14
    python -m salarygrade.predict 11 --model svr --interval 0.8
"""

import argparse

from .data import load_data, xy
from .evaluation import jackknife_plus
from .models import build_model


def predict(grades, model="linear", target="log", interval=None, df=None):
    df = load_data() if df is None else df
    X, y = xy(df)
    Xn = [[float(g)] for g in grades]
    point = build_model(model, target).fit(X, y).predict(Xn)
    out = [{"grade": g, "salary": float(p)} for g, p in zip(grades, point)]
    if interval:
        lo, hi = jackknife_plus(model, target, X, y, Xn, alpha=1 - interval)
        for row, a, b in zip(out, lo, hi):
            row["lo"], row["hi"] = float(a), float(b)
    return out


def main():
    ap = argparse.ArgumentParser(description="Predict salary for one or more grades.")
    ap.add_argument("grades", nargs="+", type=float)
    ap.add_argument("--model", default="linear", choices=["linear", "svr", "dt", "rf"])
    ap.add_argument("--target", default="log", choices=["raw", "log"])
    ap.add_argument("--interval", type=float, default=None,
                    help="add a jackknife+ interval at this level, e.g. 0.8 (log target only)")
    a = ap.parse_args()

    if a.interval and a.target != "log":
        ap.error("intervals are computed in log space, use --target log")

    for r in predict(a.grades, a.model, a.target, a.interval):
        line = f"grade {r['grade']:g}: {r['salary']:>14,.0f}"
        if "lo" in r:
            line += f"   [{r['lo']:,.0f} - {r['hi']:,.0f}]"
        print(line)


if __name__ == "__main__":
    main()
