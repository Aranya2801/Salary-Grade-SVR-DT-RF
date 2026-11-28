import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

# fixed colour per model so the same model looks the same in every figure
COLORS = {
    "linear": "#257de0",
    "svr": "#f47230",
    "dt": "#00b894",
    "rf": "#6a4ce2",
    "svr_unscaled": "#999999",
}
LABELS = {
    "linear": "Log-linear (baseline)",
    "svr": "SVR (RBF)",
    "dt": "Decision tree",
    "rf": "Random forest",
    "svr_unscaled": "SVR, no scaling",
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _money(v, _=None):
    if v >= 1e6:
        return f"${v / 1e6:g}M"
    if v >= 1e3:
        return f"${v / 1e3:g}k"
    return f"${v:g}"


def fitted_curves(X, y, curves, path, missing=()):
    """curves: {target: {model: (grid, pred)}}"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, target in zip(axes, ["raw", "log"]):
        for name, (g, p) in curves[target].items():
            label = "Linear (straight line)" if (name == "linear" and target == "raw") else LABELS[name]
            ax.plot(g, np.clip(p, 1e3, None), lw=2, color=COLORS[name], label=label,
                    ls="--" if name == "svr_unscaled" else "-")
        ax.scatter(X[:, 0], y, s=36, color=INK, zorder=5, label="Observed", edgecolor="white", lw=1.5)
        for m in missing:
            ax.axvline(m, color=INK2, lw=1, ls=":")
            ax.text(m + 0.1, 5.5e6, f"grade {m}\nno data", fontsize=8, color=INK2)
        ax.axvspan(13, g.max(), color="#f3f3f3", zorder=0)
        ax.text(13.1, 1.2e7, "extrapolation", fontsize=8, color=INK2)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(_money))
        ax.set_xlabel("Grade", color=INK)
        ax.set_title("Trained on raw salary" if target == "raw" else "Trained on log(salary)",
                     fontsize=11, color=INK, loc="left")
        _style(ax)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("Salary (log scale)", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def loo_bars(table, path, cap=1.2):
    """table: DataFrame with columns model, target, rmsle"""
    models = [m for m in ["linear", "svr", "dt", "rf"] if m in set(table.model)]
    x = np.arange(len(models))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (target, col) in enumerate([("raw", "#f2a600"), ("log", "#257de0")]):
        vals = [table.query("model == @m and target == @target").rmsle.iloc[0] for m in models]
        bars = ax.bar(x + (i - 0.5) * w, np.minimum(vals, cap), w - 0.03, color=col,
                      label="raw salary target" if target == "raw" else "log-salary target")
        for b, v in zip(bars, vals):
            shown = min(v, cap)
            note = f"{v:.2f}" if v <= cap else f"{v:.2f}\n(off scale)"
            ax.text(b.get_x() + b.get_width() / 2, shown + 0.015, note, ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, ["Linear / log-linear" if m == "linear" else LABELS[m] for m in models])
    ax.set_ylim(0, cap + 0.2)
    ax.set_ylabel("Nested LOO RMSLE (lower is better)", color=INK)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def extrapolation(fc, path):
    """fc: DataFrame from forward_chain runs with a model column (log target)."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axhline(0, color=INK2, lw=1)
    for name, d in fc.groupby("model", sort=False):
        pct = (np.exp(d.log_err) - 1) * 100
        ax.plot(d.target_grade, pct, marker="o", ms=6, lw=2, color=COLORS[name], label=LABELS[name])
    ax.set_xlabel("Grade being predicted (model only saw lower grades)", color=INK)
    ax.set_ylabel("Error on next grade (%)", color=INK)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def heatmap(Z, rows, cols, path, xlabel, ylabel, title):
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    im = ax.imshow(Z, cmap="Blues_r", aspect="auto")
    ax.set_xticks(range(len(cols)), [f"{c:g}" for c in cols])
    ax.set_yticks(range(len(rows)), [f"{r:g}" for r in rows])
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v < np.nanmedian(Z) else INK)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.colorbar(im, ax=ax, label="LOO RMSLE")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def intervals(X, y, bands, path):
    """bands: {model: (grid, mid, lo80, hi80, lo90, hi90)}"""
    fig, axes = plt.subplots(1, len(bands), figsize=(5.2 * len(bands), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, (g, mid, lo8, hi8, lo9, hi9)) in zip(axes, bands.items()):
        c = COLORS[name]
        ax.fill_between(g, lo9, hi9, color=c, alpha=0.12, lw=0, label="90% jackknife+")
        ax.fill_between(g, lo8, hi8, color=c, alpha=0.25, lw=0, label="80% jackknife+")
        ax.plot(g, mid, color=c, lw=2, label=LABELS[name])
        ax.scatter(X[:, 0], y, s=30, color=INK, zorder=5, edgecolor="white", lw=1.5)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(_money))
        ax.set_xlabel("Grade", color=INK)
        ax.set_title(LABELS[name], fontsize=11, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        _style(ax)
    axes[0].set_ylabel("Salary (log scale)", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
