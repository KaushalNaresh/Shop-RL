"""Make every Phase 1 figure from saved results (no re-running needed).

    .venv/bin/python -m shoprl.bandits.plot_phase1

Reads results/phase1/<experiment>/runs.npz, writes figures/phase1/*.png.
Shaded bands are 95% confidence intervals across seeds.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .stats import mean_ci

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase1"
FIGS = ROOT / "figures" / "phase1"

# Color follows the policy, in every figure. Random is a neutral gray because it is the baseline.
COLORS = {"linucb": "#257de0", "greedy": "#f47230", "lin_ts": "#00b894", "random": "#8c8c8c"}
NAMES = {"linucb": "LinUCB", "greedy": "Greedy", "lin_ts": "Thompson", "random": "Random"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "axes.titlesize": 11,
        "axes.titlecolor": TEXT,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def load(exp: str) -> tuple[dict, dict]:
    data = np.load(RESULTS / exp / "runs.npz")
    runs: dict[str, dict[str, np.ndarray]] = {}
    for key in data.files:
        lab, metric = key.split("|")
        runs.setdefault(lab, {})[metric] = data[key].astype(float)
    cfg = json.loads((RESULTS / exp / "config.json").read_text())["config"]
    return runs, cfg


def ptype(label: str) -> str:
    return label.split("(")[0]


def rolling(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing moving average along the last axis (shorter window at the start)."""
    c = np.cumsum(x, axis=-1)
    out = c.copy()
    out[..., w:] = c[..., w:] - c[..., :-w]
    n = np.minimum(np.arange(1, x.shape[-1] + 1), w)
    return out / n


def band(ax, y_seeds: np.ndarray, label: str, end_label: bool = True) -> None:
    """Mean line with a 95% CI band across seeds, colored by policy, labelled at its end."""
    m, h = mean_ci(y_seeds)
    t = np.arange(1, len(m) + 1)
    c = COLORS[ptype(label)]
    ax.fill_between(t, m - h, m + h, color=c, alpha=0.18, linewidth=0)
    ax.plot(t, m, color=c, linewidth=2, label=NAMES[ptype(label)])
    if end_label:
        ax._end_labels = getattr(ax, "_end_labels", []) + [(NAMES[ptype(label)], t[-1], m[-1])]


def place_end_labels(ax, min_gap_px: float = 12.0) -> None:
    """Write the series names at the line ends, nudged apart vertically so they never overlap."""
    items = getattr(ax, "_end_labels", [])
    if not items:
        return
    ax.figure.canvas.draw()  # fixes the axis limits so data -> pixel conversion is final
    to_px, to_data = ax.transData, ax.transData.inverted()
    pts = sorted((to_px.transform((x, y))[1], name, x) for name, x, y in items)
    ys = [pts[0][0]]
    for y, _, _ in pts[1:]:
        ys.append(max(y, ys[-1] + min_gap_px))
    for (y0, name, x), y in zip(pts, ys):
        x_px = to_px.transform((x, 0))[0]
        ax.annotate(name, xy=to_data.transform((x_px, y)), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT, annotation_clip=False)


def finish(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.margins(x=0)


def fig_cumulative_regret(exps: list[str], titles: list[str], fname: str, suptitle: str) -> None:
    """Top row: all policies. Bottom row: the learning policies only, zoomed in."""
    fig, axes = plt.subplots(2, len(exps), figsize=(5.2 * len(exps), 7.2), squeeze=False)
    for j, (exp, title) in enumerate(zip(exps, titles)):
        runs, _ = load(exp)
        for row, include_random in [(0, True), (1, False)]:
            ax = axes[row, j]
            for lab, r in runs.items():
                if ptype(lab) == "random" and not include_random:
                    continue
                band(ax, np.cumsum(r["regret"], axis=1), lab)
            ax.set_title(title if row == 0 else f"{title}: learners only (zoomed)")
            finish(ax, "round", "cumulative expected regret")
            ax.set_xlim(1, runs[next(iter(runs))]["regret"].shape[1] * 1.12)
    axes[0, 0].legend(loc="upper left")
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    for a in fig.axes:
        place_end_labels(a)
    fig.savefig(FIGS / fname)
    plt.close(fig)


def fig_like_rate() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    for ax, exp, title in zip(axes, ["logistic", "logistic_fixed"], ["Fresh candidates each round", "Same 20 candidates every round"]):
        runs, _ = load(exp)
        for lab, r in runs.items():
            band(ax, rolling(r["liked"], 100), lab)
        ax.set_title(title)
        finish(ax, "round", "like rate (trailing 100 rounds)")
        ax.set_ylim(0, 1)
        ax.set_xlim(1, 2250)
    axes[0].legend(loc="upper left", ncol=2)
    fig.suptitle("Shopper (b): how often the shopper likes the recommendation", x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    for a in fig.axes:
        place_end_labels(a)
    fig.savefig(FIGS / "like_rate_logistic.png")
    plt.close(fig)


def fig_drift() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    for ax, exp, title in zip(axes, ["linear_drift", "logistic_drift"], ["Shopper (a), linear", "Shopper (b), logistic"]):
        runs, cfg = load(exp)
        at = cfg["drift"]["at"]
        ax.axvline(at, color=TEXT2, linewidth=1, linestyle="--")
        ax.annotate("taste changes", (at, 1), xycoords=("data", "axes fraction"), xytext=(4, -10),
                    textcoords="offset points", fontsize=9, color=TEXT2)
        for lab, r in runs.items():
            if ptype(lab) != "random":
                band(ax, rolling(r["regret"], 50), lab)
        ax.set_title(title)
        finish(ax, "round", "regret per round (trailing 50)")
        ax.set_xlim(1, 2250)
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper right")
    fig.suptitle("Taste change at round 1000: every policy keeps trusting old data", x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    for a in fig.axes:
        place_end_labels(a)
    fig.savefig(FIGS / "drift_regret.png")
    plt.close(fig)


def fig_per_seed() -> None:
    """Final cumulative regret of every seed: shows that greedy fails on *some* shoppers, badly."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    for ax, exp, title in zip(axes, ["linear", "linear_fixed"], ["Fresh candidates each round", "Same 20 candidates every round"]):
        runs, _ = load(exp)
        labs = [lab for lab in runs if ptype(lab) != "random"]
        rng = np.random.default_rng(0)  # jitter only
        for i, lab in enumerate(labs):
            y = runs[lab]["regret"].sum(axis=1)
            x = i + rng.uniform(-0.18, 0.18, size=len(y))
            ax.scatter(x, y, s=22, color=COLORS[ptype(lab)], edgecolor="white", linewidth=0.8, zorder=3)
            m, h = mean_ci(y)
            ax.errorbar(i + 0.32, m, yerr=h, fmt="o", color=TEXT, markersize=4, capsize=3, linewidth=1.2)
        ax.set_xticks(range(len(labs)), [NAMES[ptype(lab)] for lab in labs])
        ax.set_title(title)
        ax.set_ylabel("final cumulative regret (one dot per seed)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Shopper (a): per-seed results (black = mean with 95% CI)", x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    for a in fig.axes:
        place_end_labels(a)
    fig.savefig(FIGS / "per_seed_linear.png")
    plt.close(fig)


def fig_sweep() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    for ax, exp, title in zip(axes, ["sweep_linear", "sweep_logistic"], ["Shopper (a), linear", "Shopper (b), logistic"]):
        runs, _ = load(exp)
        for kind in ["linucb", "lin_ts"]:
            pts = []
            for lab, r in runs.items():
                if ptype(lab) == kind:
                    scale = float(re.search(r"=([\d.]+)", lab).group(1))
                    m, h = mean_ci(r["regret"].sum(axis=1))
                    pts.append((scale, m, h))
            pts.sort()
            s, m, h = map(np.array, zip(*pts))
            ax.errorbar(s, m, yerr=h, color=COLORS[kind], linewidth=2, marker="o", markersize=6, capsize=3, label=NAMES[kind])
        gm, gh = mean_ci(runs["greedy"]["regret"].sum(axis=1))
        ax.axhspan(gm - gh, gm + gh, color=COLORS["greedy"], alpha=0.15, linewidth=0)
        ax.axhline(gm, color=COLORS["greedy"], linewidth=2, label="Greedy (no exploration)")
        ax.set_xscale("log")
        ax.set_title(title)
        finish(ax, "exploration scale (LinUCB alpha / Thompson v)", "final cumulative regret")
        ax.margins(x=0.08)
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper left")
    fig.suptitle("More exploration is not better here: sensitivity to the exploration scale", x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    for a in fig.axes:
        place_end_labels(a)
    fig.savefig(FIGS / "sweep_exploration.png")
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig_cumulative_regret(["linear", "logistic"], ["Shopper (a), linear", "Shopper (b), logistic"],
                          "regret_main.png", "Fresh random candidates each round")
    fig_cumulative_regret(["linear_fixed", "logistic_fixed"], ["Shopper (a), linear", "Shopper (b), logistic"],
                          "regret_fixed_candidates.png", "Same 20 candidates every round (no free exploration)")
    fig_like_rate()
    fig_drift()
    fig_per_seed()
    fig_sweep()
    print(f"wrote {len(list(FIGS.glob('*.png')))} figures to {FIGS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
