"""Make every Phase 2 figure from saved results (no GPU needed).

    .venv/bin/python -m shoprl.agent.plot_phase2

Reads results/phase2/{baselines,prompted_*,trained_*,train_*}/, writes figures/phase2/*.png.
Error bars are 95% confidence intervals: over tasks for baselines, over training seeds for RL.\nRL runs: seed 0 in results/phase2/train_<algo>, seeds 1-2 in results/phase2/seeds/<algo>_s<n>/. Methods whose results are missing are skipped.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Reuse Phase 1's plot style (fonts, grid, colors of text).
from ..bandits.plot_phase1 import GRID, TEXT, TEXT2, rolling  # noqa: F401  (importing applies rcParams)

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "phase2"
FIGS = ROOT / "figures" / "phase2"

# Color follows the method in every figure; non-learning baselines are grays.
METHODS = [  # (label, results folder for the test split, color)
    ("Random", "baselines/random_test", "#b5b5b5"),
    ("Prompted 1.5B", "prompted_1.5b/test", "#8c8c8c"),
    ("Prompted 0.5B", "prompted_0.5b/test", "#6b6b6b"),
    ("REINFORCE 0.5B", "trained_reinforce/test", "#f47230"),
    ("GRPO 0.5B", "trained_grpo/test", "#257de0"),
    ("Scripted (rules)", "baselines/scripted_test", "#3d3d3d"),
]
ALGO_COLOR = {"reinforce": "#f47230", "grpo": "#257de0"}
ALGO_NAME = {"reinforce": "REINFORCE", "grpo": "GRPO"}
SEEDS = [0, 1, 2]


def run_dirs(algo: str) -> list[tuple[Path, Path]]:
    """(training dir, evaluation dir) for each seed. Seed 0 lives at the top level of results/phase2."""
    out = []
    for s in SEEDS:
        base = RES if s == 0 else RES / "seeds" / f"{algo}_s{s}"
        if (base / f"train_{algo}" / "log.jsonl").exists():
            out.append((base / f"train_{algo}", base / f"trained_{algo}"))
    return out


def train_logs(algo: str) -> list[list[dict]]:
    return [[json.loads(l) for l in (tr / "log.jsonl").read_text().splitlines()] for tr, _ in run_dirs(algo)]


def seed_ci(x: list[float]) -> float:
    """95% t-interval half-width across seeds."""
    from scipy import stats

    x = np.asarray(x, float)
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def test_rows(metric: str) -> list[tuple[str, float, float, str]]:
    """(label, mean, ci, color). Baselines: CI over tasks. RL methods: mean of seeds, CI over seeds."""
    rows = []
    for name, d, color in METHODS:
        algo = next((a for a in ALGO_NAME if f"trained_{a}/" in d), None)
        if algo:
            vals = [json.loads((te / "test" / "summary.json").read_text())[metric]["mean"]
                    for _, te in run_dirs(algo) if (te / "test" / "summary.json").exists()]
            if vals:
                rows.append((f"{name} ({len(vals)} seeds)", float(np.mean(vals)), seed_ci(vals), color))
        elif (RES / d / "summary.json").exists():
            sm = json.loads((RES / d / "summary.json").read_text())[metric]
            rows.append((name, sm["mean"], sm["ci95"], color))
    return rows


def test_bars() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for ax, metric, title in [(axes[0], "success", "Success rate (exact match)"),
                              (axes[1], "reward", "Average reward (partial credit)")]:
        rows = test_rows(metric)
        y = np.arange(len(rows))
        m, ci = [r[1] for r in rows], [r[2] for r in rows]
        ax.barh(y, m, xerr=ci, color=[r[3] for r in rows], height=0.6,
                error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
        for yi, v, e in zip(y, m, ci):
            ax.text(v + e + 0.02, yi, f"{v:.2f}", va="center", color=TEXT, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [r[0] for r in rows])
    axes[0].invert_yaxis()
    fig.suptitle("Held-out test tasks (n = 194). 95% CI: over tasks for baselines, over training seeds for RL.",
                 x=0.01, ha="left", color=TEXT2, fontsize=9)
    fig.savefig(FIGS / "test_comparison.png")
    plt.close(fig)


def learning_curves() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for algo in ["reinforce", "grpo"]:
        logs = train_logs(algo)
        if not logs:
            continue
        c, nm = ALGO_COLOR[algo], ALGO_NAME[algo]
        for ax, key in [(axes[0], "reward"), (axes[1], "steps")]:
            curves = []
            for log in logs:  # one thin line per seed
                tr = [r for r in log if key in r and "episodes" in r and r["iteration"] > 0]
                it = np.array([r["iteration"] for r in tr])
                v = rolling(np.array([r[key] for r in tr]), 10)
                ax.plot(it, v, color=c, alpha=0.3, lw=1)
                curves.append(v)
            n = min(len(v) for v in curves)
            ax.plot(it[:n], np.mean([v[:n] for v in curves], 0), color=c, lw=2.2,
                    label=f"{nm}: training episodes (10-iter avg; thin = each seed)")
        vit = [r["iteration"] for r in logs[0] if "val" in r]
        for key, ax, style in [("reward", axes[0], "o--"), ("success", axes[2], "o-")]:
            vals = np.array([[r["val"][key] for r in log if "val" in r] for log in logs])
            ax.errorbar(vit, vals.mean(0), yerr=[seed_ci(vals[:, j]) for j in range(vals.shape[1])], fmt=style,
                        color=c, ms=6, lw=1.2, capsize=2, markeredgecolor="white",
                        label=f"{nm}: validation (greedy, mean of {len(logs)} seeds)")
    axes[0].set_title("Reward")
    axes[1].set_title("Steps per training episode")
    axes[2].set_title("Validation success (52 tasks)")
    axes[2].set_ylim(0, 0.5)
    axes[0].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("training iteration (32 episodes each)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8)
    fig.savefig(FIGS / "learning_curves.png")
    plt.close(fig)


def signal_fraction() -> None:
    """Share of episodes with a non-zero advantage: how much of each batch actually taught anything."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    curves = []
    for log in train_logs("grpo"):
        tr = [r for r in log if "nonzero_adv_frac" in r]
        it = np.array([r["iteration"] for r in tr])
        v = rolling(np.array([r["nonzero_adv_frac"] for r in tr]), 10)
        ax.plot(it, v, color=ALGO_COLOR["grpo"], alpha=0.3, lw=1)
        curves.append(v)
    if curves:
        ax.plot(it, np.mean(curves, 0), color=ALGO_COLOR["grpo"], lw=2.2)
    ax.set_ylim(0, 1)
    ax.set_title("GRPO: share of episodes that carry a learning signal")
    ax.set_xlabel("training iteration (10-iter avg; thin = each seed)")
    ax.set_ylabel("non-zero advantage")
    fig.savefig(FIGS / "grpo_signal_fraction.png")
    plt.close(fig)


def success_by_options() -> None:
    """Test success split by how many options (size, colour, ...) the task asks for."""
    from ..webshop import data as D

    goals = D.load().goals
    groups = ["0 options", "1 option", "2+ options"]
    rows = []
    for name, d, color in METHODS:
        algo = next((x for x in ALGO_NAME if f"trained_{x}/" in d), None)
        files = [te / "test" / "episodes.jsonl" for _, te in run_dirs(algo)] if algo else [RES / d / "episodes.jsonl"]
        files = [f for f in files if f.exists()]
        if not files or name == "Random":
            continue
        eps = [json.loads(l) for f in files for l in f.read_text().splitlines()]  # RL: all seeds pooled
        by = {g: [] for g in groups}
        for e in eps:
            by[groups[min(len(goals[e["goal_idx"]]["goal_options"]), 2)]].append(e["success"])
        rows.append((name, color, [np.mean(by[g]) for g in groups], [len(by[g]) for g in groups]))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.8 / max(len(rows), 1)
    x = np.arange(len(groups))
    for k, (name, color, m, _) in enumerate(rows):
        ax.bar(x + (k - (len(rows) - 1) / 2) * w, m, width=w * 0.9, color=color, label=name)
    ns = rows[0][3] if rows else [0, 0, 0]  # task counts (first row is a single-run baseline)
    ax.set_xticks(x, [f"{g}\n(n = {n})" for g, n in zip(groups, ns)])
    ax.set_ylim(0, 1)
    ax.set_ylabel("test success rate")
    ax.set_title("Trained agents only succeed when there is nothing to choose (RL: 3 seeds pooled)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(FIGS / "success_by_options.png")
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    test_bars()
    learning_curves()
    signal_fraction()
    success_by_options()
    print("wrote", sorted(p.name for p in FIGS.glob("*.png")))


if __name__ == "__main__":
    main()
