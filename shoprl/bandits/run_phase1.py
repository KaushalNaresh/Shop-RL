"""Run the Phase 1 experiments from configs/phase1.yaml.

    .venv/bin/python -m shoprl.bandits.run_phase1                    # everything
    .venv/bin/python -m shoprl.bandits.run_phase1 --only linear      # one experiment
    .venv/bin/python -m shoprl.bandits.run_phase1 --n-seeds 3        # quick smoke run

For each experiment, writes to results/phase1/<experiment>/:
    config.json   the fully resolved config, the list of seeds, git commit and package versions
    runs.npz      per-seed, per-round arrays for every policy
    summary.json  headline numbers with 95% confidence intervals
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
import yaml

from .catalog import make_catalog
from .policies import make_policy
from .shoppers import TasteConfig
from .simulate import make_environment, run
from .stats import mean_ci

ROOT = Path(__file__).resolve().parents[2]


def policy_label(spec: dict) -> str:
    if "label" in spec:
        return spec["label"]
    params = ",".join(f"{k}={v}" for k, v in spec.items() if k != "type")
    return f"{spec['type']}({params})" if params else spec["type"]


def resolve(cfg: dict, name: str) -> dict:
    """Merge the defaults with one experiment's settings."""
    exp = copy.deepcopy(cfg["experiments"][name])
    out = copy.deepcopy(cfg["defaults"])
    out["taste"].update(exp.pop("taste", {}))
    out.update(exp)
    out["name"] = name
    out["catalog"] = cfg["catalog"]
    return out


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def run_experiment(exp: dict, n_seeds: int | None = None) -> dict[str, dict[str, np.ndarray]]:
    if n_seeds is not None:
        exp["n_seeds"] = n_seeds
    catalog = make_catalog(exp["catalog"]["n_products"], exp["catalog"]["seed"])
    taste = TasteConfig(**exp["taste"])
    shopper = exp["shopper"]
    drift = exp.get("drift") or {}
    labels = [policy_label(p) for p in exp["policies"]]
    seeds = [exp["base_seed"] + i for i in range(exp["n_seeds"])]
    exp["seeds"] = seeds

    results = {lab: {} for lab in labels}
    for seed in seeds:
        # One independent random stream for the environment, and one per policy.
        streams = np.random.SeedSequence(seed).spawn(1 + len(labels))
        env = make_environment(
            catalog,
            np.random.default_rng(streams[0]),
            kind=shopper["kind"],
            T=exp["T"],
            K=exp["K"],
            taste=taste,
            noise_sd=shopper.get("noise_sd", 1.0),
            drift_at=drift.get("at"),
            drift_rho=drift.get("rho", 0.0),
            fixed_candidates=exp.get("fixed_candidates", False),
        )
        for spec, lab, stream in zip(exp["policies"], labels, streams[1:]):
            spec = dict(spec)
            if spec["type"] != "random":
                spec.setdefault("lam", exp["ridge_lambda"])
            policy = make_policy(spec, catalog.d, np.random.default_rng(stream))
            for key, arr in run(policy, env).items():
                results[lab].setdefault(key, []).append(arr)
    return {lab: {k: np.stack(v) for k, v in res.items()} for lab, res in results.items()}


def ci_dict(values: np.ndarray) -> dict:
    m, h = mean_ci(values)
    return {"mean": float(m), "ci95": float(h), "low": float(m - h), "high": float(m + h)}


def summarize(exp: dict, results: dict) -> dict:
    T = exp["T"]
    tail = slice(T - 500, T)  # last 500 rounds: how good the policy is once it has learned
    summary = {"experiment": exp["name"], "n_seeds": exp["n_seeds"], "T": T, "policies": {}}
    for lab, r in results.items():
        cum = r["regret"].sum(axis=1)
        s = {
            "final_cumulative_regret": ci_dict(cum),
            "like_rate_all": ci_dict(r["liked"].mean(axis=1)),
            "like_rate_last500": ci_dict(r["liked"][:, tail].mean(axis=1)),
            "expected_reward_last500": ci_dict(r["expected_reward"][:, tail].mean(axis=1)),
            "best_pick_rate_last500": ci_dict(r["best_pick"][:, tail].mean(axis=1)),
            "regret_per_round_last500": ci_dict(r["regret"][:, tail].mean(axis=1)),
        }
        if exp.get("drift"):
            at = exp["drift"]["at"]
            s["regret_before_drift"] = ci_dict(r["regret"][:, :at].sum(axis=1))
            s["regret_after_drift"] = ci_dict(r["regret"][:, at:].sum(axis=1))
            s["regret_per_round_200_before_drift"] = ci_dict(r["regret"][:, at - 200 : at].mean(axis=1))
            s["regret_per_round_200_after_drift"] = ci_dict(r["regret"][:, at : at + 200].mean(axis=1))
        summary["policies"][lab] = s

    # Paired comparisons: within a seed every policy faced the same shopper and the same draws,
    # so we take the per-seed difference in cumulative regret and put a CI on that difference.
    paired = {}
    for ref in ["random", "greedy"]:
        if ref not in results:
            continue
        ref_cum = results[ref]["regret"].sum(axis=1)
        for lab, r in results.items():
            if lab != ref:
                paired[f"{lab} minus {ref}"] = ci_dict(r["regret"].sum(axis=1) - ref_cum)
    summary["paired_cumulative_regret_difference"] = paired
    return summary


def save(exp: dict, results: dict, summary: dict, out_dir: Path, seconds: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "config": exp,
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "runtime_seconds": round(seconds, 1),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    arrays = {}
    for lab, r in results.items():
        for key, arr in r.items():
            arrays[f"{lab}|{key}"] = arr.astype(np.float32) if arr.dtype != bool else arr
    np.savez_compressed(out_dir / "runs.npz", **arrays)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "phase1.yaml"))
    ap.add_argument("--only", nargs="*", help="experiment names to run (default: all)")
    ap.add_argument("--n-seeds", type=int, default=None, help="override n_seeds (for quick checks)")
    ap.add_argument("--out", default=str(ROOT / "results" / "phase1"))
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    catalog = make_catalog(cfg["catalog"]["n_products"], cfg["catalog"]["seed"])
    catalog.to_csv(Path(args.out) / "catalog.csv")  # for inspection

    for name in args.only or list(cfg["experiments"]):
        exp = resolve(cfg, name)
        t0 = time.time()
        results = run_experiment(exp, args.n_seeds)
        summary = summarize(exp, results)
        save(exp, results, summary, Path(args.out) / name, time.time() - t0)
        print(f"\n== {name} ({exp['n_seeds']} seeds, {time.time() - t0:.0f}s) ==")
        for lab, s in summary["policies"].items():
            c, lr = s["final_cumulative_regret"], s["like_rate_last500"]
            print(f"  {lab:24s} cum. regret {c['mean']:8.1f} ± {c['ci95']:6.1f}   like rate (last 500) {lr['mean']:.3f} ± {lr['ci95']:.3f}")


if __name__ == "__main__":
    main()
