"""Evaluate the non-learning baselines (random, scripted) on the fixed val and test task lists.

    .venv/bin/python -m shoprl.webshop.run_baselines

Writes results/phase2/baselines/<agent>_<split>/ with config.json, summary.json and
episodes.jsonl (every transcript, for reading later).
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import yaml

from shoprl.bandits.run_phase1 import git_commit

from . import data as D
from .agents import RandomAgent, ScriptedAgent
from .env import WebShopTextEnv
from .evaluate import run_episode, summarize

ROOT = Path(__file__).resolve().parents[2]


def load_setup(cfg: dict):
    data = D.load(seed=cfg["data"]["seed"], n_test=cfg["data"]["n_test_products"], n_val=cfg["data"]["n_val_products"])
    env = WebShopTextEnv(data, max_steps=cfg["env"]["max_steps"])
    tasks = {s: D.task_list(data, s, cfg["eval"]["per_product"], cfg["eval"]["task_seed"]) for s in ["val", "test"]}
    return data, env, tasks


def code_sha() -> str:
    """Fingerprint of the code and configs that produced a run (works without git, e.g. on Kaggle)."""
    h = hashlib.sha256()
    files = sorted(list((ROOT / "shoprl").rglob("*.py")) + list((ROOT / "configs").glob("*.yaml")))
    for f in files:
        h.update(str(f.relative_to(ROOT)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def save(out_dir: Path, cfg: dict, extra: dict, episodes: list[dict], summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"config": cfg, **extra, "git_commit": git_commit(), "code_sha": code_sha(), "python": platform.python_version(),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "episodes.jsonl").open("w") as f:
        for e in episodes:
            f.write(json.dumps(e) + "\n")


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text())
    data, env, tasks = load_setup(cfg)
    out = ROOT / "results" / "phase2" / "baselines"
    for split, idx in tasks.items():
        eps = [run_episode(env, ScriptedAgent(), i) for i in idx]
        s = summarize(eps)
        save(out / f"scripted_{split}", cfg, {"agent": "scripted", "split": split}, eps, s)
        print(f"scripted  {split:4s} n={len(idx)}  success {s['success']['mean']:.3f} ± {s['success']['ci95']:.3f}"
              f"  reward {s['reward']['mean']:.3f} ± {s['reward']['ci95']:.3f}")

        eps = []
        for seed in cfg["eval"]["random_agent_seeds"]:
            eps += [dict(run_episode(env, RandomAgent(seed), i), seed=seed) for i in idx]
        s = summarize(eps)
        save(out / f"random_{split}", cfg, {"agent": "random", "split": split,
                                           "seeds": cfg["eval"]["random_agent_seeds"]}, eps, s)
        print(f"random    {split:4s} n={len(eps)}  success {s['success']['mean']:.3f} ± {s['success']['ci95']:.3f}"
              f"  reward {s['reward']['mean']:.3f} ± {s['reward']['ci95']:.3f}  bought {s['bought']['mean']:.2f}")


if __name__ == "__main__":
    main()
