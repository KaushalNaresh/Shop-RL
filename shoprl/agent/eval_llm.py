"""Evaluate a language-model policy (untrained, or with a trained LoRA adapter) on fixed task lists.

    python -m shoprl.agent.eval_llm --model Qwen/Qwen2.5-1.5B-Instruct --splits val test \
        --out results/phase2/prompted_1.5b [--adapter path/to/lora] [--limit 16]

By default greedy decoding (temperature 0), so a given model + prompt gives one deterministic answer
per task (up to tiny GPU floating-point differences). With --temperature T > 0 the model samples, as
it does during RL training; --samples K plays every task K times (seeded). Sampled runs measure how
often the policy stumbles on a reward by chance, which is all the signal policy gradient gets. Writes, per split: config.json, summary.json and
episodes.jsonl with full transcripts, in the same format as the non-learning baselines.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml

from ..webshop.env import WebShopTextEnv
from ..webshop.evaluate import summarize
from ..webshop.run_baselines import ROOT, load_setup, save
from .llm import LLMPolicy
from .rollout import rollout


def evaluate(policy: LLMPolicy, data, tasks: list[int], batch: int, max_steps: int, search=None,
             temperature: float = 0.0, seed: int = 0) -> list[dict]:
    envs = [WebShopTextEnv(data, search, max_steps=max_steps) for _ in range(batch)]
    for e in envs[1:]:
        e.search_engine = envs[0].search_engine  # share one index
    episodes = []
    for i in range(0, len(tasks), batch):
        episodes += rollout(policy, envs, tasks[i : i + batch], temperature=temperature,
                            seed=None if temperature == 0 else seed * 10_000 + i)
        print(f"  {min(i + batch, len(tasks))}/{len(tasks)} episodes", flush=True)
    return episodes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32, help="episodes played in parallel")
    ap.add_argument("--limit", type=int, default=None, help="only the first N tasks (debugging)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=1, help="plays per task (only with --temperature > 0)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=str(ROOT / "configs" / "phase2.yaml"))
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    data, env, tasks = load_setup(cfg)
    policy = LLMPolicy(args.model, adapter_path=args.adapter, gen_batch_size=args.batch)
    for split in args.splits:
        idx = tasks[split][: args.limit] if args.limit else tasks[split]
        idx = [g for g in idx for _ in range(args.samples)]
        t0 = time.time()
        eps = evaluate(policy, data, idx, args.batch, cfg["env"]["max_steps"], env.search_engine,
                       args.temperature, args.seed)
        s = summarize(eps)
        extra = {"agent": "llm", "model": args.model, "adapter": args.adapter, "split": split,
                 "decoding": "greedy" if args.temperature == 0 else f"sample T={args.temperature}",
                 "samples": args.samples, "seed": args.seed, "runtime_seconds": round(time.time() - t0, 1)}
        save(Path(args.out) / split, cfg, extra, eps, s)
        print(f"{split}: n={len(idx)} success {s['success']['mean']:.3f} ± {s['success']['ci95']:.3f} "
              f"reward {s['reward']['mean']:.3f} ± {s['reward']['ci95']:.3f} "
              f"invalid {s['invalid']['mean']:.2f} bought {s['bought']['mean']:.2f}", flush=True)


if __name__ == "__main__":
    main()
