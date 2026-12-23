"""Policy-gradient training for the shopping agent: REINFORCE with a baseline, and GRPO.

    python -m shoprl.agent.train_pg --algo reinforce --out OUT [--resume DIR] [--max-hours 11]

THE IDEA (both algorithms)
An episode is a whole shopping session: a sequence of (prompt_t, reply_t) pairs and one final
reward R (0..1) when the agent buys, or 0 if it never does. The policy gradient theorem says:

    gradient of expected reward  =  E[ sum_t  A * grad log pi(reply_t | prompt_t) ]

i.e. make every reply in a better-than-expected episode more likely, and every reply in a
worse-than-expected one less likely. A ("advantage") measures "better than expected". Because the
only reward comes at the end and we do not discount, every step of an episode shares the same A:
we cannot tell which step deserved the credit (the credit-assignment problem of delayed reward).

The two algorithms differ ONLY in how A is computed:
  REINFORCE + baseline:  A = R - b, where b is a running average of past rewards. Subtracting b does
                         not change the expected gradient but cuts its noise a lot.
  GRPO:                  play the SAME task G times; A_i = (R_i - mean_group) / (std_group + eps).
                         The group itself is the baseline: "was this attempt better than my other
                         attempts at this exact task?" No running average or value model needed.
Everything else (model, LoRA, prompts, learning rate, batch size in episodes, loss, budget) is
identical, so differences in results come from the advantage estimate alone. With one gradient
step per batch (the TRL default), GRPO's PPO-style ratio clipping is inactive, so we leave it out,
and we use no KL penalty (beta = 0, also TRL's current default).

Loss for a batch of episodes (minimised; the minus turns gradient ascent into descent):
    L = - (1 / num_episodes) * sum_episodes  A_e * sum_{steps t in e}  log pi(reply_t | prompt_t)

CHECKPOINTS
Kaggle sessions end after ~12 hours, so every `save_every` iterations we save the LoRA adapter,
the optimiser state, the baseline, the iteration counter, the random-number-generator states and the
log. `--resume DIR` continues exactly where a previous run stopped.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ..webshop.env import WebShopTextEnv
from ..webshop.evaluate import summarize
from ..bandits.run_phase1 import git_commit
from ..webshop.run_baselines import ROOT, code_sha, load_setup
from .llm import LLMPolicy
from .rollout import rollout


def advantages(algo: str, rewards: np.ndarray, groups: np.ndarray, baseline: float, eps: float = 1e-4) -> np.ndarray:
    """A for each episode. `groups[i]` says which task-group episode i belongs to (GRPO only)."""
    if algo == "reinforce":
        return rewards - baseline
    if algo == "grpo":
        adv = np.zeros_like(rewards)
        for g in np.unique(groups):
            m = groups == g
            adv[m] = (rewards[m] - rewards[m].mean()) / (rewards[m].std() + eps)
        return adv
    raise ValueError(algo)


def sample_tasks(rng: random.Random, train_by_asin: dict[str, list[int]], n_tasks: int) -> list[int]:
    """Uniform over training products, then uniform over that product's goals (so the product with
    558 option combinations is not 558x more likely than one with a single goal)."""
    asins = sorted(train_by_asin)
    return [rng.choice(train_by_asin[rng.choice(asins)]) for _ in range(n_tasks)]


def policy_loss(policy: LLMPolicy, episodes: list[dict], adv: np.ndarray, micro_batch: int) -> float:
    """Accumulate gradients of L over all steps of all episodes, in memory-sized micro-batches."""
    items = [(st["prompt_ids"], st["completion_ids"], float(a))
             for ep, a in zip(episodes, adv) if a != 0.0 for st in ep["transcript"]]
    total = 0.0
    n_eps = len(episodes)
    for i in range(0, len(items), micro_batch):
        chunk = items[i : i + micro_batch]
        logp = policy.completion_logprobs([c[0] for c in chunk], [c[1] for c in chunk])
        a = torch.tensor([c[2] for c in chunk], device=logp.device)
        loss = -(a * logp).sum() / n_eps
        loss.backward()
        total += loss.item()
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["reinforce", "grpo"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None, help="a previous run's output dir to continue from")
    ap.add_argument("--config", default=str(ROOT / "configs" / "phase2.yaml"))
    ap.add_argument("--max-hours", type=float, default=11.0, help="save and stop cleanly after this")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    tc = cfg["train"]
    seed = args.seed if args.seed is not None else tc["seed"]
    out = Path(args.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    data, env0, tasks = load_setup(cfg)
    train_by_asin: dict[str, list[int]] = {}
    for i, g in enumerate(data.goals):
        if data.split_of_asin[g["asin"]] == "train":
            train_by_asin.setdefault(g["asin"], []).append(i)
    val_tasks = tasks["val"][: tc["val_tasks"]]

    # Resume: load the newest checkpoint from --resume (a previous run's output) if there is one.
    state, adapter = None, None
    for d in [out / "ckpt", Path(args.resume) / "ckpt" if args.resume else None]:
        if d is not None and (d / "state.json").exists():
            state, adapter = json.loads((d / "state.json").read_text()), d / "adapter"
            log_src = d.parent / "log.jsonl"
            if log_src.exists() and log_src.resolve() != (out / "log.jsonl").resolve():
                (out / "log.jsonl").write_text(log_src.read_text())
            break

    torch.manual_seed(seed)  # LoRA's starting weights are random: make them the same every run
    policy = LLMPolicy(tc["model"], lora=tc["lora"], adapter_path=adapter, gen_batch_size=tc["gen_batch_size"])
    if hasattr(policy.model, "gradient_checkpointing_enable"):
        policy.model.gradient_checkpointing_enable()
        policy.model.enable_input_require_grads()
    params = [p for p in policy.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=0.0)

    it, baseline = 0, 0.0
    rng = random.Random(seed)
    if state is not None:
        it, baseline = state["iteration"], state["baseline"]
        opt.load_state_dict(torch.load(adapter.parent / "optimizer.pt", map_location=policy.device))
        rng.setstate(tuple(state["py_rng"][:1]) + (tuple(state["py_rng"][1]),) + tuple(state["py_rng"][2:]))
        print(f"resumed at iteration {it} (baseline {baseline:.3f})", flush=True)

    batch, G = tc["episodes_per_iter"], tc["group_size"]
    envs = [WebShopTextEnv(data, env0.search_engine, max_steps=cfg["env"]["max_steps"]) for _ in range(batch)]
    meta = {"config": cfg, "algo": args.algo, "seed": seed, "torch": torch.__version__,
            "git_commit": git_commit(), "code_sha": code_sha()}
    (out / "run_config.json").write_text(json.dumps(meta, indent=2))

    def save_ckpt() -> None:
        d = out / "ckpt"
        policy.model.save_pretrained(str(d / "adapter"))
        torch.save(opt.state_dict(), d / "optimizer.pt")
        st = rng.getstate()
        (d / "state.json").write_text(json.dumps({
            "iteration": it, "baseline": baseline, "algo": args.algo, "seed": seed,
            "py_rng": [st[0], list(st[1]), st[2]],
        }))

    def evaluate_val() -> dict:
        val_envs = envs[: tc["gen_batch_size"]]
        eps = []
        for i in range(0, len(val_tasks), len(val_envs)):
            eps += rollout(policy, val_envs, val_tasks[i : i + len(val_envs)], temperature=0.0)
        s = summarize(eps)
        return {k: s[k]["mean"] for k in ["success", "reward", "bought", "invalid", "steps"]}

    if it == 0 and not (out / "log.jsonl").exists():
        v = evaluate_val()
        with (out / "log.jsonl").open("a") as f:
            f.write(json.dumps({"iteration": 0, "episodes": 0, "val": v}) + "\n")
        print(f"iter 0 val {v}", flush=True)

    while it < tc["iterations"]:
        t0 = time.time()
        if args.algo == "grpo":  # batch/G tasks, each played G times
            tl = [t for t in sample_tasks(rng, train_by_asin, batch // G) for _ in range(G)]
        else:
            tl = sample_tasks(rng, train_by_asin, batch)
        groups = np.repeat(np.arange(len(tl) // G), G) if args.algo == "grpo" else np.arange(len(tl))
        policy.model.eval()
        eps = rollout(policy, envs, tl, temperature=tc["temperature"], keep_tokens=True,
                      seed=seed * 100_000 + it)  # per-iteration seed: resumed runs replay exactly
        rewards = np.array([e["reward"] for e in eps])
        adv = advantages(args.algo, rewards, groups, baseline)

        policy.model.train()
        opt.zero_grad(set_to_none=True)
        loss = policy_loss(policy, eps, adv, tc["micro_batch"])
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, tc["max_grad_norm"]))
        opt.step()
        # The REINFORCE baseline: exponential moving average of rewards seen so far.
        baseline = tc["baseline_decay"] * baseline + (1 - tc["baseline_decay"]) * float(rewards.mean())
        it += 1

        rec = {
            "iteration": it, "episodes": it * batch, "loss": loss, "grad_norm": gnorm,
            "reward": float(rewards.mean()), "success": float(np.mean([e["success"] for e in eps])),
            "bought": float(np.mean([e["bought"] for e in eps])),
            "invalid": float(np.mean([e["invalid"] for e in eps])),
            "steps": float(np.mean([e["steps"] for e in eps])),
            "nonzero_adv_frac": float(np.mean(adv != 0)), "baseline": baseline,
            "seconds": round(time.time() - t0, 1),
        }
        if torch.cuda.is_available():
            rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if it % tc["eval_every"] == 0 or it == tc["iterations"]:
            rec["val"] = evaluate_val()
        with (out / "log.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if it % 5 == 0 or "val" in rec:
            sample = eps[int(np.argmax(rewards))]  # keep one transcript per logged iteration
            with (out / "samples.jsonl").open("a") as f:
                f.write(json.dumps({"iteration": it, "reward": sample["reward"], "goal_idx": sample["goal_idx"],
                                    "actions": [s["action"] for s in sample["transcript"]]}) + "\n")
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)

        if it % tc["save_every"] == 0 or it == tc["iterations"]:
            save_ckpt()
        if time.time() - t_start > args.max_hours * 3600:
            save_ckpt()
            print(f"time budget reached at iteration {it}; resume with --resume", flush=True)
            return
    save_ckpt()
    print("done", flush=True)


if __name__ == "__main__":
    main()
