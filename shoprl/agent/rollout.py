"""Play many WebShop episodes at once with a language-model policy.

All episodes advance in lock-step: at each step we collect the prompts of every episode that is
still running, generate replies for all of them in one batch (much faster on a GPU), parse each
reply into an action and step its environment.

For training we keep, for every step, the exact prompt tokens and the reply tokens the model
produced. Policy-gradient methods need log pi(reply | prompt) for exactly those tokens.
"""

from __future__ import annotations

from ..webshop.agents import instruction_of
from ..webshop.env import WebShopTextEnv
from .llm import LLMPolicy
from .prompts import messages, parse_reply


def rollout(
    policy: LLMPolicy,
    envs: list[WebShopTextEnv],
    goal_idxs: list[int],
    temperature: float,
    seed: int | None = None,
    keep_tokens: bool = False,
) -> list[dict]:
    assert len(envs) >= len(goal_idxs)
    n = len(goal_idxs)
    obs = [envs[i].reset(g) for i, g in enumerate(goal_idxs)]
    eps = [{"goal_idx": g, "steps": [], "reward": 0.0, "done": False, "info": {}} for g in goal_idxs]
    step_no = 0
    while True:
        active = [i for i in range(n) if not eps[i]["done"]]
        if not active:
            break
        prompts, avail = [], {}
        for i in active:
            env = envs[i]
            avail[i] = env.available_actions()
            history = [s["action"] for s in eps[i]["steps"]]
            msgs = messages(instruction_of(obs[i]), obs[i], avail[i], history, env.max_steps - env.steps)
            prompts.append(policy.prompt_ids(msgs))
        replies = policy.generate(prompts, temperature=temperature,
                                  seed=None if seed is None else seed * 1000 + step_no)
        for i, p, r in zip(active, prompts, replies):
            text = policy.decode(r)
            action = parse_reply(text)
            step = {"obs": obs[i], "reply": text, "action": action}
            obs[i], reward, done, info = envs[i].step(action)
            step["valid"] = info["valid"]
            if keep_tokens:
                step["prompt_ids"], step["completion_ids"] = p, r
            eps[i]["steps"].append(step)
            if done:
                eps[i].update(done=True, reward=reward, info=info)
        step_no += 1

    out = []
    for e in eps:
        info = e["info"]
        out.append({
            "goal_idx": e["goal_idx"],
            "reward": e["reward"],
            "success": e["reward"] >= 1.0 - 1e-9,
            "steps": len(e["steps"]),
            "invalid": sum(not s["valid"] for s in e["steps"]),
            "bought": "reward_info" in info,
            "reward_info": info.get("reward_info"),
            "transcript": e["steps"],
        })
    return out
