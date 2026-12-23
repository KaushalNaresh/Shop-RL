"""Run an agent on a fixed list of tasks and record what happened.

Metrics (all computed per episode, then averaged over tasks):
    success       reward == 1.0 (a perfect purchase)
    reward        WebShop score in [0, 1] (0 if the agent never bought anything)
    steps         actions taken
    invalid       actions that did nothing (unparseable or not on the page)
    bought        did the episode end with a purchase at all?
Every episode's full transcript (observations and actions) is kept, because Phase 3 needs to
read them.
"""

from __future__ import annotations

import numpy as np

from .env import WebShopTextEnv


def run_episode(env: WebShopTextEnv, agent, goal_idx: int) -> dict:
    obs = env.reset(goal_idx)
    history, transcript, reward, info = [], [], 0.0, {}
    done = False
    while not done:
        available = env.available_actions()
        action = agent.act(obs, available, history)
        transcript.append({"obs": obs, "action": action})
        obs, reward, done, info = env.step(action)
        transcript[-1]["valid"] = info["valid"]
        history.append(action)
    return {
        "goal_idx": goal_idx,
        "reward": reward,
        "success": reward >= 1.0 - 1e-9,
        "steps": env.steps,
        "invalid": sum(not t["valid"] for t in transcript),
        "bought": "reward_info" in info,
        "reward_info": info.get("reward_info"),
        "transcript": transcript,
    }


def summarize(episodes: list[dict]) -> dict:
    from shoprl.bandits.stats import mean_ci

    out = {"n_episodes": len(episodes)}
    for key in ["success", "reward", "steps", "invalid", "bought"]:
        m, h = mean_ci(np.array([float(e[key]) for e in episodes]))
        out[key] = {"mean": float(m), "ci95": float(h)}
    return out
