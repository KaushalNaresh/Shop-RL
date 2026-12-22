"""Run a policy against a simulated shopper and record what happened.

Regret is the standard bandit measure of "how much did we lose by not knowing the taste":

    regret_t = max_{x in candidates_t} E[r | x]  -  E[r | x_chosen_t]

We use *expected* rewards (the shopper's true means), not the noisy observed rewards,
so regret measures decision quality, not luck. Cumulative regret is the running sum.
A policy that learns has cumulative regret that flattens out; a policy that does not
learn (random) has regret that grows linearly with t.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalog import Catalog
from .policies import Policy
from .shoppers import Shopper, TasteConfig, drifted_taste, sample_taste


@dataclass
class Environment:
    """Everything random about one seed, drawn up front so every policy faces the same draws.

    Within a seed, every policy sees the same shopper, the same candidate sets in the same
    order and the same noise. Differences between policies then come from their choices,
    not from luck in the draws.
    """

    catalog: Catalog
    shoppers: list[Shopper]  # shoppers[0] for t < drift_at, shoppers[1] after (if drifting)
    drift_at: int | None
    candidates: np.ndarray  # (T, K) product indices
    gaussian: np.ndarray  # (T,) standard-normal draws for the linear shopper's noise
    uniform: np.ndarray  # (T,) uniform draws for the logistic shopper's like/dislike

    @property
    def T(self) -> int:
        return self.candidates.shape[0]

    def shopper_at(self, t: int) -> Shopper:
        if self.drift_at is not None and t >= self.drift_at:
            return self.shoppers[1]
        return self.shoppers[0]


def make_environment(
    catalog: Catalog,
    rng: np.random.Generator,
    *,
    kind: str,
    T: int,
    K: int,
    taste: TasteConfig,
    noise_sd: float = 1.0,
    drift_at: int | None = None,
    drift_rho: float = 0.0,
    fixed_candidates: bool = False,
) -> Environment:
    theta = sample_taste(catalog, rng, taste)
    shoppers = [Shopper(kind, theta, noise_sd)]
    if drift_at is not None:
        shoppers.append(Shopper(kind, drifted_taste(theta, catalog, rng, taste, drift_rho), noise_sd))
    # Each round: K distinct products drawn uniformly from the catalog.
    candidates = np.stack([rng.choice(len(catalog), size=K, replace=False) for _ in range(T)])
    if fixed_candidates:
        # Diagnostic: the same K products every round (a classic multi-armed bandit).
        # Removes the "free exploration" that fresh random candidates give a greedy policy.
        candidates = np.tile(candidates[0], (T, 1))
    return Environment(
        catalog=catalog,
        shoppers=shoppers,
        drift_at=drift_at,
        candidates=candidates,
        gaussian=rng.standard_normal(T),
        uniform=rng.uniform(size=T),
    )


def run(policy: Policy, env: Environment) -> dict[str, np.ndarray]:
    """One run of the select -> observe -> update loop. Returns per-round arrays."""
    T = env.T
    out = {
        "regret": np.zeros(T),  # expected regret this round
        "expected_reward": np.zeros(T),  # true mean reward of the chosen item
        "reward": np.zeros(T),  # observed reward
        "liked": np.zeros(T, dtype=bool),
        "best_pick": np.zeros(T, dtype=bool),  # did we pick the truly best candidate?
    }
    X_all = env.catalog.X
    for t in range(T):
        X = X_all[env.candidates[t]]
        i = policy.select(X)  # the policy sees only candidate features

        shopper = env.shopper_at(t)
        means = shopper.expected_reward(X)  # environment-side only, used for scoring
        r, liked = shopper.feedback(X[i], env.gaussian[t], env.uniform[t])
        policy.update(X[i], r)  # the policy sees only the observed reward

        out["regret"][t] = means.max() - means[i]
        out["expected_reward"][t] = means[i]
        out["reward"][t] = r
        out["liked"][t] = liked
        out["best_pick"][t] = means[i] >= means.max() - 1e-12
    return out
