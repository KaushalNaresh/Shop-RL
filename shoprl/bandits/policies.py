"""Bandit policies, written from scratch in numpy.

Interface (all a policy ever sees):
    select(X)     X is a (K, d) array: features of the K candidate products this round.
                  Returns the index of the chosen candidate.
    update(x, r)  x is the chosen product's features, r the observed reward.

No policy is given the shopper or the true taste vector.

The three learning policies share one model: Bayesian linear regression, also known as
ridge regression. After observing pairs (x_s, r_s) for s = 1..t:

    A_t = lambda * I + sum_s x_s x_s^T        (d x d "precision" matrix)
    b_t = sum_s r_s x_s
    theta_hat_t = A_t^{-1} b_t                (ridge estimate of the taste vector)

With a Normal(0, sigma^2 / lambda * I) prior on theta and Gaussian noise with sd sigma,
the posterior over theta is exactly Normal(theta_hat_t, sigma^2 * A_t^{-1}).
The policies differ only in how they use this to choose:

    greedy:   argmax_x  theta_hat . x                          (pure exploitation)
    LinUCB:   argmax_x  theta_hat . x + alpha * sqrt(x^T A^{-1} x)
                        (optimism: add a bonus where we are uncertain)
    LinTS:    sample theta_tilde ~ Normal(theta_hat, v^2 A^{-1}),
              then argmax_x  theta_tilde . x
                        (probability matching: pick each item with the probability
                         that it is the best, under our current beliefs)
"""

from __future__ import annotations

import numpy as np


def argmax_random_tiebreak(scores: np.ndarray, rng: np.random.Generator) -> int:
    """argmax that breaks ties at random (matters at t=0, when all scores are equal)."""
    best = np.flatnonzero(scores >= scores.max() - 1e-12)
    return int(rng.choice(best))


class Policy:
    name = "policy"

    def select(self, X: np.ndarray) -> int:
        raise NotImplementedError

    def update(self, x: np.ndarray, r: float) -> None:
        raise NotImplementedError


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, d: int, rng: np.random.Generator):
        self.rng = rng

    def select(self, X: np.ndarray) -> int:
        return int(self.rng.integers(X.shape[0]))

    def update(self, x: np.ndarray, r: float) -> None:
        pass  # learns nothing


class RidgeModel:
    """Keeps A and b and gives theta_hat and uncertainties.

    We refactor A with a Cholesky decomposition (A = L L^T) after each update instead of
    keeping A^{-1} with rank-one Sherman-Morrison updates. With d = 35 this is cheap, and
    it avoids round-off building up over thousands of updates.
    """

    def __init__(self, d: int, lam: float = 1.0):
        self.A = lam * np.eye(d)
        self.b = np.zeros(d)
        self._refresh()

    def _refresh(self) -> None:
        self.L = np.linalg.cholesky(self.A)  # lower-triangular, A = L L^T
        # theta_hat = A^{-1} b, computed as two triangular solves.
        self.theta_hat = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.b))

    def update(self, x: np.ndarray, r: float) -> None:
        self.A += np.outer(x, x)
        self.b += r * x
        self._refresh()

    def widths(self, X: np.ndarray) -> np.ndarray:
        """sqrt(x^T A^{-1} x) for each row x of X.

        Since A^{-1} = L^{-T} L^{-1}, x^T A^{-1} x = ||L^{-1} x||^2.
        """
        Z = np.linalg.solve(self.L, X.T)  # (d, K)
        return np.sqrt((Z**2).sum(axis=0))

    def sample_theta(self, rng: np.random.Generator, scale: float) -> np.ndarray:
        """Draw theta ~ Normal(theta_hat, scale^2 * A^{-1}).

        If z ~ N(0, I), then L^{-T} z has covariance L^{-T} L^{-1} = A^{-1}.
        """
        z = rng.standard_normal(self.theta_hat.shape[0])
        return self.theta_hat + scale * np.linalg.solve(self.L.T, z)


class GreedyPolicy(Policy):
    name = "greedy"

    def __init__(self, d: int, rng: np.random.Generator, lam: float = 1.0):
        self.model = RidgeModel(d, lam)
        self.rng = rng

    def select(self, X: np.ndarray) -> int:
        return argmax_random_tiebreak(X @ self.model.theta_hat, self.rng)

    def update(self, x: np.ndarray, r: float) -> None:
        self.model.update(x, r)


class LinUCBPolicy(Policy):
    name = "linucb"

    def __init__(self, d: int, rng: np.random.Generator, alpha: float = 1.0, lam: float = 1.0):
        self.model = RidgeModel(d, lam)
        self.alpha = alpha
        self.rng = rng

    def select(self, X: np.ndarray) -> int:
        # Upper confidence bound: estimated reward + alpha * (sd of that estimate, up to scale).
        ucb = X @ self.model.theta_hat + self.alpha * self.model.widths(X)
        return argmax_random_tiebreak(ucb, self.rng)

    def update(self, x: np.ndarray, r: float) -> None:
        self.model.update(x, r)


class LinTSPolicy(Policy):
    name = "lin_ts"

    def __init__(self, d: int, rng: np.random.Generator, v: float = 1.0, lam: float = 1.0):
        self.model = RidgeModel(d, lam)
        self.v = v
        self.rng = rng

    def select(self, X: np.ndarray) -> int:
        theta_tilde = self.model.sample_theta(self.rng, self.v)
        return argmax_random_tiebreak(X @ theta_tilde, self.rng)

    def update(self, x: np.ndarray, r: float) -> None:
        self.model.update(x, r)


POLICIES = {"random": RandomPolicy, "greedy": GreedyPolicy, "linucb": LinUCBPolicy, "lin_ts": LinTSPolicy}


def make_policy(spec: dict, d: int, rng: np.random.Generator) -> Policy:
    """Build a policy from a config entry like {"type": "linucb", "alpha": 0.5}."""
    spec = dict(spec)
    kind = spec.pop("type")
    spec.pop("label", None)
    return POLICIES[kind](d, rng, **spec)
