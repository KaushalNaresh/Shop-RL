"""Simulated shoppers with hidden true preferences.

A shopper's taste is a hidden vector theta_star (length d). For a product with
features x, the shopper's utility is

    mu(x) = theta_star . x

Two shopper types turn utility into feedback:

  (a) "linear":   reward = mu(x) + noise,  noise ~ Normal(0, noise_sd^2)
                  expected reward = mu(x)
  (b) "logistic": like ~ Bernoulli(sigmoid(mu(x))),  reward = 1 if liked else 0
                  expected reward = P(like) = sigmoid(mu(x))

Only the environment holds a Shopper. Policies never receive one: they only get
candidate feature vectors and the reward they observed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalog import Catalog


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class TasteConfig:
    """How strongly a random shopper cares about each attribute (sd of the per-level weights)."""

    category_sd: float = 1.0
    color_sd: float = 0.7
    style_sd: float = 1.0
    fit_sd: float = 0.4
    brand_sd: float = 0.5
    price_mean: float = -0.5  # most shoppers prefer cheaper items...
    price_sd: float = 0.3  # ...but by different amounts
    offset: float = 0.0  # shifts every utility; sets the base like rate for logistic shoppers


def sample_taste(catalog: Catalog, rng: np.random.Generator, cfg: TasteConfig) -> np.ndarray:
    """Draw a hidden taste vector theta_star for one shopper."""
    s = catalog.group_slices
    theta = np.zeros(catalog.d)
    for group in ["category", "color", "style", "fit", "brand"]:
        sd = getattr(cfg, f"{group}_sd")
        theta[s[group]] = rng.normal(0.0, sd, size=s[group].stop - s[group].start)
    theta[s["price"]] = rng.normal(cfg.price_mean, cfg.price_sd)
    # Every product has exactly one category, so adding `offset` to every category
    # weight adds `offset` to every product's utility. No separate bias feature needed.
    theta[s["category"]] += cfg.offset
    return theta


def drifted_taste(
    theta_old: np.ndarray, catalog: Catalog, rng: np.random.Generator, cfg: TasteConfig, rho: float
) -> np.ndarray:
    """A new taste that keeps correlation `rho` with the old one.

    We mix the *deviations* from the population mean, so the new taste has the same
    distribution as a freshly drawn one:
        new = mean + rho * (old - mean) + sqrt(1 - rho^2) * (fresh - mean)
    rho = 0 means a completely new taste; rho = 1 means no change.
    """
    mean = np.zeros(catalog.d)
    mean[catalog.group_slices["price"]] = cfg.price_mean
    mean[catalog.group_slices["category"]] = cfg.offset
    fresh = sample_taste(catalog, rng, cfg)
    return mean + rho * (theta_old - mean) + np.sqrt(1.0 - rho**2) * (fresh - mean)


@dataclass
class Shopper:
    kind: str  # "linear" or "logistic"
    theta: np.ndarray  # hidden true taste: never given to a policy
    noise_sd: float = 1.0  # only used by the linear shopper

    def expected_reward(self, X: np.ndarray) -> np.ndarray:
        """True mean reward for each row of X. Used only to measure regret."""
        mu = X @ self.theta
        if self.kind == "linear":
            return mu
        if self.kind == "logistic":
            return sigmoid(mu)
        raise ValueError(f"unknown shopper kind {self.kind!r}")

    def feedback(self, x: np.ndarray, gaussian: float, uniform: float) -> tuple[float, bool]:
        """Observed (reward, liked) for one product.

        The randomness is passed in (one standard-normal draw and one uniform draw per
        round) so that every policy sees the *same* noise in the same round. This is
        "common random numbers": it makes policy comparisons paired and less noisy.
        """
        mu = float(x @ self.theta)
        if self.kind == "linear":
            r = mu + self.noise_sd * gaussian
            return r, r > 0.0
        p = float(sigmoid(mu))
        liked = uniform < p
        return float(liked), liked
