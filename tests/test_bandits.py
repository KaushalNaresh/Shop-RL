"""Tests for Phase 1: the math, the information boundary, and reproducibility."""

import inspect

import numpy as np
import pytest

from shoprl.bandits import policies as P
from shoprl.bandits.catalog import make_catalog
from shoprl.bandits.policies import GreedyPolicy, LinTSPolicy, LinUCBPolicy, RandomPolicy, RidgeModel
from shoprl.bandits.shoppers import Shopper, TasteConfig, drifted_taste, sample_taste, sigmoid
from shoprl.bandits.simulate import make_environment, run
from shoprl.bandits.stats import mean_ci


@pytest.fixture(scope="module")
def catalog():
    return make_catalog(2000, seed=0)


def env_for(catalog, seed, kind="linear", T=300, **kw):
    offset = -1.5 if kind == "logistic" else 0.0
    return make_environment(
        catalog, np.random.default_rng(seed), kind=kind, T=T, K=20, taste=TasteConfig(offset=offset), **kw
    )


# ---------- catalog ----------


def test_catalog_shape_and_one_hots(catalog):
    assert catalog.X.shape == (2000, 35)
    for group in ["category", "color", "style", "fit", "brand"]:
        block = catalog.X[:, catalog.group_slices[group]]
        assert np.all(block.sum(axis=1) == 1)  # exactly one level per attribute
    price = catalog.X[:, catalog.group_slices["price"]].ravel()
    assert abs(price.mean()) < 1e-9 and abs(price.std() - 1) < 1e-9


def test_catalog_deterministic():
    a, b = make_catalog(200, seed=3), make_catalog(200, seed=3)
    assert np.array_equal(a.X, b.X) and a.products == b.products


# ---------- ridge model math ----------


def test_ridge_matches_closed_form():
    rng = np.random.default_rng(0)
    d, lam = 6, 0.7
    X = rng.normal(size=(50, d))
    y = rng.normal(size=50)
    m = RidgeModel(d, lam)
    for x, r in zip(X, y):
        m.update(x, r)
    A = lam * np.eye(d) + X.T @ X
    assert np.allclose(m.theta_hat, np.linalg.solve(A, X.T @ y))
    # widths = sqrt(x^T A^{-1} x)
    Q = rng.normal(size=(4, d))
    expected = np.sqrt(np.einsum("ij,jk,ik->i", Q, np.linalg.inv(A), Q))
    assert np.allclose(m.widths(Q), expected)


def test_thompson_samples_have_posterior_covariance():
    rng = np.random.default_rng(1)
    d = 3
    m = RidgeModel(d, 1.0)
    for _ in range(20):
        m.update(rng.normal(size=d), rng.normal())
    draws = np.stack([m.sample_theta(rng, scale=0.5) for _ in range(40000)])
    assert np.allclose(draws.mean(axis=0), m.theta_hat, atol=0.02)
    assert np.allclose(np.cov(draws.T), 0.25 * np.linalg.inv(m.A), atol=0.01)


def test_ridge_recovers_true_taste_from_random_play(catalog):
    """With a linear shopper and random choices, theta_hat should approach theta_star."""
    env = env_for(catalog, 5, T=3000)
    m = RidgeModel(catalog.d, 1.0)
    rng = np.random.default_rng(0)
    for t in range(env.T):
        x = catalog.X[env.candidates[t, rng.integers(20)]]
        r, _ = env.shoppers[0].feedback(x, env.gaussian[t], env.uniform[t])
        m.update(x, r)
    # One-hot groups are only identified up to a shared constant per group (each item has
    # exactly one level), so compare *utilities* of products, which is what matters.
    true_mu, est_mu = catalog.X @ env.shoppers[0].theta, catalog.X @ m.theta_hat
    assert np.corrcoef(true_mu, est_mu)[0, 1] > 0.98


def test_linucb_alpha_zero_equals_greedy(catalog):
    env = env_for(catalog, 7, T=200)
    g = run(GreedyPolicy(catalog.d, np.random.default_rng(0)), env)
    u = run(LinUCBPolicy(catalog.d, np.random.default_rng(0), alpha=0.0), env)
    assert np.array_equal(g["regret"], u["regret"])


def test_fixed_candidates_repeat_every_round(catalog):
    env = env_for(catalog, 2, T=50, fixed_candidates=True)
    assert (env.candidates == env.candidates[0]).all()


# ---------- shoppers ----------


def test_logistic_feedback_matches_probability(catalog):
    theta = sample_taste(catalog, np.random.default_rng(0), TasteConfig(offset=-1.5))
    s = Shopper("logistic", theta)
    x = catalog.X[0]
    p = sigmoid(x @ theta)
    us = np.random.default_rng(1).uniform(size=20000)
    likes = np.mean([s.feedback(x, 0.0, u)[1] for u in us])
    assert abs(likes - p) < 0.015


def test_drift_rho_extremes(catalog):
    cfg = TasteConfig(offset=-1.5)
    theta = sample_taste(catalog, np.random.default_rng(0), cfg)
    same = drifted_taste(theta, catalog, np.random.default_rng(1), cfg, rho=1.0)
    assert np.allclose(same, theta)
    new = drifted_taste(theta, catalog, np.random.default_rng(1), cfg, rho=0.0)
    fresh = sample_taste(catalog, np.random.default_rng(1), cfg)
    assert np.allclose(new, fresh)


# ---------- regret bookkeeping ----------


class OraclePolicy(P.Policy):
    """Test-only cheat that knows the true taste. Its regret must be exactly 0."""

    def __init__(self, theta):
        self.theta = theta

    def select(self, X):
        return int(np.argmax(X @ self.theta))

    def update(self, x, r):
        pass


@pytest.mark.parametrize("kind", ["linear", "logistic"])
def test_oracle_has_zero_regret_and_random_positive(catalog, kind):
    env = env_for(catalog, 3, kind=kind)
    oracle = run(OraclePolicy(env.shoppers[0].theta), env)
    assert np.allclose(oracle["regret"], 0) and oracle["best_pick"].all()
    rnd = run(RandomPolicy(catalog.d, np.random.default_rng(0)), env)
    assert (rnd["regret"] >= 0).all() and rnd["regret"].sum() > 0


# ---------- information boundary: policies never see the shopper ----------


def test_policies_only_receive_features_and_rewards():
    for cls in [RandomPolicy, GreedyPolicy, LinUCBPolicy, LinTSPolicy]:
        assert list(inspect.signature(cls.select).parameters) == ["self", "X"]
        assert list(inspect.signature(cls.update).parameters) == ["self", "x", "r"]
        init_params = set(inspect.signature(cls.__init__).parameters)
        assert init_params <= {"self", "d", "rng", "lam", "alpha", "v"}


def test_policy_choices_do_not_depend_on_hidden_taste(catalog):
    """Same candidates and same observed rewards, but different hidden tastes: same choices."""

    class Spy(P.Policy):
        def __init__(self):
            self.inner = LinTSPolicy(catalog.d, np.random.default_rng(0), v=1.0)
            self.choices = []

        def select(self, X):
            i = self.inner.select(X)
            self.choices.append(i)
            return i

        def update(self, x, r):
            self.inner.update(x, 0.0)  # feed a constant reward so only the inputs could differ

    e1 = env_for(catalog, 11, T=100)
    e2 = env_for(catalog, 11, T=100)
    e2.shoppers[0] = Shopper("linear", -e1.shoppers[0].theta)  # a completely different taste
    s1, s2 = Spy(), Spy()
    run(s1, e1)
    run(s2, e2)
    assert s1.choices == s2.choices


# ---------- stats & reproducibility ----------


def test_mean_ci_known_values():
    m, h = mean_ci(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    # sd = 1.5811, sem = 0.7071, t_{0.975,4} = 2.7764
    assert m == pytest.approx(3.0) and h == pytest.approx(2.7764 * 0.70711, rel=1e-4)


def test_ci_coverage_is_about_95_percent():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(2000):
        m, h = mean_ci(rng.normal(10.0, 3.0, size=20))
        hits += abs(m - 10.0) <= h
    assert 0.935 < hits / 2000 < 0.965


def test_runs_are_reproducible(catalog):
    a = run(LinTSPolicy(catalog.d, np.random.default_rng(4)), env_for(catalog, 9, T=150))
    b = run(LinTSPolicy(catalog.d, np.random.default_rng(4)), env_for(catalog, 9, T=150))
    assert np.array_equal(a["regret"], b["regret"])


# ---------- Phase 1 "done" criterion, at small scale ----------


def test_ts_and_linucb_beat_random_on_linear_shopper(catalog):
    totals = {"random": [], "linucb": [], "lin_ts": []}
    for seed in range(5):
        env = env_for(catalog, 100 + seed, T=400)
        totals["random"].append(run(RandomPolicy(catalog.d, np.random.default_rng(seed)), env)["regret"].sum())
        totals["linucb"].append(run(LinUCBPolicy(catalog.d, np.random.default_rng(seed)), env)["regret"].sum())
        totals["lin_ts"].append(run(LinTSPolicy(catalog.d, np.random.default_rng(seed)), env)["regret"].sum())
    assert max(totals["linucb"]) < min(totals["random"]) / 2
    assert max(totals["lin_ts"]) < min(totals["random"]) / 2
