"""Tests for the Phase 2 WebShop port: data, reward fidelity, search, environment rules, agents."""

import inspect
import random

import pytest

from shoprl.webshop import data as D
from shoprl.webshop.agents import RandomAgent, ScriptedAgent
from shoprl.webshop.env import WebShopTextEnv, parse_action
from shoprl.webshop.evaluate import run_episode
from shoprl.webshop.normalize import normalize_color
from shoprl.webshop.reward import get_option_reward, get_reward
from shoprl.webshop.search import BM25Search, analyze

pytestmark = pytest.mark.skipif(not (D.DEFAULT_DATA_DIR / "items_shuffle_1000.json").exists(),
                                reason="WebShop data not downloaded (scripts/get_webshop_data.sh)")


@pytest.fixture(scope="module")
def data():
    return D.load()


@pytest.fixture(scope="module")
def env(data):
    return WebShopTextEnv(data)


def goal_with_options(data, n_opts):
    """First goal with n_opts options that a perfect purchase can fully satisfy (see quirk test)."""
    for i, g in enumerate(data.goals):
        if len(g["goal_options"]) == n_opts:
            p = data.by_asin[g["asin"]]
            if get_reward(p, g, price=data.prices[g["asin"]], options=dict(g["goal_options"])) == 1.0:
                return i


# ---------- data ----------


def test_counts_and_determinism(data):
    assert len(data.products) == 1000 and len(data.goals) == 6910
    again = D.load()
    assert [g["instruction_text"] for g in again.goals] == [g["instruction_text"] for g in data.goals]
    assert again.split_of_asin == data.split_of_asin


def test_split_is_by_product(data):
    asins = {s: {g["asin"] for g in data.goals_for(s)} for s in ["train", "val", "test"]}
    assert len(asins["test"]) == 100 and len(asins["val"]) == 50
    assert not (asins["train"] & asins["test"]) and not (asins["train"] & asins["val"])
    assert not (asins["val"] & asins["test"])


def test_task_list_caps_per_product(data):
    tasks = D.task_list(data, "test", per_product=3, seed=0)
    per = {}
    for i in tasks:
        per[data.goals[i]["asin"]] = per.get(data.goals[i]["asin"], 0) + 1
    assert max(per.values()) <= 3 and len(per) == 100
    assert tasks == D.task_list(data, "test", per_product=3, seed=0)


def test_instruction_mentions_options_and_price(data):
    g = data.goals[goal_with_options(data, 2)]
    for name, value in g["goal_options"].items():
        assert f"{name}: {value}" in g["instruction_text"]
    if g["price_upper"] < 1000000:
        assert f"price lower than {g['price_upper']:.2f} dollars" in g["instruction_text"]


# ---------- reward (copied from WebShop) ----------


def test_option_matching_with_tuple_goals_behaves_like_joined_text():
    # WebShop passes goal options as (name, value) pairs; fuzzy matching then treats them like
    # the text "name value". Lock that behaviour in, since our results depend on it.
    assert get_option_reward(["navy"], [("color", "navy")])[0] == 1.0
    assert get_option_reward(["red"], [("color", "navy")])[0] == 0.0
    assert normalize_color(("color", "navy")) == "navy"


def test_perfect_purchase_scores_one_and_wrong_product_scores_less(data):
    i = goal_with_options(data, 1)
    g = data.goals[i]
    target = data.by_asin[g["asin"]]
    r = get_reward(target, g, price=data.prices[g["asin"]], options=dict(g["goal_options"]))
    assert r == pytest.approx(1.0)
    no_opts = get_reward(target, g, price=data.prices[g["asin"]], options={})
    assert no_opts < 1.0  # missing the requested option costs reward
    other = next(p for p in data.products if p["category"] != g["category"])
    assert get_reward(other, g, price=data.prices[other["asin"]], options={}) < 0.5


def test_known_quirk_some_perfect_purchases_score_below_one(data):
    # WebShop's colour normaliser maps the purchased "antique graywash" to "ash" (first substring
    # hit in its colour list) but leaves the goal's ("color", "antique graywash") pair alone, so
    # they no longer match. About 2.3% of tasks are affected; the success ceiling is ~98%.
    assert normalize_color("antique graywash") == "ash"
    assert get_option_reward(["antique graywash"], [("color", "antique graywash")])[0] == 0.0


# ---------- search ----------


def test_bm25_ranks_exact_title_first(data):
    s = BM25Search(data.products)
    p = data.products[7]
    assert s.search(p["Title"], k=5)[0] == p["asin"]
    assert s.search("zzzz qqqq") == []


def test_analyzer_stems_and_drops_stopwords():
    assert analyze("The Running shoes of a runner") == ["run", "shoe", "runner"]


# ---------- environment rules ----------


def test_parse_action():
    assert parse_action("click[Buy Now]") == ("click", "buy now")
    assert parse_action(" search[ navy shirt ] ") == ("search", "navy shirt")
    assert parse_action("buy it") == ("buy it", None)


def test_full_episode_by_hand(env, data):
    i = goal_with_options(data, 1)
    g = data.goals[i]
    obs = env.reset(i)
    assert obs.startswith("WebShop [SEP] Instruction:") and env.available_actions()["has_search_bar"]
    obs, r, done, info = env.step(f"search[{data.by_asin[g['asin']]['Title']}]")
    assert info["valid"] and not done and g["asin"].lower() in env.clickables()
    env.step(f"click[{g['asin'].lower()}]")
    (value,) = g["goal_options"].values()
    env.step(f"click[{value}]")
    obs, r, done, info = env.step("click[buy now]")
    assert done and r == pytest.approx(1.0) and info["options"] == g["goal_options"]


def test_invalid_actions_change_nothing_but_use_steps(env, data):
    env.reset(0)
    for a in ["click[buy now]", "nonsense", "click[back to search]"]:
        obs, r, done, info = env.step(a)
        assert not info["valid"] and env.state.page == "search"
    env.step("search[shirt]")
    obs, r, done, info = env.step("search[pants]")  # no search bar on the results page
    assert not info["valid"] and env.state.keywords == "shirt"


def test_step_limit_ends_episode_with_zero_reward(env):
    env.reset(0)
    for k in range(6):
        obs, r, done, info = env.step("nonsense")
    assert done and r == 0.0 and info.get("truncated")
    with pytest.raises(AssertionError):
        env.step("nonsense")


def test_navigation_prev_next_back(data):
    env = WebShopTextEnv(data, max_steps=20)
    env.reset(0)
    env.step("search[women dress]")
    env.step("click[next >]")
    assert env.state.page_no == 2 and "< prev" in env.clickables()
    env.step("click[< prev]")
    assert env.state.page_no == 1
    first = env.clickables()[2]  # after 'back to search', 'next >'
    env.step(f"click[{first}]")
    assert env.state.page == "item"
    env.step("click[description]")
    assert env.state.page == "sub"
    env.step("click[< prev]")
    assert env.state.page == "item"
    obs, r, done, info = env.step("click[< prev]")
    assert env.state.page == "results"


def test_observation_never_contains_hidden_goal_fields(env, data):
    """The page shows the instruction, but never the target asin as a label or the attributes list."""
    i = goal_with_options(data, 0)
    obs = env.reset(i)
    assert data.goals[i]["asin"] not in obs
    assert "attributes" not in obs.lower()


# ---------- agents ----------


def test_agents_only_get_page_information():
    for cls in [RandomAgent, ScriptedAgent]:
        assert list(inspect.signature(cls.act).parameters) == ["self", "obs", "available", "history"]


def test_random_agent_is_reproducible(env, data):
    tasks = D.task_list(data, "test", 1, 0)[:20]
    a = [run_episode(env, RandomAgent(3), i)["reward"] for i in tasks]
    b = [run_episode(env, RandomAgent(3), i)["reward"] for i in tasks]
    assert a == b


def test_scripted_agent_beats_random(env, data):
    tasks = D.task_list(data, "val", 1, 0)[:30]
    scripted = sum(run_episode(env, ScriptedAgent(), i)["reward"] for i in tasks)
    rnd = sum(run_episode(env, RandomAgent(0), i)["reward"] for i in tasks)
    assert scripted > 5 * max(rnd, 0.01)
