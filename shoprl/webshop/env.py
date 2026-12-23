"""A text-only WebShop environment with no web server, browser or Java.

It reproduces the page logic of WebShop's text environment (web_agent_site/envs/web_agent_text_env.py,
SimServer.receive) and its "simple" text observations, where visible page text is joined with
" [SEP] ". Pages:

    search  --search[query]-->  results (10 per page)  --click[asin]-->  item
    item: click an option value (e.g. click[navy]) to select it; click[description|features|reviews]
          for a sub-page; click[buy now] ends the episode and scores the purchase;
    any page: click[back to search]; click[< prev] goes back one page; click[next >] pages results.

An episode ends when the agent buys something (reward = WebShop's score in [0, 1]) or after
`max_steps` actions (reward 0). Invalid actions (unparseable, a click on something not on the page,
or a search when there is no search bar) change nothing but still use up a step.

Deviations from the original, all deliberate and documented in NOTES.md:
  - search uses pure-Python BM25 (search.py) instead of Lucene;
  - search[...] is only valid on the search page (the original silently allowed it anywhere,
    though its own `get_available_actions` reports no search bar there);
  - a step limit (6) is enforced by the environment itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .data import WebShopData
from .reward import get_reward
from .search import BM25Search

SEARCH_RETURN_N = 50  # as in WebShop
PRODUCT_WINDOW = 10  # results per page, as in WebShop
SUB_PAGES = ("description", "features", "reviews")
ACTION_RE = re.compile(r"(.+)\[(.+)\]")


def parse_action(action: str) -> tuple[str, str | None]:
    """'click[Buy Now]' -> ('click', 'buy now'). Same regex as WebShop, argument lowercased."""
    m = ACTION_RE.match(action.strip())
    if m is None:
        return action.strip(), None
    return m.group(1).strip().lower(), m.group(2).strip().lower()


@dataclass
class State:
    page: str = "search"  # search | results | item | sub | done
    keywords: str | None = None
    results: list[str] = field(default_factory=list)  # ranked asins of the last search
    page_no: int = 1
    asin: str | None = None
    options: dict[str, str] = field(default_factory=dict)  # option name -> chosen value
    sub_page: str | None = None


class WebShopTextEnv:
    def __init__(self, data: WebShopData, search: BM25Search | None = None, max_steps: int = 6):
        self.data = data
        self.search_engine = search or BM25Search(data.products)
        self.max_steps = max_steps
        self.goal: dict | None = None

    # ----- episode control -----
    def reset(self, goal_idx: int) -> str:
        self.goal = self.data.goals[goal_idx]
        self.goal_idx = goal_idx
        self.state = State()
        self.steps = 0
        self.done = False
        return self.observation()

    def step(self, action: str) -> tuple[str, float, bool, dict]:
        assert not self.done, "episode is over; call reset()"
        self.steps += 1
        name, arg = parse_action(action)
        info = {"valid": True, "action": action}
        reward = 0.0
        s = self.state

        if name == "search" and arg and s.page == "search":
            s.keywords = arg
            s.results = self.search_engine.search(arg, k=SEARCH_RETURN_N)
            s.page_no, s.page, s.asin, s.options = 1, "results", None, {}
        elif name == "click" and arg in self.clickables():
            reward = self._click(arg, info)
        else:
            info["valid"] = False

        if not self.done and self.steps >= self.max_steps:
            self.done, info["truncated"] = True, True
        return self.observation(), reward, self.done, info

    # ----- what the agent can do on the current page -----
    def clickables(self) -> list[str]:
        s = self.state
        if s.page == "results":
            out = ["back to search"] + (["< prev"] if s.page_no > 1 else []) + ["next >"]
            return out + [a.lower() for a in self._page_asins()]
        if s.page == "item":
            p = self.data.by_asin[s.asin]
            values = [v for vals in p["options"].values() for v in vals]
            return ["back to search", "< prev"] + values + list(SUB_PAGES) + ["buy now"]
        if s.page == "sub":
            return ["back to search", "< prev"]
        return []

    def available_actions(self) -> dict:
        return {"has_search_bar": self.state.page == "search", "clickables": self.clickables()}

    # ----- internals -----
    def _page_asins(self) -> list[str]:
        s = self.state
        return s.results[(s.page_no - 1) * PRODUCT_WINDOW : s.page_no * PRODUCT_WINDOW]

    def _click(self, arg: str, info: dict) -> float:
        s = self.state
        if arg == "buy now":
            product = self.data.by_asin[s.asin]
            reward, rinfo = get_reward(
                product, self.goal, price=self.data.prices[s.asin], options=s.options, verbose=True
            )
            info.update(reward_info=rinfo, asin=s.asin, options=dict(s.options))
            s.page, self.done = "done", True
            return float(reward)
        if arg == "back to search":
            self.state = State()
        elif arg == "next >":
            s.page_no += 1
        elif arg == "< prev":
            if s.page == "results":
                s.page_no -= 1
            elif s.page == "sub":
                s.page, s.sub_page = "item", None
            elif s.page == "item":
                s.page, s.asin, s.options = "results", None, {}
        elif s.page == "results":  # a product link
            s.page, s.asin, s.options = "item", arg.upper(), {}
        elif arg in SUB_PAGES:
            s.page, s.sub_page = "sub", arg
        else:  # an option value; if two options share a value, the last one wins (as in WebShop)
            for opt_name, vals in self.data.by_asin[s.asin]["options"].items():
                if arg in vals:
                    chosen = opt_name
            s.options[chosen] = arg
        return 0.0

    def observation(self) -> str:
        """The page as WebShop's 'simple' text mode shows it."""
        s, instr = self.state, self.goal["instruction_text"]
        head = f"Instruction: [SEP] {instr}"
        if s.page == "search":
            return f"WebShop [SEP] {head} [SEP] Search"
        if s.page == "done":
            return "Thank you for shopping with us!"
        parts = [head, "Back to Search"]
        if s.page == "results":
            parts.append(f"Page {s.page_no} (Total results: {len(s.results)})")
            if s.page_no > 1:
                parts.append("< Prev")
            parts.append("Next >")
            for asin in self._page_asins():
                p = self.data.by_asin[asin]
                parts += [asin, p["Title"], p["Price"]]
        elif s.page == "item":
            p = self.data.by_asin[s.asin]
            parts.append("< Prev")
            for opt_name, vals in p["options"].items():
                parts += [opt_name] + vals
            parts += [p["Title"], f"Price: {p['Price']}", f"Rating: {p['Rating']}"]
            parts += ["Description", "Features", "Reviews", "Buy Now"]
        elif s.page == "sub":
            p = self.data.by_asin[s.asin]
            parts.append("< Prev")
            if s.sub_page == "description":
                parts.append(p["Description"])
            elif s.sub_page == "features":
                parts += p["BulletPoints"]
            # reviews: the small catalog ships no review text, as in the original
        return " [SEP] ".join(parts)
