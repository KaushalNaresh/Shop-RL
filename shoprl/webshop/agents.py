"""Non-learning agents: the floor (random) and a scripted sanity check.

An agent sees only what a human shopper would: the instruction, the current page text and the
list of clickable things. It never sees the goal's hidden fields (target product, attributes,
price limit as a number), mirroring the Phase 1 rule.

    act(obs, available, history) -> action string, e.g. "search[navy shirt]" or "click[buy now]"
"""

from __future__ import annotations

import random
import re


def instruction_of(obs: str) -> str:
    """The instruction text, which every page shows after 'Instruction: [SEP]'."""
    m = re.search(r"Instruction: \[SEP\] (.*?) \[SEP\]", obs)
    return m.group(1) if m else ""


class RandomAgent:
    """Searches with the instruction text, then clicks uniformly at random.

    A random agent has to type *something* into the search box; using the instruction itself is
    the most generous choice, so this is a slightly optimistic floor.
    """

    name = "random"

    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def act(self, obs: str, available: dict, history: list[str]) -> str:
        if available["has_search_bar"]:
            return f"search[{instruction_of(obs)}]"
        return f"click[{self.rng.choice(available['clickables'])}]"


class ScriptedAgent:
    """A hand-written rule-follower, used to check the environment end to end.

    search[instruction] -> click the first result -> click every option value that appears in
    the instruction -> buy. It only reads the instruction text, never the hidden goal.
    """

    name = "scripted"

    def act(self, obs: str, available: dict, history: list[str]) -> str:
        if available["has_search_bar"]:
            return f"search[{instruction_of(obs)}]"
        clickables = available["clickables"]
        if "buy now" not in clickables:  # results page: open the top product
            fixed = {"back to search", "< prev", "next >"}
            products = [c for c in clickables if c not in fixed]
            return f"click[{products[0]}]" if products else "click[back to search]"
        instr = instruction_of(obs).lower()
        clicked = {h[len("click["):-1] for h in history if h.startswith("click[")}
        fixed = {"back to search", "< prev", "description", "features", "reviews", "buy now"}
        for value in sorted((c for c in clickables if c not in fixed), key=len, reverse=True):
            if value not in clicked and f": {value}" in instr:  # instructions say "size: large"
                return f"click[{value}]"
        return "click[buy now]"
