"""How the language model sees a WebShop page, and how its reply becomes an action.

The model gets a chat: one fixed system message (rules + a short worked example) and one user
message describing the current step: the instruction, the page, its own previous actions, the
valid actions and how many steps are left. It must reply with one action, e.g. `click[large]`.

We are strict on purpose: a reply is valid only if it names an action the page really offers
(exact text, case-insensitive). Anything else is an invalid action, which wastes a step. Counting
those is one of our Phase 2 metrics.
"""

from __future__ import annotations

import re

SYSTEM = """You are a shopping agent in a simple text-only online store. Your job: buy the product that best matches the instruction, with the requested options, under the price limit.

Each turn you see the current page and the valid actions. Reply with exactly ONE action and nothing else:
- search[keywords]  : only on the search page. Use the key product words from the instruction.
- click[thing]      : thing must be one of the listed clickable items, written exactly as listed.

How to shop well, in at most 6 actions:
1. search for the product type and its key features,
2. click the product id of the result that best matches,
3. on the product page, click each option value the instruction asks for (for example its color and size),
4. then click[buy now]. On the product page the product id is no longer clickable: do not click it again.

Example
Instruction: Find me machine wash men's shirts with color: navy, and size: large, and price lower than 30.00 dollars
Turn 1 page: the search page.  Reply: search[men's machine wash shirt navy]
Turn 2 page: results listing b07abc1234 "Men's Classic Fit Shirt ... $19.99".  Reply: click[b07abc1234]
Turn 3 page: product page with options color (black, navy) and size (medium, large).  Reply: click[navy]
Turn 4 Reply: click[large]
Turn 5 Reply: click[buy now]"""

ACTION_RE = re.compile(r"(search|click)\[([^\]\n]*)\]", re.IGNORECASE)
MAX_PAGE_CHARS = 2500


def page_text(obs: str) -> str:
    """The page without the instruction header, one item per line, capped in length."""
    parts = obs.split(" [SEP] ")
    if "Instruction:" in parts:  # drop "Instruction:" and the instruction itself
        k = parts.index("Instruction:")
        parts = parts[:k] + parts[k + 2 :]
    text = "\n".join(parts)
    return text if len(text) <= MAX_PAGE_CHARS else text[:MAX_PAGE_CHARS] + "\n...(truncated)"


NAV = {"back to search", "< prev", "next >", "description", "features", "reviews", "buy now"}


def page_kind(available: dict) -> str:
    if available["has_search_bar"]:
        return "the search page"
    c = available["clickables"]
    if "buy now" in c:
        return "a product page"
    if "next >" in c:
        return "the search results page"
    return "a product detail page (press click[< prev] to return to the product)"


def selected_options(available: dict, history: list[str]) -> list[str]:
    """Option values clicked since the agent opened this product (what a shopper sees as ticked)."""
    values = set(available["clickables"]) - NAV
    picked = []
    for h in history:
        if not h.startswith("click["):
            picked = []  # a new search starts over
            continue
        v = h[6:-1].lower()
        if v in values and v not in picked:
            picked.append(v)
        elif v not in NAV and v not in values:
            picked = []  # clicked a product id: a new product page
    return picked


def user_message(instruction: str, obs: str, available: dict, history: list[str], steps_left: int) -> str:
    if available["has_search_bar"]:
        valid = "search[<keywords>]"
    else:
        valid = "\n".join(f"click[{c}]" for c in available["clickables"])
    past = ", ".join(history) if history else "none"
    kind = page_kind(available)
    chosen = ""
    if kind == "a product page":
        sel = selected_options(available, history)
        chosen = (f"Options already selected on this product: {', '.join(sel) if sel else 'none'}\n"
                  "Each option needs only one click. Once the options the instruction asks for are selected, "
                  "reply click[buy now].\n")
    if steps_left == 1 and "buy now" in available["clickables"]:
        chosen += "This is your LAST step: only click[buy now] can earn any reward.\n"
    return (
        f"Instruction: {instruction}\n\n"
        f"You are on {kind}.\n"
        f"Current page:\n{page_text(obs)}\n\n"
        f"{chosen}"
        f"Your previous actions: {past}\n"
        f"Steps left: {steps_left}\n\n"
        f"Valid actions:\n{valid}\n\n"
        f"Reply with one action."
    )


def messages(instruction: str, obs: str, available: dict, history: list[str], steps_left: int) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_message(instruction, obs, available, history, steps_left)},
    ]


def parse_reply(reply: str) -> str:
    """First `search[...]` or `click[...]` in the reply, normalised; otherwise the raw reply."""
    m = ACTION_RE.search(reply)
    if m is None:
        return reply.strip()[:200]
    return f"{m.group(1).lower()}[{m.group(2).strip()}]"
