"""Load WebShop's small catalog and build its shopping tasks ("goals").

Ported from princeton-nlp/WebShop @ 64fa2a5 (web_agent_site/engine/engine.py:load_products and
engine/goal.py:get_synthetic_goals, MIT licence, see LICENSE_WEBSHOP.md). The product parsing and
goal construction follow the original line by line. What we changed, and why:

1. Seeded randomness. The original draws each product's price and each goal's price limit from
   Python's global, unseeded `random`, so tasks differed between runs. We use random.Random(seed).
2. Synthetic (template) goals only. WebShop's human-written instructions mostly describe products
   outside the 1,000-product catalog: only 13 of them match it. The small catalog's intended goals
   are the template ones: 6,910 goals over 415 products.
3. Train / val / test split BY PRODUCT (seeded), so test products are never seen in training. The
   original split by goal index, which puts different options of the same product in train and test.
4. Dropped unused fields (reviews, images), which the text environment does not show.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = Path(os.environ.get("SHOPRL_WEBSHOP_DATA", ROOT / "third_party" / "webshop_data"))

# SHA-256 of the files we use (identical on three independent Hugging Face mirrors; the original
# Google Drive links are dead). scripts/get_webshop_data.sh checks these after downloading.
SHA256 = {
    "items_shuffle_1000.json": "30a4765c3a327af72d9a9a95a6b2486d516f0fa1d3ecd83681901ce82a21b269",
    "items_ins_v2_1000.json": "f88a36314a397b53b3d9c3fa5878e5f7b26d35019a51ec83fbedeca61a948f6f",
}

PRICE_RANGE = [10.0 * i for i in range(1, 100)]  # same as WebShop


def check_files(data_dir: Path = DEFAULT_DATA_DIR) -> None:
    for name, digest in SHA256.items():
        path = Path(data_dir) / name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run scripts/get_webshop_data.sh")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} does not match the expected checksum")


def load_products(data_dir: Path = DEFAULT_DATA_DIR) -> list[dict]:
    """Parse products the way WebShop's load_products does (title, price, options, attributes)."""
    data_dir = Path(data_dir)
    products = json.loads((data_dir / "items_shuffle_1000.json").read_text())
    attributes = json.loads((data_dir / "items_ins_v2_1000.json").read_text())

    seen, out = set(), []
    for p in products:
        asin = p["asin"]
        if asin == "nan" or len(asin) > 10 or asin in seen:
            continue
        seen.add(asin)
        q = {
            "asin": asin,
            "name": p["name"],
            "Title": p["name"],
            "Description": p["full_description"],
            "BulletPoints": p["small_description"] if isinstance(p["small_description"], list) else [p["small_description"]],
            "category": p["category"],
            "product_category": p["product_category"],
            "query": p["query"].lower().strip(),
            "Rating": "N.A.",
        }
        pricing = p.get("pricing")
        if pricing is None or not pricing:
            pricing, price_tag = [100.0], "$100.0"
        else:
            pricing = [float(Decimal(re.sub(r"[^\d.]", "", price))) for price in pricing.split("$")[1:]]
            if len(pricing) == 1:
                price_tag = f"${pricing[0]}"
            else:
                price_tag = f"${pricing[0]} to ${pricing[1]}"
                pricing = pricing[:2]
        q["pricing"], q["Price"] = pricing, price_tag

        options = {}
        for option_name, option_contents in (p["customization_options"] or {}).items():
            if option_contents is None:
                continue
            options[option_name.lower()] = [
                c["value"].strip().replace("/", " | ").lower() for c in option_contents
            ]
        q["options"] = options

        a = attributes.get(asin, {})
        q["Attributes"] = a["attributes"] if "attributes" in a else ["DUMMY_ATTR"]
        q["instruction_text"] = a.get("instruction")
        q["instruction_attributes"] = a.get("instruction_attributes")
        out.append(q)
    return out


def product_prices(products: list[dict], rng: random.Random) -> dict[str, float]:
    """Each product's actual price; for a price range, a uniform draw inside it (as in WebShop)."""
    prices = {}
    for p in products:
        pricing = p["pricing"]
        if not pricing:
            prices[p["asin"]] = 100.0
        elif len(pricing) == 1:
            prices[p["asin"]] = pricing[0]
        else:
            prices[p["asin"]] = rng.uniform(*pricing[:2])
    return prices


def synthetic_goals(products: list[dict], prices: dict[str, float], rng: random.Random) -> list[dict]:
    """One goal per (product, combination of its options), as in WebShop's get_synthetic_goals."""
    goals = []
    for product in products:
        if not product.get("instruction_text"):
            continue
        asin = product["asin"]
        attributes = product["instruction_attributes"]
        assert len(attributes) > 0

        price = prices[asin]
        price_range = [p for p in PRICE_RANGE if p > price][:4]
        if len(price_range) >= 2:
            _, price_upper = sorted(rng.sample(price_range, 2))
            price_text = f", and price lower than {price_upper:.2f} dollars"
        else:
            price_upper, price_text = 1000000, ""

        options = product["options"]
        option_names = sorted(options)
        for combination in itertools.product(*(options[n] for n in option_names)):
            goal_options = {option_names[i]: o for i, o in enumerate(combination)}
            option_text = ", and ".join(f"{k}: {v}" for k, v in goal_options.items())
            option_text = " with " + option_text if option_text else ""
            goals.append(
                {
                    "asin": asin,
                    "category": product["category"],
                    "query": product["query"],
                    "name": product["Title"],
                    "product_category": product["product_category"],
                    "instruction_text": f"{product['instruction_text']}{option_text}{price_text}",
                    "attributes": attributes,
                    "price_upper": price_upper,
                    "goal_options": goal_options,
                }
            )
    return goals


@dataclass
class WebShopData:
    products: list[dict]
    by_asin: dict[str, dict]
    prices: dict[str, float]
    goals: list[dict]
    split_of_asin: dict[str, str]  # "train" | "val" | "test" for every product that has goals

    def goals_for(self, split: str) -> list[dict]:
        return [g for g in self.goals if self.split_of_asin[g["asin"]] == split]


def load(data_dir: Path = DEFAULT_DATA_DIR, seed: int = 0, n_test: int = 100, n_val: int = 50) -> WebShopData:
    """Products, prices, goals and the by-product split, all determined by `seed`."""
    check_files(data_dir)
    rng = random.Random(seed)
    products = load_products(data_dir)
    prices = product_prices(products, rng)
    goals = synthetic_goals(products, prices, rng)

    goal_asins = sorted({g["asin"] for g in goals})
    random.Random(seed + 1).shuffle(goal_asins)
    split = {a: "test" for a in goal_asins[:n_test]}
    split.update({a: "val" for a in goal_asins[n_test : n_test + n_val]})
    split.update({a: "train" for a in goal_asins[n_test + n_val :]})
    return WebShopData(products, {p["asin"]: p for p in products}, prices, goals, split)


def task_list(data: WebShopData, split: str, per_product: int, seed: int) -> list[int]:
    """A fixed list of goal indices: up to `per_product` goals for each product in the split.

    Capping per product stops one product with hundreds of option combinations (the largest has
    558) from dominating the evaluation.
    """
    rng = random.Random(seed)
    by_asin: dict[str, list[int]] = {}
    for i, g in enumerate(data.goals):
        if data.split_of_asin[g["asin"]] == split:
            by_asin.setdefault(g["asin"], []).append(i)
    out = []
    for asin in sorted(by_asin):
        idx = by_asin[asin]
        out += sorted(rng.sample(idx, min(per_product, len(idx))))
    return out
