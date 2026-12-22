"""Synthetic product catalog.

Every product has a category, color, style, fit, brand and price. Policies never
see raw attributes directly; they see a feature vector built from them:

    x = [one-hot(category) | one-hot(color) | one-hot(style) | one-hot(fit)
         | one-hot(brand) | standardized log(price)]

so every product is a vector of length d = 6 + 8 + 5 + 3 + 12 + 1 = 35.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CATEGORIES = ["tops", "bottoms", "dresses", "shoes", "outerwear", "accessories"]
COLORS = ["black", "white", "navy", "grey", "red", "green", "beige", "pink"]
STYLES = ["casual", "formal", "sporty", "boho", "minimalist"]
FITS = ["slim", "regular", "loose"]
N_BRANDS = 12
BRANDS = [f"brand_{i:02d}" for i in range(N_BRANDS)]
TIERS = ["budget", "mid", "premium"]

# Typical price (USD) of a mid-tier item in each category.
BASE_PRICE = {"tops": 30, "bottoms": 50, "dresses": 70, "shoes": 80, "outerwear": 120, "accessories": 25}
TIER_PRICE_MULT = {"budget": 0.6, "mid": 1.0, "premium": 2.0}

# Order of the attribute groups inside the feature vector.
GROUPS = [("category", CATEGORIES), ("color", COLORS), ("style", STYLES), ("fit", FITS), ("brand", BRANDS)]


@dataclass
class Catalog:
    products: list[dict]  # raw attributes, for humans and CSV export
    X: np.ndarray  # (n_products, d) feature matrix, what policies see
    feature_names: list[str]
    group_slices: dict[str, slice] = field(default_factory=dict)  # which columns belong to which attribute

    @property
    def d(self) -> int:
        return self.X.shape[1]

    def __len__(self) -> int:
        return self.X.shape[0]

    def to_csv(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.products[0].keys()))
            writer.writeheader()
            writer.writerows(self.products)


def feature_layout() -> tuple[list[str], dict[str, slice]]:
    """Column names and the slice of columns used by each attribute group."""
    names, slices, start = [], {}, 0
    for group, levels in GROUPS:
        names += [f"{group}={lvl}" for lvl in levels]
        slices[group] = slice(start, start + len(levels))
        start += len(levels)
    names.append("log_price_z")
    slices["price"] = slice(start, start + 1)
    return names, slices


def make_catalog(n_products: int = 2000, seed: int = 0) -> Catalog:
    """Generate a catalog with some realistic structure.

    - Each brand has a price tier and a "house style": a brand mostly sells 1-2 styles.
      This makes features correlated, like in a real store.
    - Price = category base price x tier multiplier x lognormal noise.
    """
    rng = np.random.default_rng(seed)

    brand_tier = rng.choice(TIERS, size=N_BRANDS)
    # Dirichlet with small concentration -> each brand favours a few styles.
    brand_style_probs = rng.dirichlet(np.full(len(STYLES), 0.5), size=N_BRANDS)

    products = []
    for i in range(n_products):
        b = int(rng.integers(N_BRANDS))
        cat = CATEGORIES[rng.integers(len(CATEGORIES))]
        style = STYLES[rng.choice(len(STYLES), p=brand_style_probs[b])]
        price = BASE_PRICE[cat] * TIER_PRICE_MULT[brand_tier[b]] * rng.lognormal(0.0, 0.25)
        products.append(
            {
                "product_id": i,
                "category": cat,
                "color": COLORS[rng.integers(len(COLORS))],
                "style": style,
                "fit": FITS[rng.integers(len(FITS))],
                "brand": BRANDS[b],
                "tier": brand_tier[b],
                "price": round(float(price), 2),
            }
        )

    names, slices = feature_layout()
    X = np.zeros((n_products, len(names)))
    for i, p in enumerate(products):
        for group, levels in GROUPS:
            X[i, slices[group].start + levels.index(p[group])] = 1.0
    log_price = np.log([p["price"] for p in products])
    # Standardize log-price to mean 0, sd 1 so it is on the same scale as the one-hots.
    X[:, slices["price"].start] = (log_price - log_price.mean()) / log_price.std()

    return Catalog(products=products, X=X, feature_names=names, group_slices=slices)
