"""BM25 product search in pure Python, standing in for WebShop's Lucene (Pyserini) index.

WebShop indexes, for each product, the lowercased text: title + description + first bullet point
+ option values, and ranks with Lucene's BM25 (k1 = 0.9, b = 0.4, Pyserini's defaults) after
Lucene's English analysis (lowercase, drop stop words, Porter stemming). We do the same here, so
that no Java is needed. Rankings will be close to, not identical to, Lucene's (tokenisers differ in
small ways); this is documented as a deviation from the original environment.

BM25 score of document D for query Q:
    sum over query terms t:  idf(t) * tf(t,D) * (k1 + 1) / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl))
    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))           (Lucene's idf)
tf: how often t appears in D; |D|: document length; avgdl: average length; N: number of docs.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import snowballstemmer

# Lucene's default English stop words (EnglishAnalyzer.ENGLISH_STOP_WORDS_SET).
STOP = set(
    "a an and are as at be but by for if in into is it no not of on or such that the their then "
    "there these they this to was will with".split()
)
_stem = snowballstemmer.stemmer("porter").stemWord


def analyze(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def product_document(p: dict) -> str:
    """The text WebShop indexes for a product (search_engine/convert_product_file_format.py)."""
    option_text = ", and ".join(f"{name}: {', '.join(vals)}" for name, vals in p.get("options", {}).items())
    return " ".join([p["Title"], p["Description"], p["BulletPoints"][0], option_text]).lower()


class BM25Search:
    def __init__(self, products: list[dict], k1: float = 0.9, b: float = 0.4):
        self.asins = [p["asin"] for p in products]
        self.k1, self.b = k1, b
        docs = [analyze(product_document(p)) for p in products]
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avgdl = sum(self.len) / len(docs)
        df = Counter(t for d in self.tf for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[int]] = {}
        for i, d in enumerate(self.tf):
            for t in d:
                self.postings.setdefault(t, []).append(i)

    def scores(self, query: str) -> dict[int, float]:
        out: dict[int, float] = {}
        for t in set(analyze(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                f = self.tf[i][t]
                norm = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
                out[i] = out.get(i, 0.0) + idf * f * (self.k1 + 1) / norm
        return out

    def search(self, query: str, k: int = 50) -> list[str]:
        """Top-k product ids, best first (ties broken by catalog order, so results are deterministic)."""
        s = self.scores(query)
        ranked = sorted(s, key=lambda i: (-s[i], i))[:k]
        return [self.asins[i] for i in ranked]
