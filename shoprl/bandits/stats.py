"""Confidence intervals over seeds."""

from __future__ import annotations

import numpy as np
from scipy import stats


def mean_ci(values: np.ndarray, level: float = 0.95, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean and half-width of a t-based confidence interval across seeds.

    Each seed is one independent run, so the seed results are i.i.d. samples.
    With n seeds, sample sd s:  half_width = t_{(1+level)/2, n-1} * s / sqrt(n).
    Returns (mean, half_width); the interval is mean +/- half_width.
    """
    values = np.asarray(values, dtype=float)
    n = values.shape[axis]
    mean = values.mean(axis=axis)
    if n < 2:
        return mean, np.zeros_like(mean)
    sem = values.std(axis=axis, ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.5 + level / 2, df=n - 1)
    return mean, t * sem
