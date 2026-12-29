"""Empirical uncertainty for the raw rating, before any ranking adjustment."""

from __future__ import annotations

from math import ceil, floor

import numpy as np

MIN_SAMPLES = 30
TARGET = 0.8


def calibrate(actual, predicted) -> list[dict]:
    """Group similar rating estimates, retaining enough observations in each group."""
    scores = np.asarray(predicted, dtype=float)
    errors = np.abs(np.asarray(actual, dtype=float) - scores)
    if len(errors) < MIN_SAMPLES:
        return []
    cuts = np.unique(np.quantile(scores, [1 / 3, 2 / 3])) if len(scores) >= 3 * MIN_SAMPLES else []
    groups = np.searchsorted(cuts, scores)
    if any(np.sum(groups == i) < MIN_SAMPLES for i in range(len(cuts) + 1)):
        cuts = []
        groups = np.zeros(len(scores))
    bands = []
    for i, upper in enumerate([*cuts, 10.0]):
        sample = np.sort(errors[groups == i])
        n = len(sample)
        bands.append(
            {
                "upper": float(upper),
                "count": n,
                "radius": float(sample[ceil((n + 1) * TARGET) - 1]),
                "within_one": float(np.mean(sample <= 1.0)),
            }
        )
    return bands


def estimate(bands: list[dict], score: float) -> dict | None:
    for band in bands:
        if score <= band["upper"]:
            radius = band["radius"]
            return {
                "low": max(0.0, floor((score - radius) * 100) / 100),
                "high": min(10.0, ceil((score + radius) * 100) / 100),
                "within_one": band["within_one"],
                "count": band["count"],
            }
    return None


def check_ranges(stats: dict, bands: list[dict], actual, predicted) -> None:
    """Accumulate independent outer-test coverage, width and one-point accuracy."""
    for truth, score in zip(actual, predicted, strict=True):
        interval = estimate(bands, score)
        if interval:
            stats["count"] += 1
            stats["covered"] += int(interval["low"] <= truth <= interval["high"])
            stats["width"] += interval["high"] - interval["low"]
            stats["expected"] += interval["within_one"]
            stats["hits"] += int(abs(truth - score) <= 1)
