"""Per-fold errors and top-k retrieval, with explicit denominators."""

from __future__ import annotations

from dataclasses import dataclass
from math import log2

import numpy as np

HIT_AT = (10, 20, 50)


def _ranks(values: np.ndarray) -> np.ndarray:
    # Average ranks for ties. Correlation is invariant to the zero-based offset.
    _, index, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts + 1) / 2)[index]


def spearman(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    if len(actual) < 2 or np.ptp(actual) == 0 or np.ptp(predicted) == 0:
        return None
    return float(np.corrcoef(_ranks(actual), _ranks(predicted))[0, 1])


@dataclass
class FoldScore:
    model: str
    fold: int
    n_train: int
    n_test: int
    rmse: float | None
    mae: float | None
    spearman: float | None
    relevant: int
    hits: dict[int, int]
    slots: int
    ndcg: float | None


def score_fold(
    name: str,
    fold: int,
    n_train: int,
    actual: np.ndarray,
    predictions: list[float] | None,
    ranked: list[int],
    liked: set[int],
) -> FoldScore:
    """Binary relevance matches recall. Unobserved recommendations earn no credit."""
    rmse = mae = rho = ndcg = None
    if predictions is not None:
        pred = np.asarray(predictions, dtype=float)
        if pred.shape != actual.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid rating predictions from {name}.")
        errors = actual - pred
        rmse = float(np.sqrt(np.mean(errors**2)))
        mae = float(np.mean(abs(errors)))
        rho = spearman(actual, pred)
    hits = {k: len(liked.intersection(ranked[:k])) for k in HIT_AT}
    slots = min(len(ranked), 10) if liked else 0
    if slots:
        discounts = [1 / log2(i + 2) for i in range(slots)]
        dcg = sum(weight for i, weight in enumerate(discounts) if ranked[i] in liked)
        ndcg = dcg / sum(discounts[: len(liked)])
    return FoldScore(
        name, fold, n_train, len(actual), rmse, mae, rho, len(liked), hits, slots, ndcg
    )


def summarize(scores: list[FoldScore]) -> dict[str, float | int]:
    """Pool errors by rating and retrieval by slot/positive. Average rank metrics by fold."""
    count = sum(s.n_test for s in scores)
    relevant = sum(s.relevant for s in scores)
    slots = sum(s.slots for s in scores)
    out: dict[str, float | int] = {"folds": len(scores)}
    if all(s.rmse is not None for s in scores):
        out["rmse"] = (
            sum(s.rmse**2 * s.n_test for s in scores if s.rmse is not None) / count
        ) ** 0.5
        out["mae"] = sum(s.mae * s.n_test for s in scores if s.mae is not None) / count
    correlations = [s.spearman for s in scores if s.spearman is not None]
    if correlations:
        out["spearman"] = float(np.mean(correlations))
    if slots:
        out["precision@10"] = sum(s.hits[10] for s in scores) / slots
        out["ndcg@10"] = float(np.mean([s.ndcg for s in scores if s.ndcg is not None]))
        for k in HIT_AT:
            out[f"recall@{k}"] = sum(s.hits[k] for s in scores) / relevant
    return out
