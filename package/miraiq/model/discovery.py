"""Discovery preferences affect ordering, never the underlying rating estimate."""

from __future__ import annotations

from math import log1p
from random import Random

from miraiq.data.records import CachedMedia, CachedUserEntry

from .similarity import _compute_similarity

MODES = (
    "for-you",
    "hidden-gems",
    "different",
    "similar",
    "comfort",
    "trending",
    "planning",
    "surprise",
)


def validate(mode: str, anchor: int | None, diversity: float, sort: str, planning: bool):
    if mode not in MODES:
        raise ValueError("Choose a mode from " + ", ".join(MODES))
    if (mode == "similar") != (anchor is not None):
        raise ValueError("Use --mode similar with --similar-to ID.")
    if mode == "planning" and not planning:
        raise ValueError("Planning mode requires planned titles.")
    if not 0 <= diversity <= 1:
        raise ValueError("Diversity must be between 0 and 1.")
    if sort != "predicted" and (diversity or mode not in ("for-you", "planning")):
        raise ValueError("Discovery ranking requires --sort predicted.")


def resemblance(a, b, vectors=None):
    if a.id == b.id:
        return 1.0
    base = _compute_similarity(a, b)["similarity"]
    if vectors and a.id in vectors and b.id in vectors:
        base += 0.4 * max(0, float(vectors[a.id] @ vectors[b.id])) * (1 - base)
    return min(1.0, base)


def signals(
    entries: list[CachedUserEntry], media: dict[int, CachedMedia], feedback: dict[int, str]
):
    """Direct feedback overrides activity. Ratings and drops already train the model."""
    strengths = {}
    for e in entries:
        if e.status == "DROPPED":
            continue
        if e.favourite or e.repeat:
            strengths[e.media_id] = 0.4 if e.favourite else min(0.35, 0.2 + 0.05 * e.repeat)
        elif not e.is_rated and e.status in ("COMPLETED", "PLANNING"):
            strengths[e.media_id] = 0.12 if e.status == "COMPLETED" else 0.05
    for i, action in feedback.items():
        strengths[i] = 0.8 if action == "more" else -0.8
    return [(media[i], weight) for i, weight in strengths.items() if i in media]


def activity_change(item, sources, vectors=None):
    positive = negative = 0.0
    for source, weight in sources:
        if item.id == source.id:
            continue
        value = weight * resemblance(item, source, vectors) ** 2
        positive = max(positive, value)
        negative = min(negative, value)
    return positive + negative


def diversify(
    items: list[CachedMedia],
    scores: list[float],
    limit: int,
    strength: float,
    groups: dict[int, int],
    vectors=None,
):
    """Greedy maximal marginal relevance with a bounded penalty in rating points."""
    order = sorted(range(len(items)), key=lambda i: -scores[i])
    if not strength:
        return order[:limit]
    # Even the last requested result cannot fall below this bound. Avoid
    # recomputing overlap against the long tail of a large catalog.
    if 0 < limit < len(order):
        threshold = scores[order[limit - 1]] - 2 * strength
        order = [i for i in order if scores[i] >= threshold]
    best_overlap = [0.0] * len(items)
    chosen = []
    while order and len(chosen) < limit:
        # Only titles within the maximum penalty of the leader can win.
        best = order[0]
        value = float("-inf")
        for i in order:
            if scores[i] < value:
                break
            adjusted = scores[i] - 2 * strength * best_overlap[i]
            if adjusted > value:
                best, value = i, adjusted
        order.remove(best)
        chosen.append(best)
        if len(chosen) == limit:
            break
        picked = items[best]
        for i in order:
            item = items[i]
            same = groups.get(picked.id, picked.id) == groups.get(item.id, item.id)
            overlap = 1.0 if same else resemblance(item, picked, vectors)
            best_overlap[i] = max(best_overlap[i], overlap)
    return chosen


def discover(results, filters, anchor, groups, vectors):
    items = [r.media for r in results]
    mode = filters.mode
    scores = [r.predicted_score for r in results]
    if mode == "hidden-gems":
        known = [m.popularity for m in items if m.popularity]
        if not known:
            raise ValueError("No popularity data. Refresh the catalog.")
        peak = log1p(max(known))
        scores = [
            s + 2 * (1 - log1p(m.popularity) / peak) if m.popularity else s
            for s, m in zip(scores, items, strict=True)
        ]
    elif mode == "trending":
        peak = max(m.trending or 0 for m in items)
        if not peak:
            raise ValueError("No trending data. Refresh with 'miraiq catalog'.")
        scores = [
            s + 2 * log1p(m.trending or 0) / log1p(peak) for s, m in zip(scores, items, strict=True)
        ]
    elif mode == "similar":
        scores = [
            s + 5 * resemblance(m, anchor, vectors) for s, m in zip(scores, items, strict=True)
        ]
    elif mode in ("different", "comfort"):
        sign = 1 if mode == "comfort" else -1
        for i, r in enumerate(results):
            scores[i] += sign * 2 * max((m["similarity"] for m in r.similar_to), default=0.0)
    elif mode == "surprise":
        rng = Random(filters.seed)
        scores = [s + rng.uniform(-1.5, 1.5) for s in scores]
    order = diversify(items, scores, filters.limit, filters.diversity, groups, vectors)
    return [results[i] for i in order]
