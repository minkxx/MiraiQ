"""Split by anime ID and keep implicit feedback out of rating targets."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from random import Random

import numpy as np
from sklearn.model_selection import KFold

from miraiq.data.records import CachedMedia, CachedUserEntry


@dataclass
class Fold:
    history: list[CachedUserEntry]
    test: list[CachedUserEntry]


def completion(entry: CachedUserEntry) -> date | None:
    if not entry.completed_at:
        return None
    try:
        return date(**{part: entry.completed_at[part] for part in ("year", "month", "day")})
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def split_history(
    entries: list[CachedUserEntry],
    *,
    temporal: bool = False,
    groups: dict[int, int] | None = None,
    test_size: float = 0.2,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[Fold]:
    unique = {entry.media_id: entry for entry in entries}
    rated = [entry for entry in unique.values() if entry.is_rated]
    if temporal:
        if groups is not None:
            raise ValueError("Choose either temporal or franchise evaluation.")
        if not 0 < test_size < 1:
            raise ValueError("Test size must be between zero and one.")
        dated = [(day, e) for e in rated if (day := completion(e)) is not None]
        dated.sort(key=lambda pair: pair[0])
        if len(dated) < 3 or dated[0][0] == dated[-1][0]:
            raise ValueError("Need three dated ratings across at least two completion dates.")
        # Choose the nearest boundary without splitting entries from a single day.
        target = len(dated) * (1 - test_size)
        boundaries = [i for i in range(1, len(dated)) if dated[i - 1][0] != dated[i][0]]
        cut = min(boundaries, key=lambda i: abs(i - target))
        return [Fold([e for _, e in dated[:cut]], [e for _, e in dated[cut:]])]
    if len(rated) < 3 or n_splits < 2:
        raise ValueError("Need at least three matched ratings and two folds.")
    if groups is not None:
        return franchise_folds(list(unique.values()), groups, n_splits, random_state)
    kfold = KFold(n_splits=min(n_splits, len(rated)), shuffle=True, random_state=random_state)
    folds = []
    for _, test in kfold.split(np.arange(len(rated))):
        targets = [rated[i] for i in test]
        hidden = {e.media_id for e in targets}
        folds.append(Fold([e for i, e in unique.items() if i not in hidden], targets))
    return folds


# Ignore loose connections such as shared characters and non-anime source adaptations.
FRANCHISE_LINKS = {
    "PREQUEL",
    "SEQUEL",
    "PARENT",
    "SIDE_STORY",
    "SPIN_OFF",
    "ALTERNATIVE",
    "SUMMARY",
    "COMPILATION",
    "CONTAINS",
}


def franchise_groups(media: dict[int, CachedMedia]) -> dict[int, int]:
    """Connected components, including IDs mentioned only in relation edges."""
    edges: dict[int, set[int]] = defaultdict(set)
    for item in media.values():
        for relation in item.relations:
            if relation.relation_type in FRANCHISE_LINKS:
                edges[item.id].add(relation.id)
                edges[relation.id].add(item.id)
    groups = {}
    for root in sorted(media):
        if root in groups:
            continue
        pending = [root]
        while pending:
            node = pending.pop()
            if node not in groups:
                groups[node] = root
                pending.extend(edges[node])
    return groups


def franchise_folds(
    entries: list[CachedUserEntry], groups: dict[int, int], n_splits: int, random_state: int
) -> list[Fold]:
    """Balance by rated title count. Withhold all list signals in each test family."""

    def family(e: CachedUserEntry) -> int:
        return groups.get(e.media_id, e.media_id)

    sizes = Counter(family(e) for e in entries if e.is_rated)
    if len(sizes) < 2:
        raise ValueError("Franchise evaluation needs at least two distinct rated franchises.")
    families = sorted(sizes)
    Random(random_state).shuffle(families)
    families.sort(key=lambda k: sizes[k], reverse=True)
    buckets = [set() for _ in range(min(len(sizes), n_splits))]
    loads = [0] * len(buckets)
    for group in families:
        index = min(range(len(buckets)), key=loads.__getitem__)
        buckets[index].add(group)
        loads[index] += sizes[group]
    return [
        Fold(
            [e for e in entries if family(e) not in held],
            [e for e in entries if e.is_rated and family(e) in held],
        )
        for held in buckets
    ]
