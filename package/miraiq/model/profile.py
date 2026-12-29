"""Per-user rating scale and smoothed preference features, fitted on training data only."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from sklearn.model_selection import KFold

from miraiq.data.records import CachedMedia, CachedUserEntry

from .splits import completion


@dataclass(frozen=True)
class RatingScale:
    mean: float
    spread: float
    community_center: float
    slope: float

    @classmethod
    def fit(
        cls, entries: list[CachedUserEntry], media: dict[int, CachedMedia], metadata: bool
    ) -> RatingScale:
        rated = [e for e in entries if e.is_rated]
        scores = [e.score for e in rated if e.score is not None]
        if not scores:
            return cls(5.0, 1.0, 0.0, 0.0)
        mean = float(np.mean(scores))
        spread = max(0.5, float(np.std(scores)))
        pairs = [
            (media[e.media_id].community_score, e.score)
            for e in rated
            if metadata and media[e.media_id].community_score is not None
        ]
        if not pairs:
            return cls(mean, spread, 0.0, 0.0)
        community, personal = np.array(pairs, dtype=float).T
        center = float(community.mean())
        x = community - center
        # Regularization prevents a few titles with almost identical scores dominating.
        slope = float(x @ (personal - mean) / (x @ x + 5.0))
        return cls(mean, spread, center, slope)

    def baseline(self, item: CachedMedia) -> float:
        score = item.community_score
        if score is None:
            return self.mean
        return self.mean + self.slope * (score - self.community_center)

    def normalize(self, score: float, item: CachedMedia) -> float:
        return (score - self.baseline(item)) / self.spread

    def restore(self, value: float, item: CachedMedia) -> float:
        return self.baseline(item) + self.spread * value

    def relative(self, score: float) -> float:
        return max(-2.0, min(2.0, (score - self.mean) / self.spread))


def attributes(item: CachedMedia, threshold: int) -> dict[str, dict[str, float]]:
    genres = sorted(set(item.genres))
    return {
        "genre": dict.fromkeys(genres, 1.0),
        "pair": {f"{a} + {b}": 1.0 for a, b in combinations(genres, 2)},
        "tag": {
            tag: rank / 100
            for tag, rank in item.tag_ranks.items()
            if rank >= threshold and rank > 0
        },
        "studio": dict.fromkeys(item.main_studios, 1.0),
    }


@dataclass
class PreferenceProfile:
    scale: RatingScale
    threshold: int
    affinity: dict[tuple[str, str], float]
    recent: dict[tuple[str, str], float]

    NAMES = (
        "genre_affinity",
        "pair_affinity",
        "tag_affinity",
        "studio_affinity",
        "recent_affinity",
    )

    @classmethod
    def fit(
        cls,
        entries: list[CachedUserEntry],
        media: dict[int, CachedMedia],
        threshold: int,
        metadata: bool,
    ) -> PreferenceProfile:
        scale = RatingScale.fit(entries, media, metadata)
        rated = [e for e in entries if e.is_rated]
        dates = {e.media_id: completion(e) for e in rated}
        latest = max((d for d in dates.values() if d), default=None)
        sums = defaultdict(float)
        counts = defaultdict(float)
        recent_sums = defaultdict(float)
        recent_counts = defaultdict(float)
        for entry in rated:
            item = media[entry.media_id]
            if entry.score is None:
                continue
            value = scale.relative(entry.score)
            day = dates[entry.media_id]
            recency = 2 ** (-((latest - day).days / 180)) if day and latest else 0.0
            for category, terms in attributes(item, threshold).items():
                for term, weight in terms.items():
                    key = (category, term)
                    sums[key] += value * weight
                    counts[key] += weight
                    recent_sums[key] += value * weight * recency
                    recent_counts[key] += weight * recency
        # Five neutral observations shrink sparse preferences toward zero.
        return cls(
            scale,
            threshold,
            {k: v / (5 + counts[k]) for k, v in sums.items()},
            {k: v / (5 + recent_counts[k]) for k, v in recent_sums.items()},
        )

    def matches(self, item: CachedMedia) -> list[tuple[str, float]]:
        """Strongest associations in this title, distinct from model contributions."""
        terms = [
            (term, weight * self.affinity.get((category, term), 0))
            for category, group in attributes(item, self.threshold).items()
            for term, weight in group.items()
        ]
        return sorted([(t, v) for t, v in terms if abs(v) >= 0.01], key=lambda pair: -abs(pair[1]))[
            :3
        ]

    def vector(self, item: CachedMedia) -> list[float]:
        values = []
        recent = []
        for category, terms in attributes(item, self.threshold).items():
            total = sum(terms.values()) or 1.0
            values.append(
                sum(w * self.affinity.get((category, t), 0) for t, w in terms.items()) / total
            )
            if terms:
                recent.append(
                    sum(w * self.recent.get((category, t), 0) for t, w in terms.items()) / total
                )
        return [*values, sum(recent) / max(1, len(recent))]


def cross_fit(
    entries: list[CachedUserEntry], media: dict[int, CachedMedia], threshold: int, metadata: bool
) -> np.ndarray:
    """No training example can contribute its own rating to its input features."""
    out = np.zeros((len(entries), len(PreferenceProfile.NAMES)), dtype=np.float32)
    if len(entries) < 2:
        return out
    folds = KFold(n_splits=min(5, len(entries)), shuffle=True, random_state=42)
    for train, test in folds.split(np.arange(len(entries))):
        profile = PreferenceProfile.fit([entries[i] for i in train], media, threshold, metadata)
        for i in test:
            out[i] = profile.vector(media[entries[i].media_id])
    return out
