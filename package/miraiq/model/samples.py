"""Map local list entries to training examples."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import orjson

from miraiq.data.records import CachedMedia, CachedUserEntry

from .features import FeatureExtractor
from .profile import PreferenceProfile, cross_fit


@dataclass
class Samples:
    vectors: np.ndarray
    scores: np.ndarray
    weights: np.ndarray
    rated: int
    dropped: int
    profile: PreferenceProfile | None = None


def build_samples(
    entries: list[CachedUserEntry],
    catalog: list[CachedMedia],
    extractor: FeatureExtractor,
    min_ratings: int,
) -> Samples:
    by_id = {item.id: item for item in catalog}
    unique = {e.media_id: e for e in entries}
    matched = [
        e for e in unique.values() if e.media_id in by_id and (e.is_rated or e.is_negative_signal)
    ]
    rated = sum(e.is_rated for e in matched)
    if rated < min_ratings:
        total = sum(e.is_rated for e in entries)
        raise ValueError(
            f"Need {min_ratings} rated anime. Matched {rated} of {total} ratings. "
            "Sync your list to refresh the metadata."
        )
    extractor.fit([by_id[e.media_id] for e in matched])
    vectors = [
        extractor.get_feature_vector(extractor.transform(by_id[e.media_id])) for e in matched
    ]
    X = np.asarray(vectors, dtype=np.float32)
    profile = None
    scores = np.array([e.score if e.is_rated else 2.0 for e in matched], dtype=float)
    weights = np.array([1.0 if e.is_rated else 0.3 for e in matched], dtype=np.float32)
    if extractor.personalized:
        profile = PreferenceProfile.fit(
            matched, by_id, extractor.tag_threshold, extractor.include_metadata
        )
        extra = cross_fit(matched, by_id, extractor.tag_threshold, extractor.include_metadata)
        X = np.column_stack((X, extra))
        for i, e in enumerate(matched):
            item = by_id[e.media_id]
            if not e.is_rated:
                # An unrated drop is weak negative evidence relative to this viewer.
                scores[i] = max(0, profile.scale.mean - profile.scale.spread)
                weights[i] = 0.15
            scores[i] = profile.scale.normalize(scores[i], item)
    return Samples(X, scores.astype(np.float32), weights, rated, len(matched) - rated, profile)


def training_signature(
    entries: list[CachedUserEntry], media: dict[int, CachedMedia], *, personalized: bool = False
) -> str:
    """Detect changed ratings, drops and training features independently of catalog order."""
    extractor = FeatureExtractor()
    rows = []
    for e in sorted(entries, key=lambda e: e.media_id):
        if e.media_id in media and (e.is_rated or e.is_negative_signal):
            features = extractor.transform(media[e.media_id])
            if personalized:
                rows.append((e.score, e.completed_at, features.model_dump()))
            else:
                rows.append((e.score, features.model_dump(exclude={"favourites"})))
    return sha256(orjson.dumps(rows, option=orjson.OPT_SORT_KEYS)).hexdigest()
