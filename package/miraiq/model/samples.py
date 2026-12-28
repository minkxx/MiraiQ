"""Map local list entries to training examples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from miraiq.data.records import CachedMedia, CachedUserEntry

from .features import FeatureExtractor


@dataclass
class Samples:
    vectors: np.ndarray
    scores: np.ndarray
    weights: np.ndarray
    rated: int
    dropped: int


def build_samples(
    entries: list[CachedUserEntry],
    catalog: list[CachedMedia],
    extractor: FeatureExtractor,
    min_ratings: int,
) -> Samples:
    by_id = {item.id: item for item in catalog}
    matched = [e for e in entries if e.media_id in by_id and (e.is_rated or e.is_negative_signal)]
    rated = sum(e.is_rated for e in matched)
    if rated < min_ratings:
        total = sum(e.is_rated for e in entries)
        raise ValueError(
            f"Need {min_ratings} rated anime. Matched {rated} of {total} ratings. "
            "Sync your list to refresh the metadata."
        )
    extractor.fit(catalog)
    vectors = [
        extractor.get_feature_vector(extractor.transform(by_id[e.media_id])) for e in matched
    ]
    # Unrated drops retain the original low score with reduced weight.
    return Samples(
        np.asarray(vectors, dtype=np.float32),
        np.array([e.score if e.is_rated else 2.0 for e in matched], dtype=np.float32),
        np.array([1.0 if e.is_rated else 0.3 for e in matched], dtype=np.float32),
        rated,
        len(matched) - rated,
    )
