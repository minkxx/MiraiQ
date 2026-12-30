"""Compare candidates to rated titles and apply the existing similarity bonus."""

from __future__ import annotations

import numpy as np

from miraiq.data.records import CachedMedia, CachedUserEntry

from .profile import PreferenceProfile


def _compute_similarity(media1: CachedMedia, media2: CachedMedia) -> dict:
    """Compute similarity between two anime based on shared genres, tags, studios."""
    genres1 = set(media1.genres)
    genres2 = set(media2.genres)
    tags1 = set(media1.tag_ranks.keys())
    tags2 = set(media2.tag_ranks.keys())
    studios1 = set(media1.main_studios)
    studios2 = set(media2.main_studios)

    shared_genres = genres1 & genres2
    shared_tags = tags1 & tags2
    shared_studios = studios1 & studios2

    # Jaccard-like similarity for each dimension
    genre_score = len(shared_genres) / max(len(genres1 | genres2), 1)
    tag_score = len(shared_tags) / max(len(tags1 | tags2), 1)
    studio_score = len(shared_studios) / max(len(studios1 | studios2), 1)

    # Weighted combination
    similarity = 0.5 * genre_score + 0.3 * tag_score + 0.2 * studio_score

    return {
        "shared_genres": sorted(shared_genres),
        "shared_tags": sorted(shared_tags),
        "shared_studios": sorted(shared_studios),
        "similarity": round(similarity, 3),
    }


def similar_watched(
    media: CachedMedia,
    history: list[tuple[CachedUserEntry, CachedMedia]],
    top_k: int = 5,
    *,
    personalized: bool = False,
    vectors: dict[int, np.ndarray] | None = None,
) -> list[dict]:
    similarities = []
    query = vectors.get(media.id) if vectors else None
    for entry, watched_media in history:
        if watched_media.id == media.id:
            continue
        sim = _compute_similarity(media, watched_media)
        if query is not None and vectors is not None and watched_media.id in vectors:
            cosine = min(1.0, max(0.0, float(query @ vectors[watched_media.id])))
            # Add evidence in the remaining gap, keeping similarity bounded by one.
            base = sim["similarity"]
            sim["synopsis_similarity"] = round(cosine, 3)
            sim["similarity"] = round(base + 0.4 * cosine * (1 - base), 3)
        if sim["similarity"] > 0:
            similarities.append(
                {
                    "watched_media_id": watched_media.id,
                    "watched_title": watched_media.display_title,
                    "watched_cover_image": watched_media.cover_image,
                    "watched_score": entry.score,
                    **sim,
                }
            )

    # Sort by similarity * watched_score (favor similar AND highly rated)
    if personalized:
        # Select neighbors by resemblance so disliked examples can contribute too.
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        return similarities[:top_k]
    similarities.sort(key=lambda x: x["similarity"] * (x["watched_score"] or 5), reverse=True)
    return similarities[:top_k]


def adjusted_score(
    raw: float, matches: list[dict], profile: PreferenceProfile | None = None
) -> float:
    if profile:
        scale = profile.scale
        support = sum(m["similarity"] ** 2 for m in matches)
        signal = sum(m["similarity"] ** 2 * scale.relative(m["watched_score"]) for m in matches)
        adjustment = max(-0.5, min(0.5, scale.spread * signal / (2 + support)))
        return min(10.0, max(0.0, raw + adjustment))
    boost = sum(
        m["similarity"] * 0.5 * (m["watched_score"] / 10.0)
        for m in matches
        if m["watched_score"] >= 7
    )
    return min(10.0, max(0.0, raw + min(0.5, boost)))
