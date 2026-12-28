"""Compare candidates to rated titles and apply the existing similarity bonus."""

from __future__ import annotations

from miraiq.data.records import CachedMedia, CachedUserEntry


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
    media: CachedMedia, history: list[tuple[CachedUserEntry, CachedMedia]], top_k: int = 5
) -> list[dict]:
    similarities = []
    for entry, watched_media in history:
        if watched_media.id == media.id:
            continue
        sim = _compute_similarity(media, watched_media)
        if sim["similarity"] > 0:
            similarities.append(
                {
                    "watched_media_id": watched_media.id,
                    "watched_title": watched_media.display_title,
                    "watched_score": entry.score,
                    "shared_genres": sim["shared_genres"],
                    "shared_tags": sim["shared_tags"],
                    "shared_studios": sim["shared_studios"],
                    "similarity": sim["similarity"],
                }
            )

    # Sort by similarity * watched_score (favor similar AND highly rated)
    similarities.sort(key=lambda x: x["similarity"] * (x["watched_score"] or 5), reverse=True)
    return similarities[:top_k]


def adjusted_score(raw: float, matches: list[dict]) -> float:
    boost = sum(
        m["similarity"] * 0.5 * (m["watched_score"] / 10.0)
        for m in matches
        if m["watched_score"] >= 7
    )
    return min(10.0, max(0.0, raw + min(0.5, boost)))
