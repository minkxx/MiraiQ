from __future__ import annotations

from pydantic import BaseModel, Field


class CachedRelation(BaseModel):
    id: int
    relation_type: str
    title_romaji: str | None = None
    title_english: str | None = None


class CachedMedia(BaseModel):
    """Lightweight media for caching."""

    id: int
    title_romaji: str
    title_english: str | None = None
    title_native: str | None = None
    format: str | None = None
    status: str | None = None
    season_year: int | None = None
    season: str | None = None
    episodes: int | None = None
    duration: int | None = None
    genres: list[str] = Field(default_factory=list)
    tag_ranks: dict[str, int] = Field(default_factory=dict)
    main_studios: list[str] = Field(default_factory=list)
    all_studios: list[str] = Field(default_factory=list)
    average_score: int | None = None
    popularity: int | None = None
    trending: int | None = None
    favourites: int | None = None
    is_adult: bool = False
    source: str | None = None
    description: str | None = None
    cover_image: str | None = None
    banner_image: str | None = None
    site_url: str | None = None
    synonyms: list[str] = Field(default_factory=list)
    relations: list[CachedRelation] = Field(default_factory=list)

    @property
    def display_title(self) -> str:
        return self.title_english or self.title_romaji or self.title_native or f"ID:{self.id}"

    @property
    def community_score(self) -> float | None:
        if self.average_score is not None:
            return self.average_score / 10.0
        return None


class CachedUserEntry(BaseModel):
    id: int
    media_id: int
    status: str
    score: float | None = None  # 0-10
    progress: int = 0
    repeat: int = 0
    favourite: bool = False
    started_at: dict | None = None
    completed_at: dict | None = None
    updated_at: int | None = None

    @property
    def is_rated(self) -> bool:
        return self.score is not None and self.score > 0

    @property
    def is_negative_signal(self) -> bool:
        return self.status == "DROPPED"


class CacheMetadata(BaseModel):
    username: str
    user_id: int
    avatar_url: str | None = None
    banner_url: str | None = None
    synced_at: str
    total_user_entries: int
    total_cached_media: int
    missing_ratings: list[int] = Field(default_factory=list)
    model_version: str = "1.0"
    anilist_api_version: str = "2024-01-01"


class TasteDriver(BaseModel):
    """A learned taste driver (feature weight)."""

    feature: str
    weight: float
    feature_type: str  # genre, tag, studio, format, metadata
    description: str
    is_positive: bool

    @property
    def abs_weight(self) -> float:
        return abs(self.weight)


class RecommendationResult(BaseModel):
    """A recommended anime with prediction details."""

    media: CachedMedia
    predicted_score: float
    rank: int | None = None
    rating_estimate: float | None = None
    rating_interval: dict | None = None
    taste_matches: list[tuple[str, float]] = Field(default_factory=list)
    community_score: float | None
    score_difference: float  # predicted - community
    activity_adjustment: float = 0.0
    is_planning: bool = False
    is_sequel_without_prequel: bool = False
    prequel_title: str | None = None
    similar_to: list[dict] = Field(
        default_factory=list,
    )  # watched_title, watched_score, shared_genres, shared_tags, shared_studios, similarity

    @property
    def display_title(self) -> str:
        return self.media.display_title

    def to_dict(self) -> dict:
        """Serialize to a flat dict friendly for a React/HTTP frontend.

        Media fields (including cover/banner URLs) are flattened to top level
        alongside the prediction fields so a backend can return everything the
        frontend needs in one payload.
        """
        m = self.media.model_dump()
        avg_score = m.get("average_score")
        return {
            # --- media (flattened) ---
            "id": m.get("id"),
            "title_romaji": m.get("title_romaji"),
            "title_english": m.get("title_english"),
            "title_native": m.get("title_native"),
            "display_title": self.display_title,
            "format": m.get("format"),
            "status": m.get("status"),
            "season_year": m.get("season_year"),
            "season": m.get("season"),
            "episodes": m.get("episodes"),
            "duration": m.get("duration"),
            "genres": m.get("genres"),
            "tag_ranks": m.get("tag_ranks"),
            "main_studios": m.get("main_studios"),
            "all_studios": m.get("all_studios"),
            "average_score": avg_score,
            "community_score": round(avg_score / 10.0, 2) if avg_score is not None else None,
            "popularity": m.get("popularity"),
            "trending": m.get("trending"),
            "favourites": m.get("favourites"),
            "is_adult": m.get("is_adult"),
            "source": m.get("source"),
            "description": m.get("description"),
            "cover_image": m.get("cover_image"),
            "banner_image": m.get("banner_image"),
            "site_url": m.get("site_url"),
            "synonyms": m.get("synonyms"),
            "relations": m.get("relations"),
            # --- prediction ---
            "predicted_score": self.predicted_score,
            "rank": self.rank,
            "rating_estimate": self.rating_estimate,
            "rating_interval": self.rating_interval,
            "taste_matches": self.taste_matches,
            "community_score_pred": self.community_score,
            "score_difference": self.score_difference,
            "activity_adjustment": self.activity_adjustment,
            "is_planning": self.is_planning,
            "is_sequel_without_prequel": self.is_sequel_without_prequel,
            "prequel_title": self.prequel_title,
            "similar_to": self.similar_to,
        }
