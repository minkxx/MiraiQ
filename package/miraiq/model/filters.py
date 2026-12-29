from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from miraiq.data.records import CachedMedia

# Known Chinese/Korean studio name patterns (for filtering)
CHINESE_KOREAN_STUDIO_PATTERNS = [
    "studio lan",
    "paper plane",
    "pb animation",
    "sharefun",
    "aha entertainment",
    "bug films",
    "cmc media",
    "haoliners",
    "bilibili",
    "tencent",
    "col group",
    "park",
    "studio elle",
    "l2 studio",
    "sparkly key",
    "seven stone",
    "b.cmay",
    "big fire bird",
    "studio hibari",
    "studio flad",
    "studio nanahoshi",
]


@dataclass
class RecommendationFilters:
    """Filters for recommendation query."""

    include_genres: list[str] | None = None
    exclude_genres: list[str] | None = None
    include_tags: list[str] | None = None
    exclude_tags: list[str] | None = None
    min_tag_rank: int = 50
    formats: list[str] | None = None
    year_min: int | None = None
    year_max: int | None = None
    hide_sequels_without_prequel: bool = True
    include_planning: bool = False
    released_only: bool = True
    exclude_chinese_korean: bool = True
    sort_by: str = "predicted"
    limit: int = 50
    mode: str = "for-you"
    similar_to: int | None = None
    diversity: float = 0.0
    seed: int | None = None

    def allows(self, media: CachedMedia, *, is_sequel: bool, planning: bool) -> bool:
        """Check if anime passes all filters."""
        # Released filter (exclude not-yet-released)
        if self.released_only:
            current_year = datetime.now().year
            if media.status == "NOT_YET_RELEASED":
                return False
            if media.season_year and media.season_year > current_year:
                return False

        # Chinese/Korean filter
        if self.exclude_chinese_korean and _is_chinese_korean(media):
            return False

        # Genre filters (ALL specified genres must match)
        if self.include_genres and not all(g in media.genres for g in self.include_genres):
            return False
        if self.exclude_genres and any(g in media.genres for g in self.exclude_genres):
            return False

        # Tag filters (check tag rank threshold)
        tag_ranks = media.tag_ranks
        if self.include_tags and not any(
            tag in tag_ranks and tag_ranks[tag] >= self.min_tag_rank for tag in self.include_tags
        ):
            return False
        if self.exclude_tags and any(
            tag in tag_ranks and tag_ranks[tag] >= self.min_tag_rank for tag in self.exclude_tags
        ):
            return False

        # Format filter
        if self.formats and media.format not in self.formats:
            return False

        # Year filters
        if self.year_min and media.season_year and media.season_year < self.year_min:
            return False
        if self.year_max and media.season_year and media.season_year > self.year_max:
            return False

        # Sequel filter
        if self.hide_sequels_without_prequel and is_sequel:
            return False

        # Planning filter
        return not (not self.include_planning and planning)


def _is_chinese_korean(media: CachedMedia) -> bool:
    """Check if anime is likely Chinese or Korean based on studio names."""
    for studio in media.all_studios:
        studio_lower = studio.lower()
        for pattern in CHINESE_KOREAN_STUDIO_PATTERNS:
            if pattern in studio_lower:
                return True
    return False
