"""One metadata record per anime. Only the curated candidate IDs are recommendable."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .files import read, write
from .records import CachedMedia, CachedUserEntry


@dataclass
class Catalog:
    media: dict[int, CachedMedia] = field(default_factory=dict)
    candidates: list[int] = field(default_factory=list)
    requested: int | None = None

    def missing_ratings(self, entries: list[CachedUserEntry]) -> set[int]:
        return {e.media_id for e in entries if e.is_rated and e.media_id not in self.media}

    def needs_expansion(self, default: int) -> bool:
        # A successful fetch can be smaller than requested when AniList runs out of pages.
        return not self.candidates or (self.requested is None and len(self.candidates) < default)

    @classmethod
    def load(cls, path: Path) -> Catalog:
        if not path.exists():
            return cls()
        raw = read(path)
        # Original catalogs are arrays containing candidates only.
        rows = raw if isinstance(raw, list) else raw["media"]
        media = {item.id: item for item in map(CachedMedia.model_validate, rows)}
        if isinstance(raw, list):
            return cls(media, list(media))
        ids = list(dict.fromkeys(raw["candidates"]))
        valid = [i for i in ids if i in media]
        return cls(media, valid, raw.get("requested") if len(ids) == len(valid) else None)

    def save(self, path: Path) -> None:
        write(
            path,
            {
                "requested": self.requested,
                "candidates": self.candidates,
                "media": [m.model_dump() for m in self.media.values()],
            },
        )

    def replace_candidates(self, items: list[CachedMedia], requested: int | None = None) -> None:
        refreshed = {m.id: m for m in items}
        self.media.update(refreshed)
        self.candidates = list(refreshed)
        self.requested = requested

    def recommendations(self) -> list[CachedMedia]:
        return [self.media[i] for i in self.candidates]

    def for_user(self, entries: list[CachedUserEntry]) -> list[CachedMedia]:
        ids = dict.fromkeys([*self.candidates, *(entry.media_id for entry in entries)])
        return [self.media[i] for i in ids if i in self.media]

    def labels(
        self,
        *,
        genres: bool = False,
        studios: bool = False,
        formats: bool = False,
        min_rank: int = 50,
    ) -> list[str]:
        """Browse candidate metadata without requiring a user or a trained model."""
        values: set[str] = set()
        for item in self.recommendations():
            if genres:
                values.update(item.genres)
            elif studios:
                values.update(item.main_studios)
            elif formats:
                if item.format:
                    values.add(item.format)
            else:
                values.update(tag for tag, rank in item.tag_ranks.items() if rank >= min_rank)
        return sorted(values)
