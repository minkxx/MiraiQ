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

    @classmethod
    def load(cls, path: Path) -> Catalog:
        if not path.exists():
            return cls()
        raw = read(path)
        # Original catalogs are arrays containing candidates only.
        rows = raw if isinstance(raw, list) else raw["media"]
        media = {item.id: item for item in map(CachedMedia.model_validate, rows)}
        return cls(media, list(media) if isinstance(raw, list) else raw["candidates"])

    def save(self, path: Path) -> None:
        write(
            path,
            {"candidates": self.candidates, "media": [m.model_dump() for m in self.media.values()]},
        )

    def replace_candidates(self, items: list[CachedMedia]) -> None:
        refreshed = {m.id: m for m in items}
        self.media.update(refreshed)
        self.candidates = list(refreshed)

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
