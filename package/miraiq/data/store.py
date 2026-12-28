"""Persistence boundary for the CLI, model and API."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .artifacts import Artifacts
from .catalog import Catalog
from .files import data_root, key, read, write
from .records import CachedMedia, CachedUserEntry, CacheMetadata, TasteDriver


class DataStore:
    def __init__(self, cache_dir: Path | str | None = None):
        self.cache_dir = data_root(cache_dir)
        self.user_dir = self.cache_dir / "users"
        self.catalog_path = self.cache_dir / "media_catalog.json"

    def user_path(self, username: str) -> Path:
        return self.user_dir / key(username)

    def catalog(self) -> Catalog:
        return Catalog.load(self.catalog_path)

    def replace_candidates(self, items: list[CachedMedia]) -> None:
        catalog = self.catalog()
        catalog.replace_candidates(items)
        catalog.save(self.catalog_path)

    def merge_history(self, items: dict[int, CachedMedia]) -> int:
        """Add title metadata without changing the recommendation pool."""
        catalog = self.catalog()
        catalog.media.update(items)
        catalog.save(self.catalog_path)
        return len(catalog.candidates)

    def training_media(self, entries: list[CachedUserEntry]) -> list[CachedMedia]:
        return self.catalog().for_user(entries)

    def cache_exists(self, username: str) -> bool:
        return (self.user_path(username) / "user_entries.json").is_file()

    def save_user_entries(self, username: str, entries: list[CachedUserEntry]) -> None:
        write(self.user_path(username) / "user_entries.json", [e.model_dump() for e in entries])

    def load_user_entries(self, username: str) -> list[CachedUserEntry]:
        path = self.user_path(username) / "user_entries.json"
        return [CachedUserEntry.model_validate(e) for e in read(path)] if path.exists() else []

    def save_metadata(self, metadata: CacheMetadata) -> None:
        write(self.user_path(metadata.username) / "metadata.json", metadata.model_dump())

    def load_metadata(self, username: str) -> CacheMetadata | None:
        path = self.user_path(username) / "metadata.json"
        return CacheMetadata.model_validate(read(path)) if path.exists() else None

    def save_model(
        self, username: str, model: Any, feature_names: list[str], model_name: str | None = None
    ) -> None:
        Artifacts(self.cache_dir, username).save(model, feature_names, model_name)

    def load_model(
        self, username: str, model_name: str | None = None
    ) -> tuple[Any, list[str]] | None:
        return Artifacts(self.cache_dir, username).load(model_name)

    def save_taste_drivers(
        self, username: str, drivers: list[TasteDriver], model_name: str | None = None
    ) -> None:
        path = Artifacts(self.cache_dir, username).path("taste.json", model_name)
        write(path, [d.model_dump() for d in drivers])

    def load_taste_drivers(self, username: str, model_name: str | None = None) -> list[TasteDriver]:
        return Artifacts(self.cache_dir, username).drivers(model_name)

    def list_available_models(self, username: str) -> list[str]:
        return Artifacts(self.cache_dir, username).available()

    def model_exists(self, username: str, model_name: str | None = None) -> bool:
        return key(model_name or "gbr") in self.list_available_models(username)

    def clear_user_cache(self, username: str, clear_global: bool = False) -> None:
        path = self.user_path(username)
        if path.exists():
            shutil.rmtree(path)
        if clear_global:
            self.catalog_path.unlink(missing_ok=True)

    def get_cache_info(self, username: str) -> dict[str, Any]:
        entries = self.load_user_entries(username)
        catalog = self.catalog()
        models = self.list_available_models(username)
        metadata = self.load_metadata(username)
        rated = [e for e in entries if e.is_rated]
        return {
            "exists": self.cache_exists(username) or bool(models),
            "cache_dir": str(self.user_path(username)),
            "media_catalog": bool(catalog.candidates),
            "global_catalog": bool(catalog.candidates),
            "user_entries": self.cache_exists(username),
            "metadata": bool(metadata),
            "model": bool(models),
            "available_models": models,
            "synced_at": metadata.synced_at if metadata else None,
            "total_user_entries": len(entries),
            "total_cached_media": len(catalog.candidates),
            "rated": len(rated),
            "matched": sum(e.media_id in catalog.media for e in rated),
        }
