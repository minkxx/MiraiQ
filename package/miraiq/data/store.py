"""Persistence boundary for the CLI, model and API."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from miraiq import DEFAULT_MODEL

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

    def benchmark_path(self, username: str, name: str) -> Path:
        return self.user_path(username) / "benchmarks" / f"{key(name)}.json"

    def list_benchmarks(self, username: str) -> list[str]:
        folder = self.user_path(username) / "benchmarks"
        return sorted(path.stem for path in folder.glob("*.json") if path.is_file())

    def load_benchmark(self, username: str, name: str) -> dict:
        path = self.benchmark_path(username, name)
        if not path.is_file():
            raise ValueError(f"No saved benchmark named {name} for {username}.")
        return read(path)

    def save_benchmark(self, username: str, name: str, snapshot: dict) -> None:
        path = self.benchmark_path(username, name)
        if path.exists():
            raise ValueError(f"Benchmark {name} already exists. Choose another name.")
        write(path, snapshot)

    def catalog(self) -> Catalog:
        return Catalog.load(self.catalog_path)

    def replace_candidates(self, items: list[CachedMedia], *, requested: int | None = None) -> None:
        catalog = self.catalog()
        catalog.replace_candidates(items, requested)
        catalog.save(self.catalog_path)

    def merge_history(self, items: dict[int, CachedMedia]) -> Catalog:
        """Add title metadata without changing the recommendation pool."""
        catalog = self.catalog()
        catalog.media.update(items)
        catalog.save(self.catalog_path)
        return catalog

    def training_media(self, entries: list[CachedUserEntry]) -> list[CachedMedia]:
        media = self.catalog().media
        return [media[e.media_id] for e in entries if e.media_id in media]

    def cache_exists(self, username: str) -> bool:
        return (self.user_path(username) / "user_entries.json").is_file()

    def feedback(self, username: str) -> dict[int, str]:
        path = self.user_path(username) / "feedback.json"
        return {int(i): action for i, action in read(path).items()} if path.exists() else {}

    def set_feedback(self, username: str, media_id: int, action: str) -> None:
        if action not in ("more", "hide", "undo"):
            raise ValueError("Choose more, hide or undo.")
        if not self.cache_exists(username):
            raise ValueError("Sync the user first.")
        path = self.user_path(username) / "feedback.json"
        data = self.feedback(username)
        if action == "undo":
            data.pop(media_id, None)
        else:
            if media_id not in self.catalog().media:
                raise ValueError("Unknown anime ID.")
            data[media_id] = action
        write(path, {str(i): value for i, value in data.items()})

    def save_user_entries(self, username: str, entries: list[CachedUserEntry]) -> None:
        write(self.user_path(username) / "user_entries.json", [e.model_dump() for e in entries])

    def load_user_entries(self, username: str) -> list[CachedUserEntry]:
        path = self.user_path(username) / "user_entries.json"
        if not path.exists():
            return []
        # Older caches may repeat an entry across custom AniList groups.
        records = map(CachedUserEntry.model_validate, read(path))
        return list({e.media_id: e for e in records}.values())

    def save_metadata(self, metadata: CacheMetadata) -> None:
        write(self.user_path(metadata.username) / "metadata.json", metadata.model_dump())

    def load_metadata(self, username: str) -> CacheMetadata | None:
        path = self.user_path(username) / "metadata.json"
        return CacheMetadata.model_validate(read(path)) if path.exists() else None

    def profile(self, username: str) -> dict[str, str | None]:
        metadata = self.load_metadata(username)
        return {
            "avatar_url": metadata.avatar_url if metadata else None,
            "banner_url": metadata.banner_url if metadata else None,
        }

    def training_info(self, username: str, model_name: str | None = None) -> dict:
        return Artifacts(self.cache_dir, username).training_info(model_name)

    def save_model(
        self,
        username: str,
        model: Any,
        feature_names: list[str],
        model_name: str | None = None,
        *,
        training: dict | None = None,
    ) -> None:
        Artifacts(self.cache_dir, username).save(model, feature_names, model_name, training)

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
        return key(model_name or DEFAULT_MODEL) in self.list_available_models(username)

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
            "avatar_url": metadata.avatar_url if metadata else None,
            "banner_url": metadata.banner_url if metadata else None,
            "synced_at": metadata.synced_at if metadata else None,
            "total_user_entries": len(entries),
            "total_cached_media": len(catalog.candidates),
            "rated": len(rated),
            "matched": sum(e.media_id in catalog.media for e in rated),
        }
