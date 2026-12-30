"""Synchronize AniList data without depending on a terminal."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from miraiq.data import DataStore
from miraiq.data.records import CacheMetadata

from .client import AniListClient, RateLimiter, entry_to_cached, media_to_cached


class SyncEngine:
    TARGET_CATALOG_SIZE = 2000
    EXCLUDE_GENRES = ["Hentai", "Erotica"]

    def __init__(self, cache_manager: DataStore, rate_limiter: RateLimiter | None = None):
        self.store = cache_manager
        self.rate_limiter = rate_limiter or RateLimiter()

    async def sync_profile(self, username: str) -> CacheMetadata:
        """Refresh artwork without replacing the list or its sync timestamp."""
        if not self.store.load_metadata(username):
            raise ValueError(f"Run 'miraiq sync {username}' first.")
        async with AniListClient(self.rate_limiter) as client:
            user = await client.get_user(username)
        metadata = self.store.load_metadata(username)
        if (
            not metadata
            or not user
            or user.id != metadata.user_id
            or user.name.casefold() != username.casefold()
        ):
            raise ValueError("AniList profile did not match the cached user.")
        metadata.avatar_url = user.avatar_url
        metadata.banner_url = user.bannerImage
        self.store.save_metadata(metadata)
        return metadata

    async def sync_user(self, username: str, force: bool = False) -> CacheMetadata:
        self.store.user_path(username)  # Validate before sending any requests.
        async with AniListClient(self.rate_limiter) as client:
            collection = await client.get_user_list(username)
        user = collection.user
        if user.name.casefold() != username.casefold():
            raise ValueError("AniList returned a different user. Local list unchanged.")
        media = {}
        entries = {}
        for group in collection.lists:
            for entry in group.entries:
                cached = entry_to_cached(entry)
                cached.favourite = cached.media_id in collection.favourite_ids
                if entry.media and entry.media.id != cached.media_id:
                    raise ValueError("AniList returned mismatched anime IDs. Local list unchanged.")
                entries[cached.media_id] = cached
                if entry.media:
                    media[entry.media.id] = media_to_cached(entry.media)
        if not entries and self.store.load_user_entries(username) and not force:
            raise ValueError("Empty AniList response. Use sync --force to replace a nonempty list.")
        catalog = self.store.merge_history(media)
        missing = catalog.missing_ratings(list(entries.values()))
        metadata = CacheMetadata(
            username=username,
            user_id=user.id,
            avatar_url=user.avatar_url,
            banner_url=user.bannerImage,
            synced_at=datetime.now().isoformat(),
            total_user_entries=len(entries),
            total_cached_media=len(catalog.candidates),
            missing_ratings=sorted(missing),
        )
        self.store.save_user_entries(username, list(entries.values()))
        self.store.save_metadata(metadata)
        return metadata

    async def fetch_catalog(self, limit: int = TARGET_CATALOG_SIZE) -> CacheMetadata:
        if limit < 1:
            raise ValueError("Catalog size must be positive.")
        items = {}
        async with AniListClient(self.rate_limiter) as client:
            page_num = 1
            while len(items) < limit:
                page = await client.get_popular_anime(
                    page=page_num, per_page=50, exclude_genres=self.EXCLUDE_GENRES
                )
                if page.pageInfo.currentPage != page_num or not page.media:
                    raise ValueError("Incomplete catalog response. Existing catalog unchanged.")
                for anime in page.media:
                    if not anime.isAdult:
                        items[anime.id] = media_to_cached(anime)
                    if len(items) == limit:
                        break
                if not page.pageInfo.hasNextPage:
                    break
                page_num += 1
        if not items:
            raise ValueError("AniList returned no candidates. Existing catalog unchanged.")
        self.store.replace_candidates(list(items.values()), requested=limit)
        return CacheMetadata(
            username="__global__",
            user_id=0,
            synced_at=datetime.now().isoformat(),
            total_user_entries=0,
            total_cached_media=len(items),
        )


async def run_sync(
    username: str, cache_dir: str | Path | None = None, force: bool = False
) -> CacheMetadata:
    return await SyncEngine(DataStore(cache_dir)).sync_user(username, force)


async def run_fetch_catalog(
    cache_dir: str | Path | None = None, limit: int = SyncEngine.TARGET_CATALOG_SIZE
) -> CacheMetadata:
    return await SyncEngine(DataStore(cache_dir)).fetch_catalog(limit)
