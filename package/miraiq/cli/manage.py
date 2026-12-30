"""Manage the shared catalog and individual users."""

from __future__ import annotations

import asyncio
from typing import Annotated

import typer

from miraiq.data import DataStore

from .common import CacheDir, Username, console, selection_label


def sync(
    username: Username,
    cache_dir: CacheDir = None,
    force: Annotated[
        bool, typer.Option("--force", "-f", help="Allow an empty list to replace existing entries.")
    ] = False,
    profile_only: Annotated[
        bool, typer.Option("--profile-only", help="Only update avatar and banner.")
    ] = False,
):
    """Refresh a user's list and anime metadata from AniList."""
    from miraiq.anilist.sync import SyncEngine, run_sync

    if profile_only:
        if force:
            raise ValueError("Choose either --force or --profile-only.")
        asyncio.run(SyncEngine(DataStore(cache_dir)).sync_profile(username))
        console.print(f"Updated profile artwork for {username}.")
        return

    with console.status(f"Syncing {username}…"):
        result = asyncio.run(run_sync(username, cache_dir, force=force))
    console.print(f"Synced {result.total_user_entries} entries for {username}.")
    if result.missing_ratings:
        console.print(f"Missing metadata for {len(result.missing_ratings)} ratings.")


def catalog(
    limit: Annotated[int, typer.Option("--limit", "-n", min=1)] = 2000,
    cache_dir: CacheDir = None,
    force: Annotated[bool, typer.Option("--force", "-f", hidden=True)] = False,
):
    """Refresh the shared recommendation pool from AniList."""
    from miraiq.anilist.sync import run_fetch_catalog

    with console.status(f"Fetching up to {limit} anime…"):
        result = asyncio.run(run_fetch_catalog(cache_dir, limit))
    console.print(f"Catalog updated · {result.total_cached_media} candidates")


def info(username: Username, cache_dir: CacheDir = None):
    """Show local data, rating coverage and trained models."""
    store = DataStore(cache_dir)
    data = store.get_cache_info(username)
    console.print(f"Data       {store.cache_dir}")
    console.print(f"Catalog    {data['total_cached_media']} candidates")
    if not data["exists"]:
        console.print(f"No local list. Run 'miraiq sync {username}'.")
        return
    console.print(
        f"{username}  {data['total_user_entries']} entries · {data['synced_at'] or 'no sync date'}"
    )
    for label, key in (("Avatar", "avatar_url"), ("Banner", "banner_url")):
        if data[key]:
            console.print(f"{label:<11}{data[key]}", markup=False, soft_wrap=True)
    console.print(f"Ratings    {data['matched']}/{data['rated']} matched")
    models = []
    for name in data["available_models"]:
        info = store.training_info(username, name)
        settings = info.get("settings", {})
        if choice := info.get("selection"):
            name = f"{name} → {selection_label(choice)}"
        mode = "personalized" if settings.get("personalized") else "classic"
        models.append(f"{name} ({mode})")
    console.print(f"Models     {', '.join(models) or 'none'}")
    if data["matched"] < data["rated"]:
        console.print(f"Run 'miraiq sync {username}' to refresh missing metadata.")


def clear(
    username: Username,
    cache_dir: CacheDir = None,
    confirm: Annotated[bool, typer.Option("--yes", "-y")] = False,
):
    """Remove one user's list and models. Keep the shared catalog."""
    store = DataStore(cache_dir)
    if not store.user_path(username).exists():
        console.print("No local user directory.")
        return
    if confirm or typer.confirm(f"Remove {store.user_path(username)} and its models?"):
        store.clear_user_cache(username)
        console.print(f"Removed {username}.")


def embed(
    encoder: Annotated[str, typer.Option(help="Synopsis encoder (minilm or bge).")] = "minilm",
    cache_dir: CacheDir = None,
):
    """Build shared synopsis vectors. Downloads encoder files on first use."""
    from miraiq.model.embeddings import build_index

    with console.status(f"Indexing descriptions with {encoder}…"):
        count, new = build_index(DataStore(cache_dir), encoder)
    console.print(f"{encoder} · {count} titles indexed · {new} new vectors")
