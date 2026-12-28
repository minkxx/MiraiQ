"""Manage the shared catalog and individual users."""

from __future__ import annotations

import asyncio
from typing import Annotated

import typer

from miraiq.data import DataStore

from .common import CacheDir, Username, console


def sync(
    username: Username,
    cache_dir: CacheDir = None,
    force: Annotated[bool, typer.Option("--force", "-f", hidden=True)] = False,
):
    """Refresh a user's list and anime metadata from AniList."""
    from miraiq.anilist.sync import run_sync

    with console.status(f"Syncing {username}…"):
        result = asyncio.run(run_sync(username, cache_dir, force=True))
    console.print(f"Synced {result.total_user_entries} entries for {username}.")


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
    console.print(f"Ratings    {data['matched']}/{data['rated']} matched")
    console.print(f"Models     {', '.join(data['available_models']) or 'none'}")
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
