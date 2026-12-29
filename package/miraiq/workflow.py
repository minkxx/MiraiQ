"""First-run orchestration shared by callers that want automatic setup."""

from __future__ import annotations

import warnings

import httpx

from . import DEFAULT_MODEL
from .anilist.client import AniListError
from .anilist.sync import SyncEngine
from .data import DataStore
from .model.recommender import RecommendationEngine
from .model.regressors import validate_model
from .model.samples import training_signature
from .model.selection import needs_selection
from .model.trainer import train_model


async def prepare(
    store: DataStore,
    username: str,
    model: str = DEFAULT_MODEL,
    *,
    refresh: bool = False,
    semantic: str | None = None,
) -> RecommendationEngine:
    """Repair legacy caches once and reuse deliberately limited catalogs."""
    validate_model(model)
    sync = SyncEngine(store)
    entries = store.load_user_entries(username)
    catalog = store.catalog()
    previous = store.load_metadata(username)
    missing = catalog.missing_ratings(entries)
    repair = missing.difference(previous.missing_ratings if previous else ())
    synced = False
    if refresh or not store.cache_exists(username) or repair:
        try:
            await sync.sync_user(username)
        except (httpx.HTTPError, AniListError, ValueError) as exc:
            if refresh or not entries:
                raise
            warnings.warn(f"Using cached ratings. Could not repair metadata: {exc}", stacklevel=2)
        else:
            entries = store.load_user_entries(username)
            catalog = store.catalog()
            synced = True

    info = store.training_info(username, model)
    settings = info.get("settings", {})
    minimum = settings.get("min_ratings", 5)
    ratings = sum(e.is_rated for e in entries)
    if ratings < minimum and (synced or not store.model_exists(username, model)):
        raise ValueError(f"Need {minimum} ratings to get started. Found {ratings}.")
    if catalog.needs_expansion(sync.TARGET_CATALOG_SIZE):
        try:
            await sync.fetch_catalog()
            catalog = store.catalog()
        except (httpx.HTTPError, AniListError, ValueError) as exc:
            if not catalog.candidates:
                raise
            warnings.warn(
                f"Using existing candidates. Could not expand catalog: {exc}", stacklevel=2
            )
    signature = training_signature(
        entries, catalog.media, personalized=settings.get("personalized", False)
    )
    # A legacy pipeline has no reproducible training settings. Keep it until an explicit
    # refresh or a history repair, rather than silently replacing a customized model.
    stale = info.get("signature") != signature if info else synced
    if model == "auto":
        stale |= needs_selection(info.get("selection", {}))
    if refresh or stale or not store.model_exists(username, model):
        train_model(username, store, model_name=model, **settings)
    engine = RecommendationEngine(store, semantic=semantic)
    engine.load(username, model)
    return engine
