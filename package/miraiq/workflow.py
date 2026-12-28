"""First-run orchestration shared by callers that want automatic setup."""

from __future__ import annotations

from .anilist.sync import SyncEngine
from .data import DataStore
from .model.recommender import RecommendationEngine
from .model.regressors import REGRESSORS
from .model.trainer import train_model


async def prepare(
    store: DataStore, username: str, model: str = "gbr", *, refresh: bool = False
) -> RecommendationEngine:
    """Fetch only missing inputs. A refresh replaces the selected user's model."""
    if model not in REGRESSORS:
        raise ValueError(f"Choose a model from {', '.join(REGRESSORS)}.")
    sync = SyncEngine(store)
    needs_sync = refresh or not store.cache_exists(username)
    if needs_sync:
        await sync.sync_user(username, force=True)
    needs_training = needs_sync or not store.model_exists(username, model)
    if needs_training:
        ratings = sum(e.is_rated for e in store.load_user_entries(username))
        if ratings < 5:
            raise ValueError(f"Need 5 ratings to get started. Found {ratings}.")
    if not store.catalog().candidates:
        await sync.fetch_catalog()
    if needs_training:
        train_model(username, store, model_name=model)
    engine = RecommendationEngine(store)
    engine.load(username, model)
    return engine
