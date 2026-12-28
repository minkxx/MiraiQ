"""Recommendation engine for generating personalized anime suggestions."""

from __future__ import annotations

from pathlib import Path

from miraiq.data import DataStore
from miraiq.data.records import CachedMedia, CachedUserEntry, RecommendationResult

from .filters import RecommendationFilters as RecommendationFilters
from .similarity import adjusted_score, similar_watched
from .trainer import TasteModel


class RecommendationEngine:
    """Generates personalized anime recommendations."""

    def __init__(self, cache_manager: DataStore):
        self.cache_manager = cache_manager
        self.model: TasteModel | None = None
        self.username: str | None = None
        self.history: list[tuple[CachedUserEntry, CachedMedia]] = []
        self._media_catalog: list[CachedMedia] = []
        self._media_by_id: dict[int, CachedMedia] = {}
        self._watched_ids: set[int] = set()
        self._completed_ids: set[int] = set()
        self._planning_ids: set[int] = set()

    def load(self, username: str, model_name: str | None = None) -> None:
        """Load model and data for a user."""
        self.model = None

        # Load model
        model_data = self.cache_manager.load_model(username, model_name=model_name)
        if not model_data:
            available = self.cache_manager.list_available_models(username)
            hint = f" Available models: {available}." if available else ""
            raise ValueError(
                f"No trained model '{model_name or 'gbr'}' found for {username}. "
                f"Run 'miraiq train' first.{hint}"
            )

        entries = self.cache_manager.load_user_entries(username)
        catalog = self.cache_manager.catalog()
        self._media_catalog = catalog.recommendations()
        self._media_by_id = {m.id: m for m in catalog.for_user(entries)}
        self._watched_ids = {e.media_id for e in entries}
        self._completed_ids = {e.media_id for e in entries if e.status == "COMPLETED"}
        self._planning_ids = {e.media_id for e in entries if e.status == "PLANNING"}
        self.history = [
            (e, catalog.media[e.media_id])
            for e in entries
            if e.is_rated and e.media_id in catalog.media
        ]

        self.username = username
        self.model = TasteModel.restore(*model_data)

    def explain(self, anime_id: int):
        if self.model is None:
            raise RuntimeError("Load a model first.")
        media = self._media_by_id.get(anime_id)
        if not media:
            raise ValueError(f"Anime {anime_id} is missing from the catalog.")
        matches = similar_watched(media, self.history)
        score = adjusted_score(self.model.predict(media), matches)
        return media, score, self.model.explain_prediction(media, top_k=10), matches

    def _is_sequel_without_prequel(self, media: CachedMedia) -> bool:
        """Check if anime is a sequel whose prequel isn't in completed list."""
        for relation in media.relations:
            # Block sequels whose prequel hasn't been completed
            if relation.relation_type == "PREQUEL" and relation.id not in self._completed_ids:
                return True
        return False

    def _get_sequel_prequel_title(self, media: CachedMedia) -> str | None:
        """Get the prequel title if this is a sequel without prequel watched."""
        for relation in media.relations:
            if relation.relation_type == "PREQUEL" and relation.id not in self._completed_ids:
                return relation.title_english or relation.title_romaji
        return None

    def recommend(self, filters: RecommendationFilters | None = None) -> list[RecommendationResult]:
        """Generate recommendations based on filters."""
        if not self.model or not self.username:
            raise RuntimeError("Engine not loaded. Call load(username) first.")

        filters = filters or RecommendationFilters()

        # Filter candidate anime
        candidates = []
        for media in self._media_catalog:
            if media.id in self._watched_ids and media.id not in self._planning_ids:
                continue  # Skip already watched (but include planning list anime)
            if not filters.allows(
                media,
                is_sequel=self._is_sequel_without_prequel(media),
                planning=media.id in self._planning_ids,
            ):
                continue
            candidates.append(media)

        if not candidates:
            return []

        predicted_scores = self.model.predict_batch(candidates)
        results = []
        for media, raw in zip(candidates, predicted_scores, strict=True):
            matches = similar_watched(media, self.history)
            boosted_score = adjusted_score(raw, matches)
            community_score = media.community_score
            score_diff = boosted_score - community_score if community_score else 0.0

            is_planning = media.id in self._planning_ids
            is_sequel = self._is_sequel_without_prequel(media)
            prequel_title = self._get_sequel_prequel_title(media) if is_sequel else None

            # Get similar watched anime for explanation
            similar_to = matches[:3]

            results.append(
                RecommendationResult(
                    media=media,
                    predicted_score=round(boosted_score, 2),
                    community_score=round(community_score, 2) if community_score else None,
                    score_difference=round(score_diff, 2),
                    is_planning=is_planning,
                    is_sequel_without_prequel=is_sequel,
                    prequel_title=prequel_title,
                    similar_to=similar_to,
                )
            )

        if filters.sort_by == "predicted":
            results.sort(key=lambda r: r.predicted_score, reverse=True)
        elif filters.sort_by == "community":
            results.sort(key=lambda r: r.community_score or 0, reverse=True)
        elif filters.sort_by == "difference":
            results.sort(key=lambda r: r.score_difference, reverse=True)

        return results[: filters.limit]


def load_engine(
    username: str, cache_dir: str | Path | None = None, model_name: str | None = None
) -> RecommendationEngine:
    """Convenience function to load recommendation engine."""
    cache_manager = DataStore(cache_dir)
    engine = RecommendationEngine(cache_manager)
    engine.load(username, model_name=model_name)
    return engine
