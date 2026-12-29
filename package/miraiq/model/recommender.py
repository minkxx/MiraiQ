"""Recommendation engine for generating personalized anime suggestions."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from miraiq import DEFAULT_MODEL
from miraiq.data import DataStore
from miraiq.data.catalog import Catalog
from miraiq.data.records import CachedMedia, CachedUserEntry, RecommendationResult

from .discovery import activity_change, discover, diversify, signals, validate
from .embeddings import centered_vectors, load_index
from .filters import RecommendationFilters as RecommendationFilters
from .similarity import adjusted_score, similar_watched
from .splits import franchise_groups
from .trainer import TasteModel


class RecommendationEngine:
    """Generates personalized anime recommendations."""

    def __init__(self, cache_manager: DataStore, *, semantic: str | None = None):
        self.semantic = semantic
        self._vectors = None
        self._sources = []
        self._hidden: set[int] = set()
        self._catalog = Catalog()
        self.cache_manager = cache_manager
        self.model: TasteModel | None = None
        self.username: str | None = None
        self.history: list[tuple[CachedUserEntry, CachedMedia]] = []
        self._media_catalog: list[CachedMedia] = []
        self._media_by_id: dict[int, CachedMedia] = {}
        self._watched_ids: set[int] = set()
        self._completed_ids: set[int] = set()
        self._planning_ids: set[int] = set()

    @property
    def loaded_model(self) -> TasteModel:
        if self.model is None:
            raise RuntimeError("Load a model first.")
        return self.model

    def load(self, username: str, model_name: str | None = None) -> None:
        """Load model and data for a user."""
        self.model = None

        # Load model
        model_data = self.cache_manager.load_model(username, model_name=model_name)
        if not model_data:
            available = self.cache_manager.list_available_models(username)
            hint = f" Available models: {available}." if available else ""
            raise ValueError(
                f"No trained model '{model_name or DEFAULT_MODEL}' found for {username}. "
                f"Run 'miraiq train' first.{hint}"
            )

        entries = self.cache_manager.load_user_entries(username)
        catalog = self.cache_manager.catalog()
        self.set_history(entries, catalog, feedback=self.cache_manager.feedback(username))
        self.username = username
        self.model = TasteModel.restore(*model_data)

    def set_history(
        self,
        entries: list[CachedUserEntry],
        catalog: Catalog,
        *,
        vectors: dict[int, np.ndarray] | None = None,
        feedback: dict[int, str] | None = None,
    ) -> None:
        """Use only information available in the supplied watch history."""
        feedback = feedback or {}
        self._hidden = {i for i, action in feedback.items() if action == "hide"}
        self._sources = signals(entries, catalog.media, feedback)
        self._catalog = catalog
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

        self._vectors = None
        if self.semantic and vectors is None:
            vectors = load_index(self.cache_manager, self.semantic, catalog.media)
        if vectors is not None:
            self._vectors = centered_vectors(vectors, [m.id for _, m in self.history])

    def neighbors(self, media: CachedMedia, *, personalized: bool) -> list[dict]:
        return similar_watched(
            media, self.history, personalized=personalized, vectors=self._vectors
        )

    def diverse_order(self, items, scores, limit, strength, groups):
        return diversify(items, scores, limit, strength, groups, self._vectors)

    def activity(self, media: CachedMedia) -> float:
        return activity_change(media, self._sources, self._vectors)

    def explain(self, anime_id: int):
        if self.model is None:
            raise RuntimeError("Load a model first.")
        media = self._media_by_id.get(anime_id)
        if not media:
            raise ValueError(f"Anime {anime_id} is missing from the catalog.")
        matches = self.neighbors(media, personalized=self.model.profile is not None)
        raw = self.model.predict(media)
        base = adjusted_score(raw, matches, self.model.profile)
        score = min(10.0, max(0.0, base + self.activity(media)))
        if self.model.profile:
            scale = self.model.profile.scale
            baseline = scale.baseline(media)
            parts = [
                ("Your average", scale.mean, "base"),
                ("Community adjustment", baseline - scale.mean, "adjustment"),
                ("Learned correction", raw - baseline, "adjustment"),
                ("Similar titles", base - raw, "adjustment"),
                ("Activity and feedback", score - base, "adjustment"),
            ]
        else:
            parts = self.model.explain_prediction(media, top_k=10)
        return media, score, parts, matches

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

    def candidates(self, filters: RecommendationFilters) -> list[CachedMedia]:
        # Filter candidate anime
        candidates = []
        pool = self._media_catalog
        if filters.mode == "planning":
            pool = [m for m in self._media_by_id.values() if m.id in self._planning_ids]
        for media in pool:
            if media.is_adult or media.id in self._hidden or media.id == filters.similar_to:
                continue
            if media.id in self._watched_ids and media.id not in self._planning_ids:
                continue  # Skip already watched (but include planning list anime)
            if not filters.allows(
                media,
                is_sequel=self._is_sequel_without_prequel(media),
                planning=media.id in self._planning_ids and filters.mode != "planning",
            ):
                continue
            candidates.append(media)

        return candidates

    def recommend(self, filters: RecommendationFilters | None = None) -> list[RecommendationResult]:
        """Generate recommendations based on filters."""
        if not self.model or not self.username:
            raise RuntimeError("Engine not loaded. Call load(username) first.")

        filters = filters or RecommendationFilters()

        validate(
            filters.mode,
            filters.similar_to,
            filters.diversity,
            filters.sort_by,
            filters.include_planning or filters.mode == "planning",
        )
        anchor = (
            self._catalog.media.get(filters.similar_to) if filters.similar_to is not None else None
        )
        if filters.mode == "similar" and anchor is None:
            raise ValueError("Reference anime is missing from the catalog.")
        candidates = self.candidates(filters)
        if not candidates:
            return []

        predicted_scores = self.model.predict_batch(candidates)
        results = []
        for media, raw in zip(candidates, predicted_scores, strict=True):
            matches = self.neighbors(media, personalized=self.model.profile is not None)
            base = adjusted_score(raw, matches, self.model.profile)
            boosted_score = min(10.0, max(0.0, base + self.activity(media)))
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
                    activity_adjustment=round(boosted_score - base, 4),
                    rating_estimate=round(raw, 2),
                    rating_interval=self.model.interval(raw),
                    community_score=round(community_score, 2) if community_score else None,
                    score_difference=round(score_diff, 2),
                    is_planning=is_planning,
                    is_sequel_without_prequel=is_sequel,
                    prequel_title=prequel_title,
                    similar_to=similar_to,
                )
            )

        if filters.sort_by == "predicted":
            groups = franchise_groups(self._catalog.media) if filters.diversity else {}
            results = discover(results, filters, anchor, groups, self._vectors)
        elif filters.sort_by == "community":
            results.sort(key=lambda r: r.community_score or 0, reverse=True)
        elif filters.sort_by == "difference":
            results.sort(key=lambda r: r.score_difference, reverse=True)

        top = results[: filters.limit]
        for rank, result in enumerate(top, 1):
            result.rank = rank
            if self.model.profile:
                result.taste_matches = self.model.profile.matches(result.media)
        return top


def load_engine(
    username: str,
    cache_dir: str | Path | None = None,
    model_name: str | None = None,
    *,
    semantic: str | None = None,
) -> RecommendationEngine:
    """Convenience function to load recommendation engine."""
    cache_manager = DataStore(cache_dir)
    engine = RecommendationEngine(cache_manager, semantic=semantic)
    engine.load(username, model_name=model_name)
    return engine
