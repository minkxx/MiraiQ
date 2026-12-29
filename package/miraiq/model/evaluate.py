"""Offline comparison using identical histories and candidate pools for all methods."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import orjson

from miraiq.data import DataStore
from miraiq.data.records import CachedMedia

from .calibration import check_ranges
from .discovery import resemblance
from .embeddings import load_index
from .ensemble import selected_factory
from .filters import RecommendationFilters
from .metrics import score_fold
from .recommender import RecommendationEngine
from .regressors import REGRESSORS, validate_model
from .report import EvaluationReport
from .report import format_report as format_report
from .selection import select_model
from .similarity import adjusted_score
from .splits import franchise_groups, split_history
from .trainer import TasteModel


def rank(candidates: list[CachedMedia], scores: list[float]) -> list[int]:
    # Stable ties preserve the same catalog order used by recommend().
    return [m.id for m, _ in sorted(zip(candidates, scores, strict=True), key=lambda p: -p[1])]


def evaluate(
    username: str,
    cache_manager: DataStore,
    *,
    test_size: float = 0.2,
    n_splits: int = 5,
    temporal: bool = False,
    franchise: bool = False,
    models: list[str] | None = None,
    random_state: int = 42,
    personalized: bool = True,
    semantic: str | None = None,
    diversity: float = 0.0,
) -> EvaluationReport:
    if not 0 <= diversity <= 1:
        raise ValueError("Diversity must be between 0 and 1.")
    names = list(dict.fromkeys(models or REGRESSORS))
    for name in names:
        validate_model(name)
    entries = cache_manager.load_user_entries(username)
    catalog = cache_manager.catalog()
    matched = [e for e in entries if e.media_id in catalog.media]
    groups = franchise_groups(catalog.media) if franchise else None
    folds = split_history(
        matched,
        temporal=temporal,
        groups=groups,
        test_size=test_size,
        n_splits=n_splits,
        random_state=random_state,
    )
    rated = sum(e.is_rated for e in matched)
    used = len(folds[0].history) + len(folds[0].test) if temporal else rated
    report = EvaluationReport(
        username,
        used,
        sum(e.is_negative_signal for e in matched),
        len(catalog.candidates),
        "temporal" if temporal else "franchise" if franchise else "random",
        missing=len(catalog.missing_ratings(entries)),
        undated=rated - used,
        personalized=personalized,
        semantic=semantic,
        diversity=diversity,
    )
    # Include actual pool order and assignments, since both affect ranking and tie breaks.
    inputs = sha256()

    def record(data: object) -> None:
        inputs.update(orjson.dumps(data, option=orjson.OPT_SORT_KEYS | orjson.OPT_APPEND_NEWLINE))

    # Preserve fingerprints for older caches without activity fields.
    record(
        [
            e.model_dump(exclude={k for k in ("repeat", "favourite") if not getattr(e, k)})
            for e in entries
        ]
    )
    record(catalog.candidates)
    for m in sorted(catalog.for_user(entries), key=lambda x: x.id):
        record(m.model_dump(exclude={"trending"} if m.trending is None else set()))
    vectors = (
        load_index(cache_manager, semantic, catalog.media, require_complete=True)
        if semantic
        else None
    )
    engine = RecommendationEngine(cache_manager)
    families = groups or franchise_groups(catalog.media)
    for index, fold in enumerate(folds):
        train = [e for e in fold.history if e.is_rated or e.is_negative_signal]
        training_media = [catalog.media[e.media_id] for e in train]
        test_media = [catalog.media[e.media_id] for e in fold.test]
        actual = np.array([e.score for e in fold.test])
        mean = float(np.mean([e.score for e in train if e.score is not None and e.score > 0]))
        engine.set_history(fold.history, catalog, vectors=vectors)
        candidates = engine.candidates(RecommendationFilters(include_planning=True))
        eligible = {m.id for m in candidates}
        liked = {
            e.media_id
            for e in fold.test
            if e.media_id in eligible
            and not e.is_negative_signal
            and e.score is not None
            and e.score >= 7
            and e.score > mean
        }
        record(
            [
                [e.media_id for e in fold.history],
                [m.id for m in test_media],
                [m.id for m in candidates],
                sorted(liked),
            ]
        )

        def community(m: CachedMedia, fallback: float = mean) -> float:
            return fallback if m.community_score is None else m.community_score

        report.baselines.extend(
            [
                score_fold("mean", index, len(train), actual, [mean] * len(actual), [], liked),
                score_fold(
                    "community",
                    index,
                    len(train),
                    actual,
                    [community(m) for m in test_media],
                    rank(candidates, [community(m) for m in candidates]),
                    liked,
                ),
                score_fold(
                    "popularity",
                    index,
                    len(train),
                    actual,
                    None,
                    rank(candidates, [m.popularity or 0 for m in candidates]),
                    liked,
                ),
            ]
        )
        matches = (
            [engine.neighbors(m, personalized=personalized) for m in candidates] if liked else []
        )
        activity = [engine.activity(m) for m in candidates] if liked else []
        for name in names:
            choice = None
            if name == "auto":
                # Inner folds must never see this outer fold's test ratings.
                choice = select_model(train, training_media, {"personalized": personalized})
                factory = selected_factory(choice)
                report.selections.append(choice)
            else:
                factory = REGRESSORS[name]
            model = TasteModel(regressor_factory=factory, personalized=personalized)
            model.train(train, training_media, min_ratings=1, diagnostics=False)
            ranked = []
            if liked:
                predictions = model.predict_batch(candidates)
                scores = [
                    round(
                        min(10.0, max(0.0, adjusted_score(raw, neighbors, model.profile) + delta)),
                        2,
                    )
                    for raw, neighbors, delta in zip(predictions, matches, activity, strict=True)
                ]
                order = engine.diverse_order(candidates, scores, 50, diversity, families)
                ranked = [candidates[i].id for i in order]
                if len(ranked) > 1:
                    distances = [
                        1 - resemblance(catalog.media[a], catalog.media[b])
                        for i, a in enumerate(ranked[:10])
                        for b in ranked[:i]
                    ]
                    report.variety.setdefault(name, []).append(float(np.mean(distances)))
            test_predictions = model.predict_batch(test_media)
            if choice is not None:
                check_ranges(
                    report.calibration, choice.get("calibration", []), actual, test_predictions
                )
            report.fold_scores.append(
                score_fold(name, index, len(train), actual, test_predictions, ranked, liked)
            )
    report.protocol = {
        "version": 1,
        "split": report.split,
        "folds": len(folds),
        "seed": None if temporal else random_state,
        "test_size": test_size if temporal else None,
        "inputs": inputs.hexdigest(),
    }
    return report
