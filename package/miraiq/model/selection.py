"""Select a regressor from the user's matched training history only."""

from __future__ import annotations

import numpy as np
from threadpoolctl import threadpool_limits

from miraiq.data.records import CachedMedia, CachedUserEntry

from .calibration import MIN_SAMPLES, calibrate
from .ensemble import choose_blend
from .regressors import REGRESSORS
from .samples import build_samples
from .splits import split_history

STRATEGY_VERSION = 3


def needs_selection(choice: dict) -> bool:
    if not choice.get("folds"):
        return choice.get("winner") != "ridge"
    return (
        choice.get("strategy") != STRATEGY_VERSION
        or set(choice.get("rmse", {})) != set(REGRESSORS)
        or choice.get("winner") not in {*REGRESSORS, "ensemble"}
    )


def select_model(entries: list[CachedUserEntry], media: list[CachedMedia], settings: dict) -> dict:
    from .trainer import TasteModel

    by_id = {item.id: item for item in media}
    matched = {e.media_id: e for e in entries if e.media_id in by_id}
    rated = sum(e.is_rated for e in matched.values())
    if rated < 10:
        return {"winner": "ridge", "folds": 0, "rmse": {}}

    folds = split_history(list(matched.values()))
    rows, targets, fold_ids = [], [], []
    # Share the vocabulary and cross-fitted preferences across candidates within a fold.
    with threadpool_limits(limits=2):
        for index, fold in enumerate(folds):
            model = TasteModel(**settings)
            samples = build_samples(fold.history, media, model.feature_extractor, 1)
            test = [by_id[e.media_id] for e in fold.test]
            actual = np.array([e.score for e in fold.test])
            columns = []
            for name, factory in REGRESSORS.items():
                model.fit_samples(samples, factory())
                predicted = model.raw_predictions(test)
                if not np.isfinite(predicted).all():
                    raise ValueError(f"Invalid validation predictions from {name}.")
                columns.append(predicted)
            rows.append(np.column_stack(columns))
            targets.extend(actual)
            fold_ids.extend([index] * len(test))
    predictions = np.vstack(rows)
    truth = np.asarray(targets)
    errors = np.sqrt(np.mean((np.clip(predictions, 0, 10) - truth[:, None]) ** 2, axis=0))
    scores = dict(zip(REGRESSORS, errors.tolist(), strict=True))
    best = min(scores, key=scores.__getitem__)
    blend = choose_blend(list(REGRESSORS), predictions, truth, np.asarray(fold_ids), scores[best])
    # Cross-fit the selection step too. No row chooses its own model or weights.
    held = np.empty(rated)
    ids = np.asarray(fold_ids)
    if rated >= MIN_SAMPLES:
        for fold in np.unique(ids):
            test = ids == fold
            train = ~test
            pool = predictions[train]
            mse = np.mean((np.clip(pool, 0, 10) - truth[train, None]) ** 2, axis=0)
            single = int(np.argmin(mse))
            local = choose_blend(
                list(REGRESSORS), pool, truth[train], ids[train], float(np.sqrt(mse[single]))
            )
            if local:
                weights = [local["weights"].get(name, 0) for name in REGRESSORS]
                held[test] = predictions[test] @ weights
            else:
                held[test] = predictions[test, single]
    bands = calibrate(truth, np.clip(held, 0, 10)) if rated >= MIN_SAMPLES else []
    return {
        "winner": best,
        "folds": len(folds),
        "rmse": scores,
        "strategy": STRATEGY_VERSION,
        "calibration": bands,
        **blend,
    }
