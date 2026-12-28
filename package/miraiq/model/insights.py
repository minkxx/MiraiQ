from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from miraiq.data.records import TasteDriver

from .features import AnimeFeatures


def _final_estimator(pipeline: Pipeline) -> Any:
    """Resolve the actual estimator from a pipeline.

    Unwraps nested pipelines (e.g. ridge wrapped in a scaler pipeline) and
    accepts the old "gbr"/"ridge" step names for compatibility with saved models.
    Falls back to the final pipeline step if none of the known names match.
    """
    model = (
        pipeline.named_steps.get("reg")
        or pipeline.named_steps.get("gbr")
        or pipeline.named_steps.get("ridge")
    )
    if model is None and pipeline.steps:
        model = pipeline.steps[-1][1]
    if isinstance(model, Pipeline):
        model = model.steps[-1][1]
    return model


def feature_importances(
    reg_model: Any, X: np.ndarray | None, y: np.ndarray | None, n_features: int
) -> np.ndarray:
    if hasattr(reg_model, "feature_importances_"):
        return np.asarray(reg_model.feature_importances_, dtype=float)
    if hasattr(reg_model, "coef_"):
        return np.abs(np.asarray(reg_model.coef_, dtype=float)).ravel()
    if X is not None and y is not None:
        result = permutation_importance(
            reg_model,
            X,
            y,
            n_repeats=5,
            random_state=42,
        )
        importances = getattr(result, "importances_mean", None)
        if importances is None:
            importances = np.zeros(n_features, dtype=float)
        return np.abs(np.asarray(importances, dtype=float))
    return np.zeros(n_features, dtype=float)


def taste_drivers(feature_names: list[str], weights: np.ndarray, top_k: int) -> list[TasteDriver]:
    drivers = []
    for name, weight in zip(feature_names, weights, strict=False):
        if abs(weight) < 0.01:  # Skip negligible weights
            continue

        feature_type = "metadata"
        description = name

        if name.startswith("genre_"):
            feature_type = "genre"
            description = f"Genre: {name[6:]}"
        elif name.startswith("tag_"):
            feature_type = "tag"
            description = f"Tag: {name[4:]}"
        elif name.startswith("studio_"):
            feature_type = "studio"
            description = f"Studio: {name[7:]}"
        elif name.startswith("format_"):
            feature_type = "format"
            description = f"Format: {name[7:]}"
        elif name in ("season_year", "episodes", "duration", "popularity", "community_score"):
            feature_type = "metadata"
            description = f"Metadata: {name}"
        elif name.startswith("source_"):
            feature_type = "metadata"
            description = f"Source: {name[7:]}"

        drivers.append(
            TasteDriver(
                feature=name,
                weight=float(weight),
                feature_type=feature_type,
                description=description,
                is_positive=bool(weight > 0),
            )
        )

    drivers.sort(key=lambda d: d.abs_weight, reverse=True)
    return drivers[:top_k]


def explain(
    features: AnimeFeatures,
    feature_vector: np.ndarray,
    feature_names: list[str],
    reg_model: Any,
    top_k: int,
) -> list[tuple[str, float, str]]:
    if hasattr(reg_model, "feature_importances_"):
        weights = reg_model.feature_importances_
    elif hasattr(reg_model, "coef_"):
        weights = reg_model.coef_
    else:
        weights = np.zeros(len(feature_names))

    contributions = []
    for i, (name, value) in enumerate(zip(feature_names, feature_vector, strict=False)):
        if value == 0:
            continue
        contribution = value * weights[i]
        if abs(contribution) < 0.01:
            continue

        if name.startswith("genre_"):
            desc = f"Genre: {name[6:]}"
        elif name.startswith("tag_"):
            desc = f"Tag: {name[4:]} (relevance: {int(features.tag_ranks.get(name[4:], 0))}%)"
        elif name.startswith("studio_"):
            desc = f"Studio: {name[7:]}"
        elif name.startswith("format_"):
            desc = f"Format: {name[7:]}"
        elif name == "season_year":
            desc = f"Year: {features.season_year}"
        elif name == "episodes":
            desc = f"Episodes: {features.episodes}"
        elif name == "duration":
            desc = f"Duration: {features.duration}min"
        elif name.startswith("source_"):
            desc = f"Source: {name[7:]}"
        elif name == "popularity":
            desc = f"Popularity: {features.popularity}"
        elif name == "community_score" and features.community_score is not None:
            desc = f"Community Score: {features.community_score:.1f}"
        else:
            desc = name

        contributions.append(
            (desc, float(contribution), "positive" if contribution > 0 else "negative")
        )

    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return contributions[:top_k]
