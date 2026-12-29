from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.pipeline import Pipeline

from miraiq import DEFAULT_MODEL
from miraiq.data.records import CachedMedia, CachedUserEntry, TasteDriver
from miraiq.data.store import DataStore

from .calibration import calibrate, estimate
from .ensemble import AdaptiveEnsemble, selected_factory
from .features import AnimeFeatures, FeatureExtractor
from .insights import _final_estimator, explain, feature_importances, taste_drivers
from .profile import PreferenceProfile
from .regressors import REGRESSORS as REGRESSORS
from .regressors import fit_pipeline, validate_model
from .samples import Samples, build_samples, training_signature
from .selection import select_model
from .splits import split_history


@dataclass
class FittedTaste:
    pipeline: Pipeline
    profile: PreferenceProfile | None
    settings: dict
    residual_std: float
    calibration: list[dict] | None = None


class TasteModel:
    """Personalized anime rating prediction model."""

    def __init__(
        self,
        tag_threshold: int = 50,
        min_studio_count: int = 3,
        include_format: bool = False,
        include_source: bool = False,
        include_metadata: bool = True,
        regressor_factory: Callable[[], RegressorMixin | Pipeline] | None = None,
        personalized: bool = True,
    ):
        self.profile: PreferenceProfile | None = None
        self.feature_settings = {
            "personalized": personalized,
            "tag_threshold": tag_threshold,
            "min_studio_count": min_studio_count,
            "include_format": include_format,
            "include_source": include_source,
            "include_metadata": include_metadata,
        }
        self.feature_extractor = FeatureExtractor(**self.feature_settings)
        self._regressor_factory = regressor_factory
        self.pipeline: Pipeline | None = None
        self._is_trained = False
        self._residual_std = 1.0
        self.calibration: list[dict] = []
        self._weights: np.ndarray | None = None

    @classmethod
    def restore(cls, pipeline: Pipeline | FittedTaste, feature_names: list[str]) -> TasteModel:
        if isinstance(pipeline, FittedTaste):
            model = cls(**pipeline.settings)
            model.profile = pipeline.profile
            model._residual_std = pipeline.residual_std
            model.pipeline = pipeline.pipeline
            if model.profile is not None:
                count = len(PreferenceProfile.NAMES)
                if feature_names[-count:] != list(PreferenceProfile.NAMES):
                    raise ValueError("Incompatible profile features. Retrain this model.")
                feature_names = feature_names[:-count]
        else:
            model = cls(personalized=False)
            model.pipeline = pipeline
        model.feature_extractor = FeatureExtractor.from_names(
            feature_names, **model.feature_settings
        )
        # Older artifacts attached calibration directly to the sklearn pipeline.
        saved = pipeline.calibration if isinstance(pipeline, FittedTaste) else None
        model.calibration = (
            saved if saved is not None else getattr(model.pipeline, "rating_calibration_", [])
        )
        model._is_trained = True
        return model

    def feature_names(self) -> list[str]:
        names = self.feature_extractor.get_feature_names()
        if self.profile:
            names.extend(self.profile.NAMES)
        return names

    @property
    def fitted_pipeline(self) -> Pipeline:
        if self.pipeline is None:
            raise RuntimeError("Train the model first.")
        return self.pipeline

    def artifact(self) -> FittedTaste:
        return FittedTaste(
            self.fitted_pipeline,
            self.profile,
            self.feature_settings,
            self._residual_std,
            self.calibration,
        )

    def fit_samples(self, samples: Samples, regressor: RegressorMixin | Pipeline) -> None:
        self.profile = samples.profile
        X, y, weights = samples.vectors, samples.scores, samples.weights
        self.calibration = []
        self.pipeline = fit_pipeline(regressor, X, y, weights)
        self._is_trained = True

        self._weights = None

    def train(
        self,
        user_entries: list[CachedUserEntry],
        media_catalog: list[CachedMedia],
        min_ratings: int = 5,
        *,
        diagnostics: bool = True,
        validation_rmse: float | None = None,
    ) -> dict[str, Any]:
        """
        Train the model on user's rated anime.

        Args:
            user_entries: User's anime list entries
            media_catalog: Full anime catalog with features
            min_ratings: Minimum rated entries required

        Returns:
            Training metrics and diagnostics
        """
        samples = build_samples(user_entries, media_catalog, self.feature_extractor, min_ratings)
        factory = self._regressor_factory
        selection = None
        if factory is None:
            selection = select_model(user_entries, media_catalog, self.feature_settings)
            winner = selection["winner"]
            factory = selected_factory(selection)
            validation_rmse = selection.get("ensemble_rmse", selection["rmse"].get(winner))
        self.fit_samples(samples, factory())
        X, y = samples.vectors, samples.scores
        if selection:
            self.calibration = selection.get("calibration", [])
        if not diagnostics:
            return {}
        y_pred = self.fitted_pipeline.predict(X)
        if not isinstance(y_pred, np.ndarray):
            raise ValueError("Expected a dense vector of model predictions.")
        cv_rmse = validation_rmse if validation_rmse is not None else float("nan")
        if samples.rated >= 10 and validation_rmse is None:
            # Refit the vocabulary and sample weights on each fold, including unrated drops
            # only in training. Score only explicit ratings.
            by_id = {m.id: m for m in media_catalog}
            actual, predictions = [], []
            for fold in split_history([e for e in user_entries if e.media_id in by_id]):
                other = TasteModel(
                    **self.feature_settings, regressor_factory=self._regressor_factory
                )
                other.train(fold.history, media_catalog, min_ratings=1, diagnostics=False)
                predicted = other.predict_batch([by_id[e.media_id] for e in fold.test])
                predictions.extend(predicted)
                actual.extend(e.score for e in fold.test)
            self.calibration = calibrate(actual, predictions)
            cv_rmse = float(np.sqrt(np.mean(np.square(np.subtract(predictions, actual)))))

        residuals = (y - y_pred) * (self.profile.scale.spread if self.profile else 1.0)
        train_rmse = np.sqrt(np.mean(residuals**2))

        reg_model = _final_estimator(self.fitted_pipeline)
        self._weights = feature_importances(reg_model, X, y, len(self.feature_names()))

        # Training residuals are diagnostics only.
        self._residual_std = float(np.std(residuals))

        return {
            **({"selection": selection} if selection else {}),
            "n_samples": len(X),
            "n_rated": samples.rated,
            "n_missing": sum(e.is_rated for e in user_entries) - samples.rated,
            "n_dropped": samples.dropped,
            "n_features": len(self.feature_names()),
            "train_rmse": float(train_rmse),
            "cv_rmse": float(cv_rmse),
            "feature_weights": self._weights,
            "residual_std": self._residual_std,
        }

    def get_feature_vector(self, features: AnimeFeatures) -> np.ndarray:
        return self.feature_extractor.get_feature_vector(features)

    def predict(self, media: CachedMedia) -> float:
        """Predict personal rating for an anime."""
        return self.predict_with_confidence(media)[0]

    def vector_for(self, item: CachedMedia) -> np.ndarray:
        base = self.get_feature_vector(self.feature_extractor.transform(item))
        if self.profile:
            return np.concatenate((base, np.asarray(self.profile.vector(item), dtype=np.float32)))
        return base

    def interval(self, score: float) -> dict | None:
        return estimate(self.calibration, score)

    def predict_with_confidence(self, media: CachedMedia) -> tuple[float, float | None]:
        """Return rating and empirical fraction within one rating point."""
        return self.predict_batch_with_confidence([media])[0]

    def components(self, media: CachedMedia) -> list[tuple[str, float, float]]:
        """Report member weight and rating before blending and clipping."""
        estimator = _final_estimator(self.fitted_pipeline)
        if not isinstance(estimator, AdaptiveEnsemble):
            return []
        vector = self.vector_for(media)[None, :]
        parts = []
        for name, member in estimator.members_.items():
            score = float(member.predict(vector)[0])
            if self.profile:
                score = self.profile.scale.restore(score, media)
            parts.append((name, estimator.weights[name], score))
        return parts

    def predict_batch(self, media_list: list[CachedMedia]) -> list[float]:
        return np.clip(self.raw_predictions(media_list), 0, 10).tolist()

    def raw_predictions(self, media_list: list[CachedMedia]) -> np.ndarray:
        if not self._is_trained or self.pipeline is None:
            raise RuntimeError("Model not trained. Call train() first.")
        if not media_list:
            return np.empty(0)
        X = np.asarray([self.vector_for(item) for item in media_list], dtype=np.float32)
        predictions = self.pipeline.predict(X)
        if self.profile:
            predictions = [
                self.profile.scale.restore(value, item)
                for value, item in zip(predictions, media_list, strict=True)
            ]
        return np.asarray(predictions, dtype=float)

    def predict_batch_with_confidence(
        self, media_list: list[CachedMedia]
    ) -> list[tuple[float, float | None]]:
        """Predict ratings with confidence for multiple anime."""
        if not self._is_trained or self.pipeline is None:
            raise RuntimeError("Model not trained. Call train() first.")

        return [
            (score, (self.interval(score) or {}).get("within_one"))
            for score in self.predict_batch(media_list)
        ]

    def get_taste_drivers(self, top_k: int = 20) -> list[TasteDriver]:
        """Extract top positive and negative taste drivers."""
        if not self._is_trained or self.pipeline is None:
            return []

        feature_names = self.feature_names()

        reg_model = _final_estimator(self.fitted_pipeline)

        if self._weights is None:
            self._weights = feature_importances(reg_model, None, None, len(feature_names))
        return taste_drivers(feature_names, self._weights, top_k)

    def explain_prediction(
        self, media: CachedMedia, top_k: int = 5
    ) -> list[tuple[str, float, str]]:
        """Explain why an anime got its predicted score."""
        if not self._is_trained or self.pipeline is None:
            return []

        features = self.feature_extractor.transform(media)
        feature_vector = self.vector_for(media)
        feature_names = self.feature_names()

        reg_model = _final_estimator(self.fitted_pipeline)

        return explain(features, feature_vector, feature_names, reg_model, top_k)


def train_model(
    username: str,
    cache_manager: DataStore,
    min_ratings: int = 5,
    tag_threshold: int = 50,
    min_studio_count: int = 3,
    include_format: bool = False,
    include_source: bool = False,
    include_metadata: bool = True,
    regressor_factory: Callable[[], RegressorMixin | Pipeline] | None = None,
    model_name: str | None = None,
    personalized: bool = True,
) -> tuple[TasteModel, dict[str, Any]]:
    """Train a taste model for a user from cached data."""
    user_entries = cache_manager.load_user_entries(username)
    media_catalog = cache_manager.training_media(user_entries)

    if not user_entries:
        raise ValueError(f"No user entries found for {username}. Run sync first.")
    if not media_catalog:
        raise ValueError(f"No matching anime for {username}. Run 'miraiq sync {username}' first.")

    settings = {
        "tag_threshold": tag_threshold,
        "min_studio_count": min_studio_count,
        "include_format": include_format,
        "include_source": include_source,
        "include_metadata": include_metadata,
        "personalized": personalized,
    }
    if model_name is None:
        # Keep explicitly supplied factories in their historical slot.
        model_name = DEFAULT_MODEL if regressor_factory is None else "gbr"
    if regressor_factory is None:
        validate_model(model_name)
        if model_name != "auto":
            regressor_factory = REGRESSORS[model_name]
    elif model_name == "auto":
        raise ValueError("Automatic selection cannot use a fixed regressor.")
    model = TasteModel(**settings, regressor_factory=regressor_factory)
    metrics = model.train(user_entries, media_catalog, min_ratings=min_ratings)
    selection = metrics.get("selection")

    cache_manager.save_model(
        username,
        model.artifact(),
        model.feature_names(),
        model_name=model_name,
        training={
            **({"selection": selection} if selection else {}),
            "signature": training_signature(
                user_entries, {m.id: m for m in media_catalog}, personalized=personalized
            ),
            "settings": {**model.feature_settings, "min_ratings": min_ratings},
        },
    )
    taste_drivers = model.get_taste_drivers(top_k=50)
    cache_manager.save_taste_drivers(username, taste_drivers, model_name=model_name)

    return model, metrics
