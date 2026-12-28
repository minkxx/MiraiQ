from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline

from miraiq.data.records import CachedMedia, CachedUserEntry, TasteDriver
from miraiq.data.store import DataStore

from .features import AnimeFeatures, FeatureExtractor
from .insights import _final_estimator, explain, feature_importances, taste_drivers
from .regressors import REGRESSORS as REGRESSORS
from .regressors import _default_regressor
from .samples import build_samples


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
    ):
        self.feature_extractor = FeatureExtractor(
            tag_threshold=tag_threshold,
            min_studio_count=min_studio_count,
            include_format=include_format,
            include_source=include_source,
            include_metadata=include_metadata,
        )
        self._regressor_factory = regressor_factory or _default_regressor
        self.pipeline: Pipeline | None = None
        self._is_trained = False
        self._residual_std = 1.0
        self._weights: np.ndarray | None = None

    @classmethod
    def restore(cls, pipeline: Pipeline, feature_names: list[str]) -> TasteModel:
        model = cls()
        model.pipeline = pipeline
        model.feature_extractor = FeatureExtractor.from_names(feature_names)
        model._is_trained = True
        return model

    def train(
        self,
        user_entries: list[CachedUserEntry],
        media_catalog: list[CachedMedia],
        min_ratings: int = 5,
        *,
        diagnostics: bool = True,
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
        X, y, weights = samples.vectors, samples.scores, samples.weights
        regressor = self._regressor_factory()
        if isinstance(regressor, Pipeline):
            # e.g. ridge with an internal StandardScaler: target the last step.
            self.pipeline = regressor
            step_name = list(regressor.named_steps.keys())[-1]
        else:
            self.pipeline = Pipeline([("reg", regressor)])
            step_name = "reg"
        fit_params: dict[str, Any] = {}
        if not np.allclose(weights, 1.0):
            fit_params[f"{step_name}__sample_weight"] = weights
        self.pipeline.fit(X, y, **fit_params)

        self._is_trained = True

        self._weights = None
        if not diagnostics:
            return {}
        y_pred = self.pipeline.predict(X)
        n_splits = min(5, len(X))
        if n_splits >= 3 and len(X) >= 10:
            cv_scores = cross_val_score(
                self.pipeline,
                X,
                y,
                cv=KFold(n_splits=n_splits, shuffle=True, random_state=42),
                scoring="neg_mean_squared_error",
            )
            cv_rmse = float(np.sqrt(-cv_scores.mean()))
        else:
            cv_rmse = float("nan")

        train_rmse = np.sqrt(np.mean((y - y_pred) ** 2))

        reg_model = _final_estimator(self.pipeline)
        self._weights = feature_importances(reg_model, X, y, self.feature_extractor.n_features)

        # Calibration: compute prediction intervals
        residuals = y - y_pred
        self._residual_std = float(np.std(residuals))

        return {
            "n_samples": len(X),
            "n_rated": samples.rated,
            "n_dropped": samples.dropped,
            "n_features": len(self.feature_extractor.get_feature_names()),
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

    def predict_with_confidence(self, media: CachedMedia) -> tuple[float, float]:
        """
        Predict rating with confidence interval.

        Returns:
            (prediction, confidence_half_width) where confidence_half_width
            is approximately 1 std of residuals (68% confidence interval)
        """
        if not self._is_trained or self.pipeline is None:
            raise RuntimeError("Model not trained. Call train() first.")

        features = self.feature_extractor.transform(media)
        feature_vector = self.get_feature_vector(features).reshape(1, -1)
        prediction = self.pipeline.predict(feature_vector)[0]
        # Clamp to the 0-10 rating scale; raw out-of-range values are not real ratings.
        prediction = float(np.clip(prediction, 0.0, 10.0))

        return prediction, self._residual_std

    def predict_batch(self, media_list: list[CachedMedia]) -> list[float]:
        """Predict ratings for multiple anime."""
        if not self._is_trained or self.pipeline is None:
            raise RuntimeError("Model not trained. Call train() first.")

        if not media_list:
            return []
        feature_vectors = []
        for media in media_list:
            features = self.feature_extractor.transform(media)
            feature_vectors.append(self.get_feature_vector(features))

        X = np.array(feature_vectors, dtype=np.float32)
        predictions = self.pipeline.predict(X)
        return [float(np.clip(p, 0.0, 10.0)) for p in predictions]

    def predict_batch_with_confidence(
        self, media_list: list[CachedMedia]
    ) -> list[tuple[float, float]]:
        """Predict ratings with confidence for multiple anime."""
        if not self._is_trained or self.pipeline is None:
            raise RuntimeError("Model not trained. Call train() first.")

        return [(score, self._residual_std) for score in self.predict_batch(media_list)]

    def get_taste_drivers(self, top_k: int = 20) -> list[TasteDriver]:
        """Extract top positive and negative taste drivers."""
        if not self._is_trained or self.pipeline is None:
            return []

        feature_names = self.feature_extractor.get_feature_names()

        reg_model = _final_estimator(self.pipeline)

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
        feature_vector = self.get_feature_vector(features)
        feature_names = self.feature_extractor.get_feature_names()

        reg_model = _final_estimator(self.pipeline)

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
) -> tuple[TasteModel, dict[str, Any]]:
    """Train a taste model for a user from cached data."""
    user_entries = cache_manager.load_user_entries(username)
    media_catalog = cache_manager.training_media(user_entries)

    if not user_entries:
        raise ValueError(f"No user entries found for {username}. Run sync first.")
    if not media_catalog:
        raise ValueError(f"No matching anime for {username}. Run 'miraiq sync {username}' first.")

    if regressor_factory is None and model_name:
        if model_name not in REGRESSORS:
            raise ValueError(f"Unknown model: {model_name}")
        regressor_factory = REGRESSORS[model_name]
    model = TasteModel(
        tag_threshold=tag_threshold,
        min_studio_count=min_studio_count,
        include_format=include_format,
        include_source=include_source,
        include_metadata=include_metadata,
        regressor_factory=regressor_factory,
    )
    metrics = model.train(user_entries, media_catalog, min_ratings=min_ratings)

    cache_manager.save_model(
        username, model.pipeline, model.feature_extractor.get_feature_names(), model_name=model_name
    )
    taste_drivers = model.get_taste_drivers(top_k=50)
    cache_manager.save_taste_drivers(username, taste_drivers, model_name=model_name)

    return model, metrics
