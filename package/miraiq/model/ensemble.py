"""Learn a user's blend from held-out predictions and refit its members."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from .insights import _final_estimator, feature_importances
from .regressors import REGRESSORS, fit_pipeline


def _weights(predictions: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Greedy selection with replacement. Keep the best prefix, including singletons."""
    counts = np.zeros(predictions.shape[1])
    total = np.zeros(len(actual))
    best = np.inf
    weights = counts.copy()
    for size in range(1, 21):
        candidates = (total[:, None] + predictions) / size
        errors = np.mean((np.clip(candidates, 0, 10) - actual[:, None]) ** 2, axis=0)
        index = int(np.argmin(errors))
        counts[index] += 1
        total += predictions[:, index]
        if errors[index] < best - 1e-12:
            weights = counts / size
            best = errors[index]
    return weights


def choose_blend(
    names: list[str],
    predictions: np.ndarray,
    actual: np.ndarray,
    fold_ids: np.ndarray,
    single_rmse: float,
) -> dict:
    """Check weights on separate prediction rows before fitting the final blend."""
    if len(actual) < 30 or len(names) < 2:
        return {}
    weights = _weights(predictions, actual)
    if np.count_nonzero(weights) < 2:
        return {}
    held = np.empty(len(actual))
    for fold in np.unique(fold_ids):
        mask = fold_ids == fold
        held[mask] = predictions[mask] @ _weights(predictions[~mask], actual[~mask])
    error = float(np.sqrt(np.mean((np.clip(held, 0, 10) - actual) ** 2)))
    if error >= single_rmse - 1e-6:
        return {}
    return {
        "winner": "ensemble",
        "weights": {name: float(w) for name, w in zip(names, weights, strict=True) if w},
        "ensemble_rmse": error,
    }


class AdaptiveEnsemble(RegressorMixin, BaseEstimator):
    def __init__(self, weights: dict[str, float]):
        self.weights = weights

    def fit(self, X, y, sample_weight=None):
        self.members_ = {
            name: fit_pipeline(REGRESSORS[name](), X, y, sample_weight) for name in self.weights
        }
        self.feature_importances_ = np.zeros(X.shape[1])
        for name, member in self.members_.items():
            importance = feature_importances(_final_estimator(member), None, None, X.shape[1])
            if importance.sum():
                self.feature_importances_ += self.weights[name] * importance / importance.sum()
        return self

    def predict(self, X):
        result = np.zeros(len(X), dtype=float)
        for name, model in self.members_.items():
            prediction = model.predict(X)
            if not isinstance(prediction, np.ndarray) or prediction.shape != result.shape:
                raise ValueError(f"Expected one rating per title from {name}.")
            result += self.weights[name] * prediction
        return result


def selected_factory(choice: dict):
    if choice["winner"] == "ensemble":
        return lambda: AdaptiveEnsemble(choice["weights"])
    return REGRESSORS[choice["winner"]]
