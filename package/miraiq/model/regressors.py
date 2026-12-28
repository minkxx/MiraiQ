from __future__ import annotations

from collections.abc import Callable

from sklearn.base import RegressorMixin
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _default_regressor() -> GradientBoostingRegressor:
    """The regressor MiraiQ trained with historically (kept as the default)."""
    return GradientBoostingRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=5,
        subsample=0.8,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    )


REGRESSORS: dict[str, Callable[[], RegressorMixin | Pipeline]] = {
    "gbr": _default_regressor,
    "hist_gbr": lambda: HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=8,
        l2_regularization=0.5,
        max_leaf_nodes=15,
        random_state=42,
    ),
    "random_forest": lambda: RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    ),
    "ridge": lambda: Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=10.0)),
        ]
    ),
}
