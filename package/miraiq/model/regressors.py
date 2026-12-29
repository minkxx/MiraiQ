from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from importlib.util import find_spec

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _default_regressor() -> GradientBoostingRegressor:
    """The original gradient boosting configuration."""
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
        n_jobs=2,
    ),
    "extra_trees": lambda: ExtraTreesRegressor(
        n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=2
    ),
    "elastic_net": lambda: Pipeline(
        [
            ("scaler", StandardScaler()),
            ("elastic_net", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000)),
        ]
    ),
    "ridge": lambda: Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=10.0)),
        ]
    ),
}


def _catboost():
    return import_module("catboost").CatBoostRegressor(
        iterations=150,
        depth=4,
        learning_rate=0.05,
        random_seed=42,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
        allow_const_label=True,
    )


def _lightgbm():
    return import_module("lightgbm").LGBMRegressor(
        n_estimators=100,
        learning_rate=0.04,
        num_leaves=8,
        min_child_samples=8,
        reg_lambda=2,
        random_state=42,
        n_jobs=2,
        verbosity=-1,
    )


def _xgboost():
    return import_module("xgboost").XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        min_child_weight=5,
        reg_lambda=2,
        random_state=42,
        n_jobs=2,
    )


OPTIONAL = {"catboost": _catboost, "lightgbm": _lightgbm, "xgboost": _xgboost}
REGRESSORS.update({name: factory for name, factory in OPTIONAL.items() if find_spec(name)})


def validate_model(name: str) -> None:
    if name in REGRESSORS or name == "auto":
        return
    if name in OPTIONAL:
        raise ValueError(f"Install {name} or miraiq[boosting] to use this model.")
    raise ValueError(f"Unknown model: {name}. Choose from auto, {', '.join(REGRESSORS)}.")


def fit_pipeline(regressor, X, y, weights):
    if type(regressor).__name__ == "CatBoostRegressor" and not np.ptp(X, axis=0).any():
        # CatBoost rejects constant feature matrices, even with allow_const_label.
        from sklearn.dummy import DummyRegressor

        regressor = DummyRegressor()
    if len(X) < 3 and isinstance(regressor, GradientBoostingRegressor):
        # A validation holdout and subsampling can leave an empty out-of-bag set.
        regressor.set_params(n_iter_no_change=None, subsample=1.0)
    if isinstance(regressor, Pipeline):
        # e.g. ridge with an internal StandardScaler: target the last step.
        pipeline = regressor
        step_name = list(regressor.named_steps.keys())[-1]
    else:
        pipeline = Pipeline([("reg", regressor)])
        step_name = "reg"
    fit_params = {}
    if weights is not None and not np.allclose(weights, 1.0):
        fit_params[f"{step_name}__sample_weight"] = weights
    pipeline.fit(X, y, **fit_params)

    return pipeline
