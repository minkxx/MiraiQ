from __future__ import annotations

from typing import Annotated

import typer
from rich.console import Console

from miraiq.data import DataStore

console = Console()
CacheDir = Annotated[
    str | None, typer.Option("--cache-dir", "-c", help="Override the shared data directory.")
]
Semantic = Annotated[
    str | None, typer.Option("--semantic", help="Use cached synopsis similarity (minilm or bge).")
]
Username = Annotated[str, typer.Argument(help="AniList username")]
Model = Annotated[
    str,
    typer.Option(
        "--model",
        help="auto, gbr, ridge, random_forest, hist_gbr, extra_trees, elastic_net, "
        "catboost, lightgbm or xgboost (if installed)",
    ),
]


def store_for(cache_dir: str | None, username: str) -> DataStore:
    store = DataStore(cache_dir)
    if not store.cache_exists(username):
        raise ValueError(f"No local list. Run 'miraiq sync {username}'.")
    return store


def selection_label(choice: dict) -> str:
    if choice["winner"] != "ensemble":
        return choice["winner"]
    parts = [f"{name} {weight:.1%}" for name, weight in choice["weights"].items()]
    return f"ensemble ({', '.join(parts)})"


def train_user(store: DataStore, username: str, model: str, **settings):
    from miraiq.model.trainer import train_model

    with console.status(f"Training {model}…"):
        fitted, metrics = train_model(username, store, model_name=model, **settings)
    console.print(
        f"Trained {model} on {metrics['n_rated']} ratings · {metrics['n_features']} features"
    )
    if choice := metrics.get("selection"):
        winner = selection_label(choice)
        detail = (
            f"validation RMSE {metrics['cv_rmse']:.3f}"
            if choice["folds"]
            else "fewer than 10 matched ratings"
        )
        console.print(f"Selected {winner} · {detail}")
    if fitted.profile:
        console.print(f"Personalized · average rating {fitted.profile.scale.mean:.2f}/10")
    if metrics["n_missing"]:
        console.print(f"Skipped {metrics['n_missing']} ratings with missing metadata.")
