from __future__ import annotations

from typing import Annotated

import typer
from rich.console import Console

from miraiq.data import DataStore

console = Console()
CacheDir = Annotated[
    str | None, typer.Option("--cache-dir", "-c", help="Override the shared data directory.")
]
Username = Annotated[str, typer.Argument(help="AniList username")]
Model = Annotated[str, typer.Option("--model", help="gbr, ridge, random_forest or hist_gbr")]


def store_for(cache_dir: str | None, username: str) -> DataStore:
    store = DataStore(cache_dir)
    if not store.cache_exists(username):
        raise ValueError(f"No local list. Run 'miraiq sync {username}'.")
    return store


def train_user(store: DataStore, username: str, model: str, **settings):
    from miraiq.model.trainer import train_model

    with console.status(f"Training {model}…"):
        _, metrics = train_model(username, store, model_name=model, **settings)
    console.print(
        f"Trained {model} on {metrics['n_rated']} ratings · {metrics['n_features']} features"
    )
