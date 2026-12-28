"""Train and inspect models offline."""

from __future__ import annotations

from typing import Annotated

import typer

from .common import CacheDir, Model, Username, console, store_for, train_user


def train(
    username: Username,
    model: Model = "gbr",
    cache_dir: CacheDir = None,
    min_ratings: Annotated[int, typer.Option("--min-ratings", "-m", min=1)] = 5,
    tag_threshold: Annotated[int, typer.Option(min=0, max=100)] = 50,
    min_studio_count: Annotated[int, typer.Option(min=1)] = 3,
    include_format: bool = False,
    include_source: bool = False,
    include_metadata: bool = True,
):
    """Rebuild a model using local ratings."""
    train_user(
        store_for(cache_dir, username),
        username,
        model,
        min_ratings=min_ratings,
        tag_threshold=tag_threshold,
        min_studio_count=min_studio_count,
        include_format=include_format,
        include_source=include_source,
        include_metadata=include_metadata,
    )


def evaluate(
    username: Username,
    cache_dir: CacheDir = None,
    temporal: Annotated[bool, typer.Option("--temporal", help="Hold out newer releases.")] = False,
    test_size: Annotated[float, typer.Option(min=0.01, max=0.99)] = 0.2,
    n_splits: Annotated[int, typer.Option(min=2)] = 5,
):
    """Compare models against held-out ratings."""
    from miraiq.model.evaluate import evaluate as run_evaluation
    from miraiq.model.evaluate import format_report

    store = store_for(cache_dir, username)
    with console.status("Evaluating models…"):
        report = run_evaluation(
            username, store, temporal=temporal, test_size=test_size, n_splits=n_splits
        )
    console.print(format_report(report), markup=False)


def taste(
    username: Username,
    model: Model = "gbr",
    top: Annotated[int, typer.Option("--top", "-t", min=1)] = 15,
    cache_dir: CacheDir = None,
):
    """Show the most influential features in a saved model."""
    store = store_for(cache_dir, username)
    if not store.model_exists(username, model):
        raise ValueError(f"Run 'miraiq train {username} --model {model}' first.")
    drivers = store.load_taste_drivers(username, model)
    if not drivers:
        console.print("No significant features.")
    for driver in drivers[:top]:
        console.print(f"{driver.weight:7.3f}  {driver.description}", markup=False)
