"""Train and inspect models offline."""

from __future__ import annotations

from typing import Annotated

import typer

from miraiq import DEFAULT_MODEL

from .common import CacheDir, Model, Semantic, Username, console, store_for, train_user

Personalized = Annotated[
    bool,
    typer.Option(
        "--personalized/--classic",
        help="Use your rating scale and learned preferences or the original features.",
    ),
]


def train(
    username: Username,
    model: Model = DEFAULT_MODEL,
    cache_dir: CacheDir = None,
    min_ratings: Annotated[int, typer.Option("--min-ratings", "-m", min=1)] = 5,
    tag_threshold: Annotated[int, typer.Option(min=0, max=100)] = 50,
    min_studio_count: Annotated[int, typer.Option(min=1)] = 3,
    include_format: bool = False,
    include_source: bool = False,
    include_metadata: bool = True,
    personalized: Personalized = True,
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
        personalized=personalized,
    )


def evaluate(
    username: Username,
    semantic: Semantic = None,
    diversity: Annotated[float, typer.Option(min=0, max=1)] = 0.0,
    auto: Annotated[
        bool, typer.Option("--auto", help="Also benchmark automatic selection inside each fold.")
    ] = False,
    cache_dir: CacheDir = None,
    personalized: Personalized = True,
    temporal: Annotated[
        bool, typer.Option("--temporal", help="Hold out the latest dated completions.")
    ] = False,
    franchise: Annotated[
        bool, typer.Option("--franchise", help="Hold out whole franchises.")
    ] = False,
    seed: Annotated[
        int, typer.Option(min=0, max=4294967295, help="Seed for shuffled splits.")
    ] = 42,
    save: Annotated[str | None, typer.Option(help="Save this run under a new name.")] = None,
    compare: Annotated[str | None, typer.Option(help="Show changes from a saved run.")] = None,
    test_size: Annotated[float, typer.Option(min=0.01, max=0.99)] = 0.2,
    n_splits: Annotated[int, typer.Option(min=2)] = 5,
):
    """Compare models against held-out ratings."""
    from miraiq.model.evaluate import evaluate as run_evaluation
    from miraiq.model.regressors import REGRESSORS
    from miraiq.model.report import format_comparison, format_report

    store = store_for(cache_dir, username)
    if temporal and franchise:
        raise ValueError("Choose either --temporal or --franchise.")
    if save is not None and store.benchmark_path(username, save).exists():
        raise ValueError(f"Benchmark {save} already exists. Choose another name.")
    previous = store.load_benchmark(username, compare) if compare is not None else None
    with console.status("Evaluating models…"):
        report = run_evaluation(
            username,
            store,
            franchise=franchise,
            semantic=semantic,
            diversity=diversity,
            models=[*REGRESSORS, "auto"] if auto else None,
            personalized=personalized,
            random_state=seed,
            temporal=temporal,
            test_size=test_size,
            n_splits=n_splits,
        )
    console.print(format_report(report), markup=False, soft_wrap=True)
    if previous is not None:
        console.print(format_comparison(report, previous), markup=False, soft_wrap=True)
    if save is not None:
        store.save_benchmark(username, save, report.snapshot())
        console.print(f"Saved benchmark {save}.")


def taste(
    username: Username,
    model: Model = DEFAULT_MODEL,
    top: Annotated[int, typer.Option("--top", "-t", min=1)] = 15,
    cache_dir: CacheDir = None,
):
    """Show the most influential features in a saved model."""
    store = store_for(cache_dir, username)
    if not store.model_exists(username, model):
        raise ValueError(f"Run 'miraiq train {username} --model {model}' first.")
    if store.training_info(username, model).get("settings", {}).get("personalized"):
        from miraiq.model.trainer import TasteModel

        saved = store.load_model(username, model)
        if saved:
            profile = TasteModel.restore(*saved).profile
            if profile:
                console.print(
                    f"Mean {profile.scale.mean:.2f}/10 · Smoothed preferences relative to your mean"
                )
                terms = sorted(profile.affinity.items(), key=lambda pair: -abs(pair[1]))
                for (category, term), value in terms[:top]:
                    console.print(f"{value:+.3f}  {category.title()} · {term}", markup=False)
                return
    drivers = store.load_taste_drivers(username, model)
    if not drivers:
        console.print("No significant features.")
    for driver in drivers[:top]:
        console.print(f"{driver.weight:7.3f}  {driver.description}", markup=False)
