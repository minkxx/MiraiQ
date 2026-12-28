"""Find and explain anime using one shared data store."""

from __future__ import annotations

import asyncio
from typing import Annotated

import typer
from rich.table import Table
from rich.text import Text

from miraiq.data import DataStore
from miraiq.model.filters import RecommendationFilters

from .common import CacheDir, Model, Username, console, store_for


def recommend(
    username: Username,
    limit: Annotated[int, typer.Option("--limit", "-n", min=1)] = 20,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Sync this user and retrain first.")
    ] = False,
    model: Model = "gbr",
    cache_dir: CacheDir = None,
    sort_by: Annotated[
        str, typer.Option("--sort", "-s", help="Sort: predicted, community, difference")
    ] = "predicted",
    include_genres: Annotated[
        list[str] | None,
        typer.Option(
            "--include-genre", "-g", rich_help_panel="Filters", help="Include genres (can repeat)"
        ),
    ] = None,
    exclude_genres: Annotated[
        list[str] | None,
        typer.Option(
            "--exclude-genre", "-G", rich_help_panel="Filters", help="Exclude genres (can repeat)"
        ),
    ] = None,
    include_tags: Annotated[
        list[str] | None,
        typer.Option(
            "--include-tag", "-t", rich_help_panel="Filters", help="Include tags (can repeat)"
        ),
    ] = None,
    exclude_tags: Annotated[
        list[str] | None,
        typer.Option(
            "--exclude-tag", "-T", rich_help_panel="Filters", help="Exclude tags (can repeat)"
        ),
    ] = None,
    min_tag_rank: Annotated[
        int,
        typer.Option(
            "--min-tag-rank",
            min=0,
            max=100,
            rich_help_panel="Filters",
            help="Minimum tag relevance %",
        ),
    ] = 50,
    formats: Annotated[
        list[str] | None,
        typer.Option(
            "--format", "-f", rich_help_panel="Filters", help="Formats: TV, MOVIE, OVA, ONA"
        ),
    ] = None,
    year_min: Annotated[
        int | None,
        typer.Option("--year-min", rich_help_panel="Filters", help="Minimum release year"),
    ] = None,
    year_max: Annotated[
        int | None,
        typer.Option("--year-max", rich_help_panel="Filters", help="Maximum release year"),
    ] = None,
    show_sequels: Annotated[
        bool,
        typer.Option("--show-sequels", rich_help_panel="Filters", help="Allow unseen prequels."),
    ] = False,
    include_planning: Annotated[
        bool,
        typer.Option(
            "--include-planning/--no-planning",
            rich_help_panel="Filters",
            help="Include planned titles.",
        ),
    ] = True,
    unreleased: Annotated[
        bool,
        typer.Option(
            "--unreleased", rich_help_panel="Filters", help="Include not-yet-released anime"
        ),
    ] = False,
    include_chinese_korean: Annotated[
        bool,
        typer.Option(
            "--include-chinese-korean",
            rich_help_panel="Filters",
            help="Include Chinese/Korean anime (excluded by default)",
        ),
    ] = False,
):
    """Get recommendations with automatic first-time setup."""
    from miraiq.workflow import prepare

    if sort_by not in {"predicted", "community", "difference"}:
        raise ValueError("Sort by predicted, community or difference.")
    if year_min and year_max and year_min > year_max:
        raise ValueError("Minimum year exceeds maximum year.")
    with console.status("Preparing your list, catalog and model…"):
        engine = asyncio.run(prepare(DataStore(cache_dir), username, model, refresh=refresh))
    filters = RecommendationFilters(
        include_genres=include_genres,
        exclude_genres=exclude_genres,
        include_tags=include_tags,
        exclude_tags=exclude_tags,
        min_tag_rank=min_tag_rank,
        formats=formats,
        year_min=year_min,
        year_max=year_max,
        hide_sequels_without_prequel=not show_sequels,
        include_planning=include_planning,
        released_only=not unreleased,
        exclude_chinese_korean=not include_chinese_korean,
        sort_by=sort_by,
        limit=limit,
    )
    with console.status("Ranking anime…"):
        results = engine.recommend(filters)
    if not results:
        console.print("No matches. Try fewer filters or refresh with 'miraiq catalog'.")
        return
    table = Table("ID", "Anime", "You", "Community", "Gap")
    for result in results:
        community = result.community_score
        table.add_row(
            str(result.media.id),
            Text(result.display_title + (" · planned" if result.is_planning else "")),
            f"{result.predicted_score:.2f}",
            f"{community:.2f}" if community else "—",
            f"{result.score_difference:+.2f}" if community else "—",
        )
    console.print(table)


def explain(username: Username, anime_id: int, model: Model = "gbr", cache_dir: CacheDir = None):
    """Show similar titles and features behind a score."""
    from miraiq.model.recommender import RecommendationEngine

    engine = RecommendationEngine(store_for(cache_dir, username))
    engine.load(username, model)
    media, score, features, matches = engine.explain(anime_id)
    console.print(f"{media.display_title} · {score:.2f}/10", markup=False)
    for label, weight, _ in features:
        console.print(f"{weight:+.3f}  {label}", markup=False)
    if matches:
        console.print("Similar titles you rated")
        for match in matches:
            console.print(f"{match['watched_score']:.1f}  {match['watched_title']}", markup=False)


def tags(
    username: Annotated[str | None, typer.Argument(hidden=True)] = None,
    search: Annotated[str | None, typer.Option("--search", "-s")] = None,
    min_rank: Annotated[int, typer.Option(min=0, max=100)] = 50,
    genres: bool = False,
    studios: bool = False,
    formats: bool = False,
    cache_dir: CacheDir = None,
):
    """Browse tags, genres, studios or formats in the shared catalog."""
    catalog = DataStore(cache_dir).catalog()
    if not catalog.candidates:
        raise ValueError("Run 'miraiq catalog' first.")
    values = catalog.labels(genres=genres, studios=studios, formats=formats, min_rank=min_rank)
    matches = [label for label in values if not search or search.casefold() in label.casefold()]
    console.print(", ".join(matches) or "No matches.", markup=False)
