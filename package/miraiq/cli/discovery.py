"""Find and explain anime using one shared data store."""

from __future__ import annotations

import asyncio
from typing import Annotated

import typer
from rich.table import Table
from rich.text import Text

from miraiq import DEFAULT_MODEL
from miraiq.data import DataStore
from miraiq.model.discovery import MODES, validate
from miraiq.model.filters import RecommendationFilters

from .common import CacheDir, Model, Semantic, Username, console, store_for


def recommend(
    username: Username,
    mode: Annotated[str, typer.Option(help=", ".join(MODES))] = "for-you",
    similar_to: Annotated[
        int | None, typer.Option("--similar-to", min=1, help="Find anime like this AniList ID.")
    ] = None,
    diversity: Annotated[
        float, typer.Option(min=0, max=1, help="Reduce repeats in the ranked list.")
    ] = 0.0,
    seed: Annotated[int | None, typer.Option(help="Repeat a surprise selection.")] = None,
    limit: Annotated[int, typer.Option("--limit", "-n", min=1)] = 20,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Sync this user and retrain first.")
    ] = False,
    model: Model = DEFAULT_MODEL,
    semantic: Semantic = None,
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

    if similar_to is not None and mode == "for-you":
        mode = "similar"
    validate(mode, similar_to, diversity, sort_by, include_planning)
    if seed is not None and mode != "surprise":
        raise ValueError("Use --seed with --mode surprise.")
    if sort_by not in {"predicted", "community", "difference"}:
        raise ValueError("Sort by predicted, community or difference.")
    if year_min and year_max and year_min > year_max:
        raise ValueError("Minimum year exceeds maximum year.")
    with console.status("Preparing your list, catalog and model…"):
        engine = asyncio.run(
            prepare(DataStore(cache_dir), username, model, refresh=refresh, semantic=semantic)
        )
    filters = RecommendationFilters(
        mode=mode,
        similar_to=similar_to,
        diversity=diversity,
        seed=seed,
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
    table = Table("#", "ID", "Anime", "Score", "Rating", "±1", "Avg", "Gap", pad_edge=False)
    table.columns[2].min_width = 10
    show_taste = console.width >= 105 and any(item.taste_matches for item in results)
    if show_taste:
        table.add_column("Taste", max_width=24)
    for result in results:
        community = result.community_score
        association = "—"
        if show_taste and result.taste_matches:
            term, affinity = result.taste_matches[0]
            association = f"{term} {affinity:+.2f}"
        table.add_row(
            str(result.rank),
            str(result.media.id),
            Text(result.display_title + (" · planned" if result.is_planning else "")),
            f"{result.predicted_score:.2f}",
            f"{result.rating_estimate:.2f}",
            f"{result.rating_interval['within_one']:.0%}" if result.rating_interval else "—",
            f"{community:.2f}" if community else "—",
            f"{result.score_difference:+.2f}" if community else "—",
            *([Text(association)] if show_taste else []),
        )
    console.print(table)
    if mode != "for-you" or diversity:
        console.print(f"Order · {mode} · diversity {diversity:g}")
    console.print("Score includes similar titles and activity · Avg is the community rating")
    if results[0].rating_interval:
        console.print("±1 shows how often similar rating estimates were within one point.")
    else:
        console.print("Confidence unavailable · retrain with at least 30 matched ratings.")


def feedback(
    username: Username,
    anime_id: Annotated[int, typer.Argument(min=1)],
    action: Annotated[str, typer.Argument(help="more, hide or undo")],
    cache_dir: CacheDir = None,
):
    """Adjust future recommendations locally without changing AniList."""
    store = store_for(cache_dir, username)
    store.set_feedback(username, anime_id, action)
    labels = {
        "more": "Prefer similar titles",
        "hide": "Hidden and demoted similar titles",
        "undo": "Feedback removed",
    }
    console.print(f"{anime_id} · {labels[action]}")


def explain(
    username: Username,
    anime_id: int,
    model: Model = DEFAULT_MODEL,
    semantic: Semantic = None,
    cache_dir: CacheDir = None,
):
    """Show similar titles and features behind a score."""
    from miraiq.model.recommender import RecommendationEngine

    engine = RecommendationEngine(store_for(cache_dir, username), semantic=semantic)
    engine.load(username, model)
    media, score, features, matches = engine.explain(anime_id)
    console.print(f"{media.display_title} · {score:.2f}/10", markup=False)
    fitted = engine.loaded_model
    raw = fitted.predict(media)
    community = media.community_score
    avg = f"{community:.2f}" if community is not None else "—"
    console.print(f"Rating estimate {raw:.2f} · Community {avg}")
    if interval := fitted.interval(raw):
        console.print(
            f"80% target range {interval['low']:.2f}–{interval['high']:.2f} · "
            f"{interval['within_one']:.0%} within ±1 across {interval['count']} held-out ratings"
        )
    else:
        console.print("Confidence unavailable · retrain with at least 30 matched ratings.")
    if fitted.profile:
        terms = fitted.profile.matches(media)
        if terms:
            console.print(
                "Taste associations · "
                + ", ".join(f"{term} {value:+.2f}" for term, value in terms),
                markup=False,
            )
        console.print("Score breakdown")
    else:
        console.print(f"Similar titles and activity {score - raw:+.3f} · Classic feature estimates")
    for label, weight, _ in features:
        console.print(f"{weight:+.3f}  {label}", markup=False)
    for name, weight, rating in fitted.components(media):
        console.print(f"{name} · {weight:.1%} weight × {rating:.2f} before clipping")
    if matches:
        console.print("Similar titles you rated")
        for match in matches:
            title = f"{match['watched_score']:.1f}  {match['watched_title']}"
            shared = (match["shared_genres"] + match["shared_tags"] + match["shared_studios"])[:3]
            title += f" · similarity {match['similarity']:.3f}"
            if shared:
                title += " · " + ", ".join(shared)
            if "synopsis_similarity" in match:
                title += f" · synopsis {match['synopsis_similarity']:.3f}"
            console.print(title, markup=False)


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
