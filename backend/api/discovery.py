import asyncio
from typing import Literal

from flask import Blueprint
from miraiq.model.discovery import validate
from miraiq.model.filters import RecommendationFilters
from miraiq.model.recommender import RecommendationEngine
from miraiq.workflow import prepare
from pydantic import Field

from . import ModelOptions, Options, parse, store

api = Blueprint("discovery", __name__)


class Explain(ModelOptions):
    semantic: Literal["minilm", "bge"] | None = None


class Recommend(Explain):
    refresh: bool = False
    limit: int = Field(20, ge=1, le=100)
    mode: str = "for-you"
    similar_to: int | None = Field(None, ge=1)
    diversity: float = Field(0, ge=0, le=1)
    seed: int | None = None
    sort_by: Literal["predicted", "community", "difference"] = Field("predicted", alias="sort")
    include_genres: list[str] | None = None
    exclude_genres: list[str] | None = None
    include_tags: list[str] | None = None
    exclude_tags: list[str] | None = None
    min_tag_rank: int = Field(50, ge=0, le=100)
    formats: list[str] | None = None
    year_min: int | None = None
    year_max: int | None = None
    show_sequels: bool = False
    include_planning: bool = True
    unreleased: bool = False
    include_chinese_korean: bool = False

    def filters(self) -> RecommendationFilters:
        mode = "similar" if self.similar_to and self.mode == "for-you" else self.mode
        validate(mode, self.similar_to, self.diversity, self.sort_by, self.include_planning)
        if self.seed is not None and mode != "surprise":
            raise ValueError("Use seed with surprise mode.")
        if (
            self.year_min is not None
            and self.year_max is not None
            and self.year_min > self.year_max
        ):
            raise ValueError("Minimum year exceeds maximum year.")
        fields = self.model_dump(exclude={"model_name", "semantic", "refresh"})
        fields["mode"] = mode
        fields["hide_sequels_without_prequel"] = not fields.pop("show_sequels")
        fields["released_only"] = not fields.pop("unreleased")
        fields["exclude_chinese_korean"] = not fields.pop("include_chinese_korean")
        return RecommendationFilters(**fields)


class Feedback(Options):
    anime_id: int = Field(ge=1)
    action: Literal["more", "hide", "undo"]


class Tags(Options):
    search: str = ""
    min_rank: int = Field(50, ge=0, le=100)
    genres: bool = False
    formats: bool = False
    studios: bool = False


@api.post("/users/<username>/recommend")
def recommend(username: str):
    options = parse(Recommend)
    filters = options.filters()
    engine = asyncio.run(
        prepare(
            store(),
            username,
            options.model_name,
            refresh=options.refresh,
            semantic=options.semantic,
        )
    )
    results = engine.recommend(filters)
    return {
        "model": options.model_name,
        "profile": store().profile(username),
        "count": len(results),
        "recommendations": [r.to_dict() for r in results],
    }


@api.get("/users/<username>/feedback")
def list_feedback(username: str):
    data = store()
    actions = data.feedback(username)
    catalog = data.catalog().media if actions else {}
    items = []
    for anime_id, action in actions.items():
        media = catalog.get(anime_id)
        items.append(
            {
                "id": anime_id,
                "action": action,
                "display_title": media.display_title if media else f"AniList #{anime_id}",
                "cover_image": media.cover_image if media else None,
                "format": media.format if media else None,
                "season_year": media.season_year if media else None,
            }
        )
    return {"items": items}


@api.post("/users/<username>/feedback")
def feedback(username: str):
    options = parse(Feedback)
    store().set_feedback(username, options.anime_id, options.action)
    return options.model_dump()


@api.get("/users/<username>/explain/<int:anime_id>")
def explain(username: str, anime_id: int):
    options = parse(Explain)
    engine = RecommendationEngine(store(), semantic=options.semantic)
    engine.load(username, options.model_name)
    media, score, features, matches = engine.explain(anime_id)
    fitted = engine.loaded_model
    raw = fitted.predict(media)
    return {
        "anime_id": anime_id,
        "title": media.display_title,
        "score": score,
        "estimate": raw,
        "community": media.community_score,
        "interval": fitted.interval(raw),
        "features": features,
        "preferences": fitted.profile.matches(media) if fitted.profile else [],
        "components": fitted.components(media),
        "matches": matches,
    }


@api.get("/tags")
def tags():
    options = parse(Tags)
    catalog = store().catalog()
    if not catalog.candidates:
        raise ValueError("Fetch the catalog first.")
    labels = catalog.labels(**options.model_dump(exclude={"search"}))
    search = options.search.casefold()
    return {"labels": [label for label in labels if search in label.casefold()]}
