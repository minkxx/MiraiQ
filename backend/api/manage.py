import asyncio
from typing import Literal

from flask import Blueprint, request
from miraiq.anilist.sync import SyncEngine
from miraiq.model.embeddings import build_index
from miraiq.model.regressors import REGRESSORS
from pydantic import Field

from . import Options, parse, store

api = Blueprint("manage", __name__)


class Sync(Options):
    force: bool = False
    profile_only: bool = False


class Catalog(Options):
    limit: int = Field(2000, ge=1, le=10000)


class Embed(Options):
    encoder: Literal["minilm", "bge"] = "minilm"


class Clear(Options):
    yes: bool


@api.get("/health")
def health():
    return {"status": "ok"}


@api.get("/profiles")
def profiles():
    names = request.args.getlist("user")
    if len(names) > 6:
        raise ValueError("Request up to six local profiles at once.")
    return {name: store().profile(name) for name in names}


@api.get("/users/<username>/info")
def info(username: str):
    data = store().get_cache_info(username)
    data["installed_models"] = list(REGRESSORS)
    data["benchmarks"] = store().list_benchmarks(username)
    data["training"] = {
        name: store().training_info(username, name) for name in data["available_models"]
    }
    return data


@api.get("/users/<username>/models")
def models(username: str):
    return {"models": store().list_available_models(username)}


@api.post("/users/<username>/sync")
def sync(username: str):
    options = parse(Sync)
    engine = SyncEngine(store())
    if options.profile_only and options.force:
        raise ValueError("Choose either force or profile_only.")
    result = asyncio.run(
        engine.sync_profile(username)
        if options.profile_only
        else engine.sync_user(username, force=options.force)
    )
    return result.model_dump(
        include={
            "user_id",
            "total_user_entries",
            "synced_at",
            "missing_ratings",
            "avatar_url",
            "banner_url",
        }
    )


@api.post("/catalog")
@api.post("/fetch-catalog")
def catalog():
    result = asyncio.run(SyncEngine(store()).fetch_catalog(parse(Catalog).limit))
    return {"total_cached_media": result.total_cached_media}


@api.post("/embed")
def embed():
    encoder = parse(Embed).encoder
    count, new = build_index(store(), encoder)
    return {"encoder": encoder, "count": count, "new": new}


@api.post("/users/<username>/clear")
def clear(username: str):
    if not parse(Clear).yes:
        raise ValueError("Confirm removal with yes=true.")
    store().clear_user_cache(username)
    return {"cleared": username}
