from typing import TypeVar

from flask import current_app, request
from miraiq import DEFAULT_MODEL
from miraiq.data import DataStore
from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


def store() -> DataStore:
    return current_app.extensions["miraiq"]


def parse(schema: type[T]) -> T:
    if request.method in ("GET", "HEAD"):
        return schema.model_validate(request.args.to_dict())
    return schema.model_validate(request.get_json() if request.get_data() else {}, strict=True)


class Options(BaseModel, extra="forbid", populate_by_name=True):
    pass


class ModelOptions(Options):
    model_name: str = Field(DEFAULT_MODEL, alias="model")
