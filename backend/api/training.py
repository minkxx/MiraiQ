from math import isfinite

from flask import Blueprint
from miraiq.model.evaluate import evaluate
from miraiq.model.regressors import REGRESSORS
from miraiq.model.report import format_comparison
from miraiq.model.trainer import TasteModel, train_model
from pydantic import Field

from . import ModelOptions, Options, parse, store

api = Blueprint("training", __name__)


class Train(ModelOptions):
    min_ratings: int = Field(5, ge=1)
    tag_threshold: int = Field(50, ge=0, le=100)
    min_studio_count: int = Field(3, ge=1)
    include_format: bool = False
    include_source: bool = False
    include_metadata: bool = True
    personalized: bool = True


class Evaluate(Options):
    models: list[str] | None = None
    auto: bool = False
    personalized: bool = True
    temporal: bool = False
    franchise: bool = False
    semantic: str | None = None
    diversity: float = Field(0, ge=0, le=1)
    random_state: int = Field(42, alias="seed", ge=0, le=4294967295)
    test_size: float = Field(0.2, ge=0.01, le=0.99)
    n_splits: int = Field(5, ge=2)
    save: str | None = None
    compare: str | None = None


class Taste(ModelOptions):
    top: int | None = Field(None, ge=1)


@api.post("/users/<username>/train")
def train(username: str):
    options = parse(Train)
    fitted, metrics = train_model(username, store(), **options.model_dump())
    metrics.pop("feature_weights")
    if not isfinite(metrics["cv_rmse"]):
        metrics["cv_rmse"] = None
    return dict(
        metrics,
        model=options.model_name,
        taste_drivers=[d.model_dump() for d in fitted.get_taste_drivers(12)],
    )


@api.post("/users/<username>/evaluate")
def benchmark(username: str):
    options = parse(Evaluate)
    data = store()
    if options.temporal and options.franchise:
        raise ValueError("Choose either temporal or franchise.")
    if options.save is not None and data.benchmark_path(username, options.save).exists():
        raise ValueError("Benchmark already exists.")
    previous = (
        data.load_benchmark(username, options.compare) if options.compare is not None else None
    )
    if options.auto:
        options.models = [*(options.models or REGRESSORS), "auto"]
    report = evaluate(username, data, **options.model_dump(exclude={"auto", "save", "compare"}))
    snapshot = report.snapshot()
    comparison = format_comparison(report, previous) if previous is not None else None
    if options.save is not None:
        data.save_benchmark(username, options.save, snapshot)
    return {
        "best_model": report.best_model,
        "split": report.split,
        "summary": report.summary,
        "baseline_rmse": report.baseline_rmse,
        "baseline_mae": report.baseline_mae,
        "hit_rate_at_n": report.hit_rate_at_n,
        "snapshot": snapshot,
        "comparison": comparison,
    }


@api.get("/users/<username>/taste")
@api.get("/users/<username>/taste/<model_name>")
def taste(username: str, model_name: str | None = None):
    options = parse(Taste)
    name = model_name or options.model_name
    top = options.top if model_name else options.top or 15
    saved = store().load_model(username, name)
    if not saved:
        raise ValueError("Train this model first.")
    profile = TasteModel.restore(*saved).profile
    drivers = store().load_taste_drivers(username, name)[:top]
    result: dict[str, object] = {
        "model": name,
        "count": len(drivers),
        "drivers": [d.model_dump() for d in drivers],
    }
    if profile:
        terms = sorted(profile.affinity.items(), key=lambda pair: -abs(pair[1]))
        result.update(
            mean=profile.scale.mean,
            preferences=[
                {"category": category, "term": term, "weight": value}
                for (category, term), value in terms[:top]
            ],
        )
    return result
