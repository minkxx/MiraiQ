"""Model files live under the owner's directory. Read older shared files when present."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from miraiq import DEFAULT_MODEL

from .files import atomic_path, key, read, write
from .records import TasteDriver


class Artifacts:
    def __init__(self, root: Path, username: str):
        self.user = key(username)
        self.directory = root / "users" / self.user / "models"
        self.legacy = root / "models"

    def path(self, suffix: str, name: str | None, *, legacy: bool = False) -> Path:
        model = key(name or DEFAULT_MODEL)
        prefix = self.user if model == "gbr" else f"{self.user}_{model}"
        return (self.legacy if legacy else self.directory) / f"{prefix}_{suffix}"

    def available(self) -> list[str]:
        models = set()
        for directory in (self.directory, self.legacy):
            for file in directory.glob(f"{self.user}_*model.joblib"):
                if not file.with_name(
                    file.name.removesuffix("model.joblib") + "features.json"
                ).is_file():
                    continue
                suffix = file.name.removeprefix(f"{self.user}_")
                if suffix == "model.joblib":
                    models.add("gbr")
                elif suffix.endswith("_model.joblib"):
                    models.add(suffix.removesuffix("_model.joblib"))
        return sorted(models)

    def training_info(self, name: str | None) -> dict:
        for legacy in (False, True):
            path = self.path("features.json", name, legacy=legacy)
            if path.exists() and self.path("model.joblib", name, legacy=legacy).exists():
                raw = read(path)
                return raw.get("training", {}) if isinstance(raw, dict) else {}
        return {}

    def save(self, model: Any, names: list[str], name: str | None, training: dict | None = None):
        import joblib

        with atomic_path(self.path("model.joblib", name)) as temp:
            joblib.dump(model, temp)
        write(
            self.path("features.json", name), {"feature_names": names, "training": training or {}}
        )

    def load(self, name: str | None) -> tuple[Any, list[str]] | None:
        import joblib

        for legacy in (False, True):
            model = self.path("model.joblib", name, legacy=legacy)
            features = self.path("features.json", name, legacy=legacy)
            if model.exists() and features.exists():
                raw = read(features)
                try:
                    fitted = joblib.load(model)
                except ModuleNotFoundError as exc:
                    raise ValueError(
                        f"Saved model needs {exc.name}. Restore its dependencies or retrain "
                        f"with 'miraiq train {self.user} --model {name or DEFAULT_MODEL}'."
                    ) from exc
                return fitted, raw["feature_names"] if isinstance(raw, dict) else raw
        return None

    def drivers(self, name: str | None) -> list[TasteDriver]:
        for legacy in (False, True):
            path = self.path("taste.json", name, legacy=legacy)
            if path.exists():
                return [TasteDriver.model_validate(row) for row in read(path)]
        return []
