"""Resolve storage once per store, independent of the current working directory."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import orjson


def data_root(directory: str | Path | None = None) -> Path:
    override = directory or os.environ.get("MIRAIQ_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    project = Path(__file__).resolve().parents[3]
    if (project / "package/miraiq").resolve() == Path(__file__).resolve().parents[1]:
        return project / ".cache"
    return Path.home() / ".miraiq/cache"


def key(value: str) -> str:
    if not re.fullmatch(r"[\w-]+", value):
        raise ValueError("Use letters, numbers, underscores or hyphens only.")
    return value.lower()


def read(path: Path):
    return orjson.loads(path.read_bytes())


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Publish a complete file, leaving the previous version on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write(path: Path, data: object) -> None:
    with atomic_path(path) as temp:
        temp.write_bytes(orjson.dumps(data))
