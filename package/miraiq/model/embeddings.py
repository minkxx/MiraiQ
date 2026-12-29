"""Shared synopsis vectors, independent of ratings, watch history and user IDs."""

from __future__ import annotations

import re
from hashlib import sha256
from html import unescape
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from miraiq.data import DataStore
from miraiq.data.files import atomic_path
from miraiq.data.records import CachedMedia

from .encoders import ENCODERS


def clean_description(description: str | None) -> str:
    text = re.sub(r"<[^>]+>", " ", unescape(description or ""))
    text = re.sub(r"\(Source:.*?\)", " ", text, flags=re.I | re.S)
    return " ".join(text.split())


def _texts(media: dict[int, CachedMedia]) -> dict[int, str]:
    return {i: text for i, m in media.items() if (text := clean_description(m.description))}


def _digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def _directory(store: DataStore, name: str) -> Path:
    if name not in ENCODERS:
        raise ValueError("Choose minilm or bge.")
    return store.cache_dir / "embeddings" / name / ENCODERS[name].revision


def _read(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    try:
        with np.load(path, allow_pickle=False) as data:
            keys, vectors = data["digests"], data["vectors"]
        if vectors.shape != (len(keys), 384) or not np.isfinite(vectors).all():
            return {}
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            return {}
        return dict(zip(keys.tolist(), vectors, strict=True))
    except (ValueError, KeyError, BadZipFile, EOFError, TypeError):
        return {}


def build_index(store: DataStore, name: str) -> tuple[int, int]:
    directory = _directory(store, name)
    path = directory / "vectors-v1.npz"
    texts = _texts(store.catalog().media)
    if not texts:
        raise ValueError("No descriptions available. Run 'miraiq catalog' first.")
    unique = {_digest(text): text for text in texts.values()}
    cached = _read(path)
    missing = [key for key in unique if key not in cached]
    if missing:
        vectors = ENCODERS[name].encode(directory, [unique[key] for key in missing])
        if vectors.shape != (len(missing), 384) or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1, atol=1e-4
        ):
            raise ValueError("Invalid synopsis embeddings. Existing index preserved.")
        cached.update(zip(missing, vectors, strict=True))
    if missing or cached.keys() != unique.keys():
        with atomic_path(path) as temp, temp.open("wb") as out:
            np.savez(out, digests=list(unique), vectors=np.stack([cached[key] for key in unique]))
    return len(texts), len(missing)


def load_index(
    store: DataStore, name: str, media: dict[int, CachedMedia], *, require_complete: bool = False
) -> dict[int, np.ndarray]:
    cached = _read(_directory(store, name) / "vectors-v1.npz")
    texts = _texts(media)
    vectors = {i: cached[key] for i, text in texts.items() if (key := _digest(text)) in cached}
    if not vectors:
        raise ValueError(f"No usable {name} index. Run 'miraiq embed --encoder {name}'.")
    if require_complete and len(vectors) != len(texts):
        raise ValueError(
            f"Incomplete {name} index. Run 'miraiq embed --encoder {name}' before evaluation."
        )
    return vectors


def centered_vectors(vectors: dict[int, np.ndarray], rated_ids: list[int]) -> dict[int, np.ndarray]:
    """Remove the common direction using only the current training history."""
    rated = [vectors[i] for i in rated_ids if i in vectors]
    if len(rated) < 3:
        return vectors
    matrix = np.stack(list(vectors.values())) - np.mean(rated, axis=0)
    norms = np.linalg.norm(matrix, axis=1)
    return {
        i: row / norm for i, row, norm in zip(vectors, matrix, norms, strict=True) if norm > 1e-6
    }
