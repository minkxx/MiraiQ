"""Offline synopsis indexing, retrieval and ranking checks."""

from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from miraiq.cli.main import app
from miraiq.data import DataStore
from miraiq.data.records import CachedMedia, CachedUserEntry
from miraiq.model.embeddings import build_index, centered_vectors, clean_description, load_index
from miraiq.model.encoders import ENCODERS, Encoder
from miraiq.model.evaluate import evaluate
from miraiq.model.recommender import RecommendationEngine
from miraiq.model.similarity import similar_watched
from miraiq.model.trainer import train_model
from typer.testing import CliRunner


def anime(i, text):
    return CachedMedia(id=i, title_romaji=str(i), description=text, format="TV")


def vector(i):
    v = np.zeros(384, dtype=np.float32)
    v[i] = 1
    return v


class EmbeddingTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.store = DataStore(root.name)
        self.media = [anime(1, "A<br> B"), anime(2, "A B"), anime(3, None)]
        self.store.replace_candidates(self.media, requested=3)

    def test_cleanup(self):
        self.assertEqual(
            clean_description("<i>Rock</i> &amp; Roll\n(Source: AniList)"), "Rock & Roll"
        )
        self.assertEqual(clean_description(None), "")

    def test_content_cache_reuses_text_and_skips_stale_vectors(self):
        with patch.object(Encoder, "encode", return_value=np.stack([vector(0)])) as encode:
            self.assertEqual(build_index(self.store, "minilm"), (2, 1))
            self.assertEqual(build_index(self.store, "minilm"), (2, 0))
            encode.assert_called_once()
            self.media[0].description = "new synopsis"
            self.store.replace_candidates(self.media)
            vectors = load_index(self.store, "minilm", self.store.catalog().media)
            self.assertEqual(set(vectors), {2})
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                load_index(self.store, "minilm", self.store.catalog().media, require_complete=True)
            self.assertEqual(build_index(self.store, "minilm"), (2, 1))
            self.assertEqual(encode.call_args.args[1], ["new synopsis"])
            with self.assertRaisesRegex(ValueError, "embed --encoder bge"):
                load_index(self.store, "bge", self.store.catalog().media)

    def test_failed_update_keeps_existing_index(self):
        with patch.object(Encoder, "encode", return_value=np.stack([vector(0)])):
            build_index(self.store, "minilm")
        self.store.merge_history({4: anime(4, "missing")})
        with (
            patch.object(Encoder, "encode", return_value=np.zeros((1, 384))),
            self.assertRaises(ValueError),
        ):
            build_index(self.store, "minilm")
        self.assertEqual(set(load_index(self.store, "minilm", self.store.catalog().media)), {1, 2})

    def test_checksum_failure_does_not_publish_download(self):
        with patch("miraiq.model.encoders.httpx.stream") as stream:
            stream.return_value.__enter__.return_value.iter_bytes.return_value = [b"bad"]
            with self.assertRaisesRegex(ValueError, "Checksum"):
                ENCODERS["bge"].asset(self.store.cache_dir, "test.onnx", "invalid")
        self.assertFalse((self.store.cache_dir / "test.onnx").exists())

    def test_center_uses_only_history(self):
        vectors = {i: vector(i) for i in range(5)}
        before = centered_vectors(vectors, [1, 2, 3])
        vectors[4] = vector(1)
        after = centered_vectors(vectors, [1, 2, 3])
        np.testing.assert_allclose(before[0], after[0])
        self.assertAlmostEqual(float(np.linalg.norm(after[0])), 1, places=6)

    def test_semantic_match_without_shared_tags_and_missing_fallback(self):
        entry = CachedUserEntry(id=1, media_id=1, score=9, status="COMPLETED")
        history = [(entry, self.media[0])]
        vectors = {1: vector(1), 2: vector(1)}
        self.assertFalse(similar_watched(self.media[1], history))
        match = similar_watched(self.media[1], history, vectors=vectors)[0]
        self.assertEqual(match["synopsis_similarity"], 1.0)
        self.assertEqual(match["similarity"], 0.4)
        self.assertFalse(similar_watched(self.media[0], history, vectors=vectors))
        self.media[2].genres = self.media[0].genres = ["Sports"]
        self.assertEqual(
            similar_watched(self.media[2], history, vectors=vectors),
            similar_watched(self.media[2], history),
        )

    def test_cli_and_benchmarks_use_same_offline_index(self):
        self.store.replace_candidates([anime(i, str(i)) for i in range(1, 9)], requested=8)
        self.store.save_user_entries(
            "a",
            [
                CachedUserEntry(id=i, media_id=i, score=6 + i % 4, status="COMPLETED")
                for i in range(1, 7)
            ],
        )
        train_model("a", self.store, model_name="ridge")
        with patch.object(
            Encoder, "encode", return_value=np.stack([vector(i % 3) for i in range(8)])
        ):
            result = CliRunner().invoke(app, ["embed", "--cache-dir", str(self.store.cache_dir)])
            self.assertEqual(result.exit_code, 0, result.exception)
        engine = RecommendationEngine(self.store, semantic="minilm")
        engine.load("a", "ridge")
        first = engine.recommend()[0]
        _, score, _, matches = engine.explain(first.media.id)
        self.assertEqual(first.predicted_score, round(score, 2))
        self.assertEqual(first.similar_to, matches[:3])
        self.assertTrue(matches)
        base = evaluate("a", self.store, models=["ridge"])
        semantic = evaluate("a", self.store, models=["ridge"], semantic="minilm")
        self.assertEqual(base.protocol, semantic.protocol)
        self.assertEqual(base.summary["ridge"]["rmse"], semantic.summary["ridge"]["rmse"])
        self.assertIn("minilm", semantic.snapshot()["features"])
