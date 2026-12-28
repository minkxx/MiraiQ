"""Offline end-to-end tests. No user's actual storage is read or modified."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from miraiq.anilist.client import AniListClient
from miraiq.cli.main import app
from miraiq.data import DataStore
from miraiq.data.records import CachedMedia
from miraiq.model.evaluate import evaluate
from miraiq.model.recommender import load_engine
from typer.testing import CliRunner


def anime(i):
    return {
        "id": i,
        "title": {"romaji": f"Title {i}"},
        "genres": ["Drama" if i % 2 else "Action"],
        "averageScore": 70 + i,
        "format": "TV",
        "seasonYear": 2000 + i,
    }


async def response(query, variables):
    if query == AniListClient.USER_QUERY:
        return {
            "User": {"id": 1, "name": "Alice", "mediaListOptions": {"scoreFormat": "POINT_100"}}
        }
    if query == AniListClient.USER_LIST_QUERY:
        entries = [
            {"id": i, "mediaId": i, "status": "COMPLETED", "score": 50 + 5 * i, "media": anime(i)}
            for i in range(1, 9)
        ]
        return {
            "MediaListCollection": {
                "user": {"id": 1, "name": "Alice"},
                "lists": [{"entries": entries}, {"entries": entries[:1]}],
            }
        }
    if query == AniListClient.POPULAR_ANIME_QUERY:
        return {
            "Page": {
                "pageInfo": {
                    "total": 4,
                    "perPage": 50,
                    "currentPage": 1,
                    "lastPage": 1,
                    "hasNextPage": False,
                },
                "media": [anime(1), anime(9), anime(10), dict(anime(11), isAdult=True)],
            }
        }
    raise AssertionError(query)


class Workflow(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = DataStore(self.root)
        self.runner = CliRunner()

    def cli(self, *args):
        result = self.runner.invoke(app, [*args, "-c", str(self.root)])
        if result.exit_code:
            raise AssertionError(result.output) from result.exception
        return result.output

    def test_bootstrap_and_offline_reuse(self):
        with patch.object(AniListClient, "_execute", side_effect=response) as network:
            output = self.cli("recommend", "Alice")
            self.assertEqual(network.await_count, 3)
        self.assertIn("Title 9", output)
        self.assertNotIn("Title 11", output)
        self.assertEqual(self.store.get_cache_info("ALICE")["matched"], 8)
        self.assertEqual(self.store.load_user_entries("Alice")[0].score, 5.5)
        with patch.object(
            AniListClient, "_execute", side_effect=AssertionError("unexpected request")
        ):
            self.assertIn("Title 10", self.cli("recommend", "Alice", "-g", "Action"))
            self.assertIn("Title 9", self.cli("explain", "Alice", "9"))
            self.assertIn("Drama", self.cli("tags", "--genres"))
            self.assertIn("8/8", self.cli("info", "alice"))
            self.cli("train", "Alice", "--model", "ridge")
            self.assertEqual(self.store.list_available_models("alice"), ["gbr", "ridge"])
            self.cli("taste", "Alice", "--model", "ridge")
            report = evaluate("alice", self.store, models=["ridge"], n_splits=2)
            self.assertEqual(len(report.fold_scores), 2)
            engine = load_engine("Alice", self.root, "ridge")
            for result in engine.recommend():
                self.assertEqual(
                    result.predicted_score, round(engine.explain(result.media.id)[1], 2)
                )

    def test_sync_and_catalog_are_independent(self):
        with patch.object(AniListClient, "_execute", side_effect=response):
            self.cli("sync", "Alice")
            first = self.store.load_metadata("Alice")
            self.assertFalse(self.store.catalog().candidates)
            self.cli("train", "Alice")
            self.cli("fetch-catalog", "-n", "2")
            self.assertEqual(first.synced_at, self.store.load_metadata("Alice").synced_at)
            self.assertEqual(self.store.catalog().candidates, [1, 9])
            self.assertEqual(self.store.get_cache_info("Alice")["matched"], 8)
            self.assertEqual(self.store.get_cache_info("Bob")["matched"], 0)
            self.assertFalse(self.store.user_path("Bob").exists())
            self.store.save_user_entries("Bob", [])
            self.cli("clear", "Alice", "--yes")
            self.assertTrue(self.store.cache_exists("Bob"))
            self.assertFalse(self.store.cache_exists("Alice"))
            self.assertEqual(self.store.catalog().candidates, [1, 9])

    def test_original_catalog_and_paths(self):
        self.store.catalog_path.write_text('[{"id":1,"title_romaji":"Old"}]')
        self.assertEqual(self.store.catalog().candidates, [1])
        self.store.replace_candidates([CachedMedia(id=2, title_romaji="New")])
        self.assertEqual(self.store.catalog().candidates, [2])
        self.assertEqual(self.store.catalog().media[1].display_title, "Old")
        with patch.dict(os.environ, {"MIRAIQ_CACHE_DIR": str(self.root)}):
            self.assertEqual(DataStore().cache_dir, self.root)
            self.assertEqual(DataStore(self.root / "other").cache_dir, self.root / "other")
        for invalid in ("..", "a/b", "", "/tmp"):
            with self.assertRaises(ValueError):
                self.store.clear_user_cache(invalid)

    def test_failed_catalog_refresh_preserves_snapshot(self):
        self.store.replace_candidates([CachedMedia(id=4, title_romaji="Existing")])
        original = self.store.catalog_path.read_bytes()
        first = {
            "Page": {
                "pageInfo": {
                    "total": 60,
                    "perPage": 50,
                    "currentPage": 1,
                    "lastPage": 2,
                    "hasNextPage": True,
                },
                "media": [anime(12)],
            }
        }
        with patch.object(AniListClient, "_execute", side_effect=[first, {}]):
            result = self.runner.invoke(app, ["catalog", "-c", str(self.root)])
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(self.store.catalog_path.read_bytes(), original)

    def test_failed_model_write_keeps_previous_model(self):
        self.store.save_model("Alice", {"original": True}, ["a"])

        def broken_save(model, path):
            path.write_bytes(b"incomplete")
            raise OSError("interrupted")

        with patch("joblib.dump", side_effect=broken_save), self.assertRaises(OSError):
            self.store.save_model("Alice", {}, ["b"])
        self.assertEqual(self.store.load_model("Alice"), ({"original": True}, ["a"]))

    def test_refresh_reuses_candidates(self):
        with patch.object(AniListClient, "_execute", side_effect=response) as network:
            self.cli("recommend", "Alice", "--model", "ridge")
            network.reset_mock()
            self.cli("recommend", "Alice", "--refresh", "--model", "ridge")
            self.assertEqual(network.await_count, 2)
            self.assertEqual(self.store.catalog().candidates, [1, 9, 10])
