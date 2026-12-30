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
            {"id": i, "mediaId": i, "status": "COMPLETED", "score": 5 + 0.5 * i, "media": anime(i)}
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

    def test_profile_artwork_and_profile_only_refresh(self):
        payload = {
            "MediaListCollection": {
                "user": {
                    "id": 1,
                    "name": "Alice",
                    "avatar": {"medium": "avatar-medium"},
                    "bannerImage": "banner",
                },
                "lists": [],
            }
        }
        with patch.object(AniListClient, "_execute", return_value=payload) as network:
            self.cli("sync", "Alice")
            self.assertEqual(network.await_count, 1)
        self.assertIn("avatar-medium", self.cli("info", "Alice"))
        before = self.store.load_metadata("Alice")
        assert before is not None
        self.assertEqual(before.banner_url, "banner")
        user = {"id": 1, "name": "Alice", "avatar": {"large": "avatar-new"}}
        with patch.object(AniListClient, "_execute", return_value={"User": user}):
            self.cli("sync", "Alice", "--profile-only")
        after = self.store.load_metadata("Alice")
        assert after is not None
        self.assertEqual(after.synced_at, before.synced_at)
        self.assertEqual(after.avatar_url, "avatar-new")
        self.assertIsNone(after.banner_url)

    def test_bootstrap_and_offline_reuse(self):
        with patch.object(AniListClient, "_execute", side_effect=response) as network:
            output = self.cli("recommend", "Alice")
            self.assertEqual(network.await_count, 2)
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
            self.assertEqual(self.store.list_available_models("alice"), ["auto", "ridge"])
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
            after = self.store.load_metadata("Alice")
            assert first is not None and after is not None
            self.assertEqual(first.synced_at, after.synced_at)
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
            self.assertEqual(network.await_count, 1)
            self.assertEqual(self.store.catalog().candidates, [1, 9, 10])

    def test_expand_legacy_pool_once_and_honor_explicit_limit(self):
        self.store.replace_candidates([CachedMedia(id=1, title_romaji="Existing")])
        with patch.object(AniListClient, "_execute", side_effect=response) as network:
            self.cli("recommend", "Alice", "--model", "ridge")
            self.assertEqual(self.store.catalog().candidates, [1, 9, 10])
            self.cli("recommend", "Alice", "--model", "ridge")
            self.assertEqual(network.await_count, 2)
            self.cli("catalog", "-n", "2")
            self.cli("recommend", "Alice", "--model", "ridge")
            self.assertEqual(network.await_count, 3)
            self.assertEqual(self.store.catalog().candidates, [1, 9])

    def test_repair_missing_ratings_once(self):
        with patch.object(AniListClient, "_execute", side_effect=response):
            self.cli("recommend", "Alice", "--model", "ridge")
        catalog = self.store.catalog()
        del catalog.media[5]
        catalog.save(self.store.catalog_path)

        async def partial(query, variables):
            payload = await response(query, variables)
            payload["MediaListCollection"]["lists"][0]["entries"][4]["media"] = None
            return payload

        with patch.object(AniListClient, "_execute", side_effect=partial) as network:
            self.cli("recommend", "Alice", "--model", "ridge")
            metadata = self.store.load_metadata("Alice")
            assert metadata is not None
            self.assertEqual(metadata.missing_ratings, [5])
            self.cli("recommend", "Alice", "--model", "ridge")
            self.assertEqual(network.await_count, 1)
        with patch.object(AniListClient, "_execute", side_effect=response):
            self.cli("sync", "Alice")
        self.assertEqual(self.store.get_cache_info("Alice")["matched"], 8)

    def test_empty_or_malformed_sync_protects_existing_list(self):
        with patch.object(AniListClient, "_execute", side_effect=response):
            self.cli("sync", "Alice")
        saved = self.store.load_user_entries("Alice")
        for entries in (
            [],
            [{"id": 1, "mediaId": 2, "media": anime(1)}],
            [{"id": 2, "mediaId": 2, "score": 150}],
        ):
            payload = {
                "MediaListCollection": {
                    "user": {"id": 1, "name": "Alice"},
                    "lists": [{"entries": entries}],
                }
            }
            with patch.object(AniListClient, "_execute", return_value=payload):
                result = self.runner.invoke(app, ["sync", "Alice", "-c", str(self.root)])
            self.assertNotEqual(result.exit_code, 0)
            self.assertEqual(saved, self.store.load_user_entries("Alice"))

    def test_updated_rating_retrains_only_once_with_original_settings(self):
        with patch.object(AniListClient, "_execute", side_effect=response):
            self.cli("sync", "Alice")
            self.cli("catalog")
        self.cli("train", "Alice", "--model", "ridge", "--include-format")
        before = self.store.training_info("Alice", "ridge")
        self.assertTrue(before["settings"]["include_format"])
        entries = self.store.load_user_entries("Alice")
        entries[0].score = 10
        self.store.save_user_entries("Alice", entries)
        from miraiq.model.trainer import train_model

        with patch("miraiq.workflow.train_model", wraps=train_model) as train:
            self.cli("recommend", "Alice", "--model", "ridge")
            self.cli("recommend", "Alice", "--model", "ridge")
            self.assertEqual(train.call_count, 1)
        after = self.store.training_info("Alice", "ridge")
        self.assertEqual(before["settings"], after["settings"])
        self.assertNotEqual(before["signature"], after["signature"])

    def test_offline_legacy_pool_still_works(self):
        import httpx

        with patch.object(AniListClient, "_execute", side_effect=response):
            self.cli("sync", "Alice")
        self.store.replace_candidates([CachedMedia(id=9, title_romaji="Old candidate")])
        with (
            patch.object(AniListClient, "_execute", side_effect=httpx.ConnectError("offline")),
            self.assertWarnsRegex(UserWarning, "existing candidates"),
        ):
            self.assertIn("Old candidate", self.cli("recommend", "Alice", "--model", "ridge"))
