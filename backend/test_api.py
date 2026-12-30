"""Exercise the HTTP interface with the same offline AniList fixture as the CLI."""

import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from miraiq.anilist.client import AniListClient
from miraiq.data import DataStore

from backend.app import create_app
from package.tests.test_workflow import response

USER = "/users/Alice"


class ApiTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.store = DataStore(root.name)
        app = create_app(self.store)
        app.testing = True
        self.client = app.test_client()
        env = patch.dict(os.environ, {"NO_PROXY": "*", "no_proxy": "*"})
        env.start()
        self.addCleanup(env.stop)
        network = patch.object(AniListClient, "_execute", side_effect=response)
        self.network = network.start()
        self.addCleanup(network.stop)

    def call(self, path, body=None, status=200):
        method = self.client.get if body is None else self.client.post
        result = method("/api/v1" + path, json=body)
        self.assertEqual(result.status_code, status, result.data)
        self.assertNotIn(b"NaN", result.data)
        return result.get_json()

    def test_discovery(self):
        result = self.call(USER + "/recommend", {})
        self.assertEqual((result["model"], result["count"]), ("auto", 2))
        self.assertEqual(self.call(USER + "/explain/9")["title"], "Title 9")
        self.call(USER + "/feedback", {"anime_id": 9, "action": "hide"})
        self.assertEqual(self.call(USER + "/recommend", {})["count"], 1)
        self.call(USER + "/feedback", {"anime_id": 9, "action": "undo"})
        self.assertEqual(self.call(USER + "/recommend", {"similar_to": 1})["count"], 2)
        self.assertEqual(self.network.await_count, 2)

    def test_saved_feedback(self):
        path = USER + "/feedback"
        self.call(USER + "/recommend", {})
        self.call(path, {"anime_id": 9, "action": "more"})
        self.call(path, {"anime_id": 1, "action": "hide"})
        items = {item["id"]: item for item in self.call(path)["items"]}
        self.assertEqual(items[9]["display_title"], "Title 9")
        self.assertEqual(items[9]["action"], "more")
        self.assertEqual(self.call("/users/Other/feedback")["items"], [])
        self.call(path, {"anime_id": 9, "action": "undo"})
        self.assertEqual(self.call(path)["items"], [items[1]])

    def test_matches_include_cached_covers(self):
        self.call(USER + "/recommend", {})
        catalog = self.store.catalog()
        for media in catalog.media.values():
            media.cover_image = f"https://example.org/{media.id}.jpg"
        catalog.save(self.store.catalog_path)
        matches = self.call(USER + "/explain/9")["matches"]
        self.assertTrue(matches)
        for match in matches:
            media = catalog.media[match["watched_media_id"]]
            self.assertEqual(match["watched_cover_image"], media.cover_image)
        self.assertEqual(self.network.await_count, 2)

    def test_cached_profiles_and_refresh(self):
        self.call(USER + "/sync", {})
        self.network.side_effect = None
        self.network.return_value = {
            "User": {"id": 1, "name": "Alice", "avatar": {"large": "a"}, "bannerImage": "b"}
        }
        result = self.call(USER + "/sync", {"profile_only": True})
        self.assertEqual(result["banner_url"], "b")
        profiles = self.call("/profiles?user=Alice&user=Bob")
        self.assertEqual(profiles["Alice"], {"avatar_url": "a", "banner_url": "b"})
        self.assertIsNone(profiles["Bob"]["avatar_url"])
        self.assertEqual(self.call(USER + "/info")["avatar_url"], "a")
        self.assertEqual(self.network.await_count, 2)
        self.call(USER + "/sync", {"profile_only": True, "force": True}, 400)

    def test_training(self):
        self.assertEqual(self.call(USER + "/sync", {})["total_user_entries"], 8)
        self.assertEqual(self.call(USER + "/train", {})["model"], "auto")
        self.call(USER + "/taste?top=1")
        self.call(USER + "/train", {"model_name": "ridge"})
        self.call(USER + "/taste/ridge")
        self.assertEqual(self.call(USER + "/models")["models"], ["auto", "ridge"])
        self.assertEqual(self.call(USER + "/recommend", {"model": "ridge"})["model"], "ridge")
        options = {"models": ["ridge"], "n_splits": 2}
        self.call(USER + "/evaluate", dict(options, save="first"))
        info = self.call(USER + "/info")
        self.assertIn("ridge", info["installed_models"])
        self.assertEqual(info["benchmarks"], ["first"])
        self.assertEqual(self.store.list_benchmarks("Bob"), [])
        report = self.call(USER + "/evaluate", dict(options, compare="first"))
        self.assertTrue(report["comparison"])

    def test_management(self):
        self.call("/health")
        self.call("/catalog", {})
        self.assertEqual(self.call("/tags?genres=true&search=dr")["labels"], ["Drama"])
        with patch("backend.api.manage.build_index", return_value=(3, 2)) as build:
            self.assertEqual(self.call("/embed", {"encoder": "bge"})["new"], 2)
            build.assert_called_once_with(self.store, "bge")
        self.call(USER + "/sync", {})
        for body in ({}, {"yes": False}, {"yes": "false"}):
            self.call(USER + "/clear", body, 400)
        self.assertTrue(self.call(USER + "/info")["exists"])
        self.call(USER + "/clear", {"yes": True})
        info = self.call(USER + "/info")
        self.assertFalse(info["exists"])
        self.assertTrue(info["global_catalog"])

    def test_invalid_options_before_sync(self):
        for body in ({"seed": 1}, {"model": "nope"}, {"limit": 0}, {"cache_dir": "/tmp"}):
            self.call(USER + "/recommend", body, 400)
        self.network.assert_not_called()
