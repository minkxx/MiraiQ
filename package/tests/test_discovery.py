"""Discovery modes and implicit and explicit signals, using isolated offline stores."""

import asyncio
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from miraiq.anilist.client import AniListClient
from miraiq.anilist.sync import SyncEngine
from miraiq.cli.main import app
from miraiq.data import DataStore
from miraiq.data.records import CachedMedia, CachedUserEntry, RecommendationResult
from miraiq.model.discovery import activity_change, discover, diversify, signals
from miraiq.model.filters import RecommendationFilters
from miraiq.model.recommender import load_engine
from miraiq.model.trainer import train_model
from typer.testing import CliRunner


def anime(i, genre="Action"):
    return CachedMedia(
        id=i,
        title_romaji=f"Show {i}",
        genres=[genre],
        format="TV",
        popularity=1000 if i == 8 else 10,
        trending=100 if i == 8 else 1,
    )


class DiscoveryTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.store = DataStore(root.name)
        self.store.replace_candidates([anime(8), anime(9, "Drama"), anime(10)], requested=3)
        self.store.merge_history({i: anime(i) for i in range(1, 8)})
        self.entries = [
            CachedUserEntry(id=i, media_id=i, status="COMPLETED", score=5 + i % 3)
            for i in range(1, 7)
        ]
        self.entries.append(CachedUserEntry(id=7, media_id=7, status="PLANNING"))
        self.store.save_user_entries("u", self.entries)
        train_model("u", self.store, model_name="ridge")

    def engine(self):
        return load_engine("u", self.store.cache_dir, "ridge")

    def test_feedback_persists_independently_and_undo_restores(self):
        runner = CliRunner()

        def feedback(action):
            result = runner.invoke(
                app, ["feedback", "u", "8", action, "-c", str(self.store.cache_dir)]
            )
            self.assertEqual(result.exit_code, 0, result.exception)

        before = self.engine().explain(10)[1]
        feedback("more")
        self.assertGreater(self.engine().explain(10)[1], before)
        feedback("hide")
        engine = self.engine()
        self.assertLess(engine.explain(10)[1], before)
        self.assertNotIn(8, [r.media.id for r in engine.recommend()])
        self.assertEqual(self.store.feedback("other"), {})
        self.store.save_user_entries("u", self.entries)
        self.assertEqual(self.store.feedback("u"), {8: "hide"})
        feedback("undo")
        self.assertEqual(self.engine().explain(10)[1], before)

    def test_planning_outside_pool_and_similar_exclusion(self):
        engine = self.engine()
        self.assertEqual(
            [r.media.id for r in engine.recommend(RecommendationFilters(mode="planning"))], [7]
        )
        items = engine.recommend(RecommendationFilters(mode="similar", similar_to=8))
        self.assertEqual(items[0].media.id, 10)
        self.assertNotIn(8, [r.media.id for r in items])
        with self.assertRaises(ValueError):
            engine.recommend(RecommendationFilters(mode="similar", similar_to=999))

    def test_mode_order_and_seed(self):
        results = [
            RecommendationResult(
                media=m,
                predicted_score=8,
                community_score=7,
                score_difference=1,
                similar_to=[{"similarity": s}],
            )
            for m, s in [(anime(8), 0.9), (anime(9, "Drama"), 0.1)]
        ]

        def order(mode):
            filters = RecommendationFilters(mode=mode, seed=7)
            return [r.media.id for r in discover(results, filters, None, {}, None)]

        for mode in ("trending", "comfort", "for-you"):
            self.assertEqual(order(mode), [8, 9])
        for mode in ("different", "hidden-gems"):
            self.assertEqual(order(mode), [9, 8])
        self.assertEqual(order("surprise"), order("surprise"))

    def test_diversity_preserves_leader_and_penalizes_franchises(self):
        items = [anime(1), anime(2, "Drama"), anime(3)]
        scores = [9, 8.9, 8.8]
        groups = {1: 1, 2: 1, 3: 3}
        self.assertEqual(diversify(items, scores, 3, 0, groups), [0, 1, 2])
        self.assertEqual(diversify(items, scores, 3, 0.5, groups), [0, 2, 1])

    def test_implicit_signals_never_promote_drops(self):
        self.entries[0].repeat = 2
        self.entries[1].favourite = True
        self.entries[2].status = "DROPPED"
        self.entries[2].repeat = 2
        sources = signals(self.entries, self.store.catalog().media, {})
        self.assertEqual([m.id for m, _ in sources], [1, 2, 7])
        self.assertGreater(activity_change(anime(10), sources), 0)

    def test_sync_captures_favourites_across_pages(self):
        first = {
            "MediaListCollection": {
                "user": {
                    "id": 1,
                    "name": "u",
                    "favourites": {
                        "anime": {"nodes": [{"id": 1}], "pageInfo": {"hasNextPage": True}}
                    },
                },
                "lists": [
                    {
                        "entries": [
                            {
                                "id": 2,
                                "mediaId": 2,
                                "status": "COMPLETED",
                                "repeat": 3,
                                "media": {"id": 2, "title": {"romaji": "Two"}, "trending": 70},
                            }
                        ]
                    }
                ],
            }
        }
        last = {
            "User": {
                "favourites": {"anime": {"nodes": [{"id": 2}], "pageInfo": {"hasNextPage": False}}}
            }
        }
        with patch.object(AniListClient, "_execute", side_effect=[first, last]):
            asyncio.run(SyncEngine(self.store).sync_user("u"))
        entry = self.store.load_user_entries("u")[0]
        self.assertTrue(entry.favourite)
        self.assertEqual(entry.repeat, 3)
        self.assertEqual(self.store.catalog().media[2].trending, 70)

    def test_cli_modes_obey_filters_and_exclude_reference(self):
        args = ["recommend", "u", "--model", "ridge", "-c", str(self.store.cache_dir)]
        runner = CliRunner()
        result = runner.invoke(app, [*args, "--similar-to", "8", "-g", "Action"])
        self.assertEqual(result.exit_code, 0, result.exception)
        self.assertIn("Show 10", result.output)
        self.assertNotIn("Show 8", result.output)
        self.assertNotIn("Show 9", result.output)
        conflict = runner.invoke(app, [*args, "--mode", "planning", "--no-planning"])
        self.assertIsInstance(conflict.exception, ValueError)

    def test_benchmarks_ignore_live_feedback(self):
        from miraiq.model.evaluate import evaluate

        for i in range(1, 7):
            self.entries[i - 1].score = 9 if i % 2 else 6
        self.store.save_user_entries("u", self.entries)
        self.store.replace_candidates([anime(i) for i in range(1, 11)], requested=10)

        def snapshot():
            return evaluate("u", self.store, models=["ridge"], diversity=0.35).snapshot()

        baseline = snapshot()
        self.assertIn("ridge", baseline["variety"])
        self.store.set_feedback("u", 1, "hide")
        self.assertEqual(snapshot(), baseline)
