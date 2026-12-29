"""Offline checks for metric definitions, franchise isolation and repeatability."""

from __future__ import annotations

from math import log2
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from miraiq.cli.main import app
from miraiq.data import DataStore
from miraiq.data.records import CachedMedia, CachedRelation, CachedUserEntry
from miraiq.model.evaluate import evaluate
from miraiq.model.metrics import score_fold, spearman, summarize
from miraiq.model.report import format_comparison
from miraiq.model.splits import franchise_groups, split_history
from sklearn.linear_model import Ridge
from typer.testing import CliRunner


def title(i: int, *relations: tuple[int, str]) -> CachedMedia:
    return CachedMedia(
        id=i,
        title_romaji=str(i),
        average_score=60 + i,
        popularity=i,
        relations=[CachedRelation(id=other, relation_type=kind) for other, kind in relations],
    )


def rating(i: int) -> CachedUserEntry:
    return CachedUserEntry(id=i, media_id=i, status="COMPLETED", score=6 + i % 5)


class MetricTests(TestCase):
    def test_ranking_and_pooling(self):
        first = score_fold("m", 0, 5, np.array([8, 7]), [7, 7], [1, 2, 3, 4], {1, 3})
        second = score_fold("m", 1, 5, np.array([5]), [3], list(range(1, 15)), {11})
        assert first.ndcg is not None
        self.assertAlmostEqual(first.ndcg, 1.5 / (1 + 1 / log2(3)))
        self.assertEqual(second.ndcg, 0)
        summary = summarize([first, second])
        self.assertAlmostEqual(summary["rmse"], (5 / 3) ** 0.5)
        self.assertEqual(summary["mae"], 1)
        self.assertEqual(summary["precision@10"], 2 / 14)
        self.assertEqual(summary["recall@10"], 2 / 3)
        self.assertEqual(summary["recall@20"], 1)
        self.assertEqual(summary["ndcg@10"], first.ndcg / 2)

    def test_undefined_metrics_are_absent(self):
        scores = summarize([score_fold("m", 0, 3, np.array([5]), [5], [1], set())])
        self.assertEqual(scores, {"folds": 1, "rmse": 0, "mae": 0})
        with self.assertRaises(ValueError):
            score_fold("m", 0, 3, np.array([5]), [float("nan")], [], set())

    def test_spearman_ties(self):
        actual = np.array([1, 2, 2, 3])
        self.assertAlmostEqual(spearman(actual, np.array([4, 3, 2, 1])), -(0.9**0.5))
        self.assertIsNone(spearman(actual, np.ones(4)))


class FranchiseTests(TestCase):
    def test_transitive_links_and_unrated_signals(self):
        items = [
            title(1, (77, "SEQUEL")),
            title(2, (77, "PARENT")),
            title(3, (2, "SPIN_OFF")),
            title(4, (1, "CHARACTER")),
            title(5, (1, "ADAPTATION")),
            title(6),
        ]
        groups = franchise_groups({m.id: m for m in items})
        self.assertEqual(groups[1], groups[3])
        self.assertNotEqual(groups[4], groups[1])
        self.assertNotEqual(groups[5], groups[1])
        entries = [rating(i) for i in range(1, 7)]
        entries[1].status = "DROPPED"
        entries[1].score = None
        folds = split_history(entries, groups=groups)
        self.assertEqual(len(folds), 4)
        self.assertEqual(sum(len(f.test) for f in folds), 5)
        for f in folds:
            hidden = {groups[e.media_id] for e in f.test}
            self.assertTrue(hidden.isdisjoint(groups[e.media_id] for e in f.history))
        with self.assertRaisesRegex(ValueError, "distinct"):
            split_history([rating(i) for i in (1, 2, 3)], groups=groups)
        with self.assertRaisesRegex(ValueError, "either"):
            split_history(entries, groups=groups, temporal=True)


class BenchmarkTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = DataStore(temp.name)
        self.store.replace_candidates([title(i) for i in range(1, 25)])
        self.store.save_user_entries("A", [rating(i) for i in range(1, 13)])

    def run_ridge(self, **kwargs):
        return evaluate("A", self.store, models=["ridge"], n_splits=3, **kwargs)

    def test_protocol_and_round_trip(self):
        snapshot = self.run_ridge(franchise=True).snapshot()
        self.store.save_benchmark("A", "first", snapshot)
        previous = self.store.load_benchmark("A", "first")
        self.assertEqual(previous, snapshot)
        repeat = self.run_ridge(franchise=True)
        self.assertEqual(repeat.snapshot(), snapshot)
        self.assertIn("+0.000", format_comparison(repeat, previous))
        self.assertEqual(set(repeat.baseline_summary), {"mean", "popularity", "community"})
        self.assertNotIn("rmse", repeat.baseline_summary["popularity"])
        self.assertNotIn("precision@10", repeat.baseline_summary["mean"])
        for other in (self.run_ridge(), self.run_ridge(franchise=True, random_state=9)):
            with self.assertRaisesRegex(ValueError, "different"):
                format_comparison(other, previous)
        self.store.save_user_entries("A", [rating(i) for i in range(1, 12)])
        with self.assertRaisesRegex(ValueError, "different"):
            format_comparison(self.run_ridge(franchise=True), previous)
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.store.save_benchmark("A", "first", {})
        with self.assertRaises(ValueError):
            self.store.load_benchmark("B", "first")
        with self.assertRaises(ValueError):
            self.store.benchmark_path("A", "../invalid")

    def test_cli_save_and_compare(self):
        args = ["evaluate", "A", "-c", str(self.store.cache_dir), "--franchise", "--seed", "5"]
        runner = CliRunner()
        with patch.dict("miraiq.model.evaluate.REGRESSORS", {"ridge": Ridge}, clear=True):
            first = runner.invoke(app, [*args, "--save", "ref"])
            self.assertEqual(first.exit_code, 0, first.exception)
            result = runner.invoke(app, [*args, "--compare", "ref"])
            self.assertEqual(result.exit_code, 0, result.exception)
            self.assertIn("Current minus saved", result.output)
            self.assertIn("franchise", result.output)
            self.assertNotEqual(runner.invoke(app, [*args, "--temporal"]).exit_code, 0)
