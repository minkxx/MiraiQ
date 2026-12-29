"""Regression tests for offline evaluation and fold isolation."""

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from miraiq.data import DataStore
from miraiq.data.records import CachedMedia, CachedUserEntry
from miraiq.model.evaluate import evaluate
from miraiq.model.regressors import REGRESSORS
from miraiq.model.splits import split_history
from miraiq.model.trainer import TasteModel


def entry(i, score: float | None = 8, day=None, status="COMPLETED"):
    return CachedUserEntry(
        id=i,
        media_id=i,
        score=score,
        status=status,
        completed_at={"year": 2025, "month": 2, "day": day},
    )


def anime(i):
    return CachedMedia(
        id=i, title_romaji=f"Title {i}", season_year=2025 - i, tag_ranks={f"only{i}": 95}
    )


class EvaluationTests(unittest.TestCase):
    def test_time_split_keeps_same_day_together_and_excludes_invalid_dates(self):
        entries = [
            entry(1, day=4),
            entry(2, day=3),
            entry(3, day=4),
            entry(4, day=1),
            entry(5, day=30),
            entry(6),
            entry(7, None, 2, "DROPPED"),
        ]
        fold = split_history(entries, temporal=True, test_size=0.25)[0]
        self.assertEqual([e.media_id for e in fold.history], [4, 2])
        self.assertEqual([e.media_id for e in fold.test], [1, 3])
        with self.assertRaises(ValueError):
            split_history([entry(i) for i in range(5)], temporal=True)

    def test_rated_drop_never_reenters_training(self):
        dropped = entry(5, 3, status="DROPPED")
        entries = [entry(1), entry(2), entry(3), entry(4, None, status="DROPPED"), dropped, dropped]
        folds = split_history(entries, n_splits=3)
        self.assertEqual(sum(len(f.test) for f in folds), 4)
        for fold in folds:
            ids = {e.media_id for e in fold.history}
            self.assertIn(4, ids)
            self.assertTrue(ids.isdisjoint(e.media_id for e in fold.test))

    def test_training_vocabulary_ignores_unseen_titles(self):
        model = TasteModel(regressor_factory=REGRESSORS["ridge"])
        model.train([entry(i) for i in range(5)], [anime(i) for i in range(6)])
        names = model.feature_extractor.get_feature_names()
        self.assertIn("tag_only4", names)
        self.assertNotIn("tag_only5", names)

    def test_recall_is_model_specific_and_excludes_low_scores(self):
        with TemporaryDirectory() as root:
            store = DataStore(root)
            store.replace_candidates([anime(i) for i in range(1, 31)])
            store.save_user_entries(
                "user",
                [
                    entry(1, 6, 1),
                    entry(2, 7, 2),
                    entry(3, 9, 3),
                    entry(4, 3, 4),
                    entry(99),
                    entry(5),
                ],
            )

            def predict(model, media):
                ascending = model._regressor_factory is REGRESSORS["ridge"]
                return [(m.id if ascending else 31 - m.id) / 4 for m in media]

            with patch.object(TasteModel, "predict_batch", predict):
                report = evaluate(
                    "user", store, temporal=True, test_size=0.5, models=["gbr", "ridge"]
                )
            self.assertEqual((report.n_rated, report.undated, report.missing), (4, 1, 1))
            self.assertEqual(report.fold_scores[0].relevant, 1)
            self.assertEqual(report.recall("ridge")[10], 0)
            self.assertEqual(report.recall("gbr")[10], 1)
            assert report.best_model is not None
            self.assertEqual(report.hit_rate_at_n, report.recall(report.best_model))
            self.assertFalse(store.list_available_models("user"))

    def test_fit_failures_are_visible(self):
        with TemporaryDirectory() as root:
            store = DataStore(root)
            store.replace_candidates([anime(i) for i in range(6)])
            store.save_user_entries("user", [entry(i) for i in range(5)])
            with (
                patch.object(TasteModel, "train", side_effect=ValueError("fit failed")),
                self.assertRaisesRegex(ValueError, "fit failed"),
            ):
                evaluate("user", store, models=["ridge"])
