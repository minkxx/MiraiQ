"""Empirical confidence must be based on held-out estimates and survive reload."""

from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from miraiq.data import DataStore
from miraiq.data.records import CachedMedia, CachedUserEntry
from miraiq.model.calibration import calibrate, estimate
from miraiq.model.evaluate import evaluate
from miraiq.model.recommender import load_engine
from miraiq.model.regressors import REGRESSORS
from miraiq.model.trainer import train_model
from sklearn.dummy import DummyRegressor


class CalibrationTests(TestCase):
    def test_small_sample_and_tied_estimates(self):
        self.assertIsNone(estimate(calibrate([8] * 29, [8] * 29), 8))
        bands = calibrate([7] * 80 + [5] * 20, [8] * 100)
        self.assertEqual(len(bands), 1)
        high, low = estimate(bands, 9), estimate(bands, 1)
        assert high is not None and low is not None
        self.assertEqual(high["within_one"], 0.8)
        self.assertEqual(high["high"], 10)
        self.assertEqual(low["low"], 0)

    def test_error_depends_on_rating_band(self):
        bands = calibrate([1] * 30 + [5] * 30 + [6] * 30, [2] * 30 + [5] * 30 + [9] * 30)
        self.assertEqual(len(bands), 3)
        high, low = estimate(bands, 9), estimate(bands, 2)
        assert high is not None and low is not None
        self.assertEqual(low["within_one"], 1)
        self.assertEqual(high["within_one"], 0)
        self.assertEqual(high["low"], 6)

    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.store = DataStore(root.name)
        self.media = [
            CachedMedia(id=i, title_romaji=str(i), format="TV", genres=["Drama"])
            for i in range(1, 54)
        ]
        self.store.replace_candidates(self.media, requested=53)
        entries = [
            CachedUserEntry(id=i, media_id=i, status="COMPLETED", score=5 + i % 4)
            for i in range(1, 51)
        ]
        entries.append(CachedUserEntry(id=51, media_id=51, status="DROPPED", score=None))
        self.store.save_user_entries("u", entries)

    def test_confidence_uses_rated_titles_and_survives_reload(self):
        for personalized in (True, False):
            model, _ = train_model("u", self.store, model_name="ridge", personalized=personalized)
            self.assertEqual(sum(b["count"] for b in model.calibration), 50)
            engine = load_engine("u", self.store.cache_dir, "ridge")
            self.assertEqual(model.calibration, engine.loaded_model.calibration)
            results = engine.recommend()
            self.assertEqual([r.rank for r in results], [1, 2])
            first = results[0]
            raw, confidence = model.predict_with_confidence(first.media)
            self.assertEqual(first.rating_estimate, round(raw, 2))
            self.assertEqual(first.to_dict()["rating_interval"]["within_one"], confidence)
            self.assertEqual(
                model.predict_batch_with_confidence([first.media]), [(raw, confidence)]
            )
            self.assertEqual(round(engine.explain(first.media.id)[1], 2), first.predicted_score)

    def test_auto_validates_against_outer_ratings(self):
        with patch.dict(REGRESSORS, {"dummy": DummyRegressor}, clear=True):
            report = evaluate("u", self.store, models=["auto"])
        self.assertEqual(report.snapshot()["calibration"]["count"], 50)
        for choice in report.selections:
            self.assertEqual(sum(b["count"] for b in choice["calibration"]), 40)
