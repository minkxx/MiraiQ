"""Adaptive weights, fallback and persistence with no network access."""

from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from miraiq.cli.main import app
from miraiq.data import DataStore
from miraiq.data.records import CachedMedia, CachedUserEntry
from miraiq.model.ensemble import choose_blend
from miraiq.model.recommender import load_engine
from miraiq.model.regressors import REGRESSORS
from miraiq.model.selection import needs_selection
from miraiq.model.trainer import train_model
from sklearn.dummy import DummyRegressor
from typer.testing import CliRunner


class EnsembleTests(TestCase):
    def test_weights_follow_the_user(self):
        predictions = np.tile([4.0, 8.0], (50, 1))
        for target in (5.0, 7.0):
            choice = choose_blend(
                ["low", "high"], predictions, np.full(50, target), np.arange(50) % 5, 1.0
            )
            self.assertEqual(choice["weights"]["high"], (target - 4) / 4)
            self.assertEqual(sum(choice["weights"].values()), 1.0)
            self.assertEqual(choice["ensemble_rmse"], 0.0)

    def test_rejects_small_histories_and_unstable_blends(self):
        for n in (20, 50):
            targets = np.full(n, 6.0) if n == 20 else np.repeat([4.0, 8.0], 25)
            choice = choose_blend(
                ["low", "high"], np.tile([4.0, 8.0], (n, 1)), targets, np.arange(n) // (n // 2), 2.9
            )
            self.assertFalse(choice)

    def test_auto_refits_and_reloads_without_reselection(self):
        with (
            TemporaryDirectory() as root,
            patch.dict(
                REGRESSORS,
                {
                    "low": lambda: DummyRegressor(strategy="constant", constant=4),
                    "high": lambda: DummyRegressor(strategy="constant", constant=8),
                },
                clear=True,
            ),
        ):
            store = DataStore(root)
            media = [
                CachedMedia(id=i, title_romaji=f"Title {i}", format="TV") for i in range(1, 43)
            ]
            store.replace_candidates(media, requested=len(media))
            entries = [
                CachedUserEntry(id=i, media_id=i, score=6, status="COMPLETED") for i in range(1, 41)
            ]
            entries.append(CachedUserEntry(id=41, media_id=41, score=None, status="DROPPED"))
            store.save_user_entries("u", entries)
            runner = CliRunner()
            result = runner.invoke(app, ["train", "u", "--classic", "-c", root])
            self.assertEqual(result.exit_code, 0, result.exception)
            self.assertIn("Selected ensemble", result.output)
            choice = store.training_info("u")["selection"]
            self.assertEqual(choice["weights"], {"low": 0.5, "high": 0.5})
            self.assertFalse(needs_selection(choice))
            self.assertTrue(needs_selection({**choice, "strategy": 1}))
            with patch(
                "miraiq.workflow.train_model", side_effect=AssertionError("unexpected retrain")
            ):
                result = runner.invoke(app, ["recommend", "u", "-c", root])
                self.assertEqual(result.exit_code, 0, result.exception)
            self.assertAlmostEqual(load_engine("u", root).loaded_model.predict(media[-1]), 6.0)
            fixed, _ = train_model("u", store, model_name="low", personalized=False)
            self.assertEqual(fixed.predict(media[-1]), 4.0)
            self.assertEqual(store.training_info("u")["selection"], choice)

    def test_personalized_ensemble_restores_rating_scale_after_blending(self):
        with (
            TemporaryDirectory() as root,
            patch.dict(
                REGRESSORS,
                {
                    "low": lambda: DummyRegressor(strategy="constant", constant=-1),
                    "high": lambda: DummyRegressor(strategy="constant", constant=1),
                },
                clear=True,
            ),
        ):
            store = DataStore(root)
            media = [CachedMedia(id=i, title_romaji=str(i)) for i in range(1, 32)]
            store.replace_candidates(media, requested=31)
            store.save_user_entries(
                "u",
                [
                    CachedUserEntry(id=i, media_id=i, score=8, status="COMPLETED")
                    for i in range(1, 31)
                ],
            )
            model, metrics = train_model("u", store)
            self.assertEqual(metrics["selection"]["winner"], "ensemble")
            self.assertEqual(metrics["cv_rmse"], 0)
            self.assertEqual(model.predict(media[-1]), 8)
            self.assertEqual(load_engine("u", root).explain(31)[1], 8)
