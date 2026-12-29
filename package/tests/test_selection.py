"""Offline checks for automatic selection and persisted model choices."""

from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from miraiq.cli.main import app
from miraiq.data import DataStore
from miraiq.data.records import CachedMedia, CachedUserEntry
from miraiq.model.evaluate import evaluate
from miraiq.model.recommender import load_engine
from miraiq.model.regressors import REGRESSORS, validate_model
from miraiq.model.selection import select_model
from miraiq.model.trainer import TasteModel, train_model
from sklearn.dummy import DummyRegressor
from typer.testing import CliRunner


class SelectionTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = DataStore(temp.name)
        self.media = [
            CachedMedia(
                id=i,
                title_romaji=str(i),
                genres=["Drama" if i % 2 else "Action"],
                season_year=2000 + i,
                format="TV",
            )
            for i in range(1, 21)
        ]
        self.entries = [
            CachedUserEntry(
                id=i,
                media_id=i,
                score=7 + i % 3,
                status="COMPLETED",
                completed_at={"year": 2025, "month": 1, "day": i},
            )
            for i in range(1, 16)
        ]
        self.store.replace_candidates(self.media, requested=20)
        self.store.save_user_entries("user", self.entries)

    def test_auto_selects_lowest_error_and_refits_all_ratings(self):
        candidates = {
            "bad": lambda: DummyRegressor(strategy="constant", constant=1),
            "mean": DummyRegressor,
        }
        with patch.dict(REGRESSORS, candidates, clear=True):
            fitted, metrics = train_model("user", self.store, model_name="auto", personalized=False)
        choice = self.store.training_info("user", "auto")["selection"]
        self.assertEqual(choice["winner"], "mean")
        self.assertEqual(choice["folds"], 5)
        self.assertLess(choice["rmse"]["mean"], choice["rmse"]["bad"])
        self.assertEqual(metrics["cv_rmse"], choice["rmse"]["mean"])
        self.assertEqual(fitted.predict(self.media[-1]), 8)
        self.assertEqual(self.store.list_available_models("user"), ["auto"])

    def test_default_train_and_inspection_share_auto_slot(self):
        runner = CliRunner()
        args = ["user", "-c", str(self.store.cache_dir)]
        with patch.dict(REGRESSORS, {"ridge": REGRESSORS["ridge"]}, clear=True):
            result = runner.invoke(app, ["train", *args])
            self.assertEqual(result.exit_code, 0, result.exception)
            self.assertIn("Selected ridge", result.output)
            self.assertEqual(self.store.training_info("user")["selection"]["winner"], "ridge")
            self.assertTrue(load_engine("user", self.store.cache_dir).recommend())
            for command in (["taste", "user"], ["explain", "user", "16"]):
                result = runner.invoke(app, [*command, "-c", str(self.store.cache_dir)])
                self.assertEqual(result.exit_code, 0, result.exception)

    def test_auto_reselects_when_candidates_change_and_respects_overrides(self):
        runner = CliRunner()
        args = ["recommend", "user", "-c", str(self.store.cache_dir)]
        with patch.dict(REGRESSORS, {"removed": DummyRegressor}, clear=True):
            train_model("user", self.store)
            self.assertEqual(self.store.training_info("user")["selection"]["winner"], "removed")
        with (
            patch.dict(REGRESSORS, {"ridge": REGRESSORS["ridge"]}, clear=True),
            patch("miraiq.model.trainer.select_model", wraps=select_model) as select,
        ):
            for extra in (["--model", "ridge"], [], []):
                result = runner.invoke(app, [*args, *extra])
                self.assertEqual(result.exit_code, 0, result.exception)
            self.assertEqual(select.call_count, 1)
            self.assertEqual(self.store.training_info("user")["selection"]["winner"], "ridge")
            self.assertNotIn("selection", self.store.training_info("user", "ridge"))
            REGRESSORS["added"] = DummyRegressor
            result = runner.invoke(app, args)
            self.assertEqual(result.exit_code, 0, result.exception)
            self.assertEqual(select.call_count, 2)

    def test_auto_scores_agree_with_standalone_evaluation(self):
        candidates = {name: REGRESSORS[name] for name in ("elastic_net", "ridge")}
        with patch.dict(REGRESSORS, candidates, clear=True):
            choice = select_model(self.entries, self.media, {})
            report = evaluate("user", self.store)
        for name in candidates:
            self.assertAlmostEqual(choice["rmse"][name], report.summary[name]["rmse"])

    def test_outer_holdout_never_reaches_selector(self):
        with (
            patch("miraiq.model.evaluate.select_model", wraps=select_model) as select,
            patch.dict(REGRESSORS, {"ridge": REGRESSORS["ridge"]}, clear=True),
        ):
            report = evaluate("user", self.store, models=["auto"], temporal=True)
        train, media, _ = select.call_args.args
        self.assertEqual({e.media_id for e in train}, set(range(1, 13)))
        self.assertEqual({m.id for m in media}, set(range(1, 13)))
        self.assertEqual(report.snapshot()["selections"][0]["winner"], "ridge")
        self.assertFalse(self.store.list_available_models("user"))

    def test_small_profile_fallback_reused_until_inputs_change(self):
        self.store.save_user_entries("user", self.entries[:6])
        args = ["user", "--model", "auto", "--cache-dir", str(self.store.cache_dir)]
        runner = CliRunner()
        with patch("miraiq.model.trainer.select_model", wraps=select_model) as select:
            for _ in range(2):
                result = runner.invoke(app, ["recommend", *args])
                self.assertEqual(result.exit_code, 0, result.exception)
            self.assertEqual(select.call_count, 1)
            self.store.save_user_entries("user", self.entries[:7])
            result = runner.invoke(app, ["recommend", *args])
            self.assertEqual(result.exit_code, 0, result.exception)
            self.assertEqual(select.call_count, 2)
        choice = self.store.training_info("user", "auto")["selection"]
        self.assertEqual(choice, {"winner": "ridge", "folds": 0, "rmse": {}})

    def test_new_models_support_weighted_drops_and_reload(self):
        self.entries[-1].score = None
        self.entries[-1].status = "DROPPED"
        self.store.save_user_entries("user", self.entries[:7] + self.entries[-1:])
        for name in ("extra_trees", "elastic_net", "catboost", "lightgbm", "xgboost"):
            if name not in REGRESSORS:
                continue
            with self.subTest(name=name):
                model, metrics = train_model("user", self.store, model_name=name)
                self.assertEqual(metrics["n_dropped"], 1)
                saved = self.store.load_model("user", name)
                assert saved is not None
                restored = TasteModel.restore(*saved)
                self.assertAlmostEqual(
                    model.predict(self.media[-1]), restored.predict(self.media[-1])
                )

    def test_missing_optional_model_has_install_hint(self):
        with (
            patch.dict(REGRESSORS, {}, clear=True),
            self.assertRaisesRegex(ValueError, "Install catboost"),
        ):
            validate_model("catboost")
