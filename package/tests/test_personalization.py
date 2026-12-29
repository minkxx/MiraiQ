"""The personalized feature path must stay isolated, stable and reversible."""

from __future__ import annotations

from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from miraiq.cli.main import app
from miraiq.data import DataStore
from miraiq.data.records import CachedMedia, CachedUserEntry
from miraiq.model.features import FeatureExtractor
from miraiq.model.profile import PreferenceProfile, RatingScale
from miraiq.model.recommender import load_engine
from miraiq.model.samples import build_samples, training_signature
from miraiq.model.similarity import adjusted_score
from miraiq.model.trainer import train_model
from typer.testing import CliRunner


def make_history():
    entries = [
        CachedUserEntry(
            id=i,
            media_id=i,
            score=9 if i % 2 else 7,
            status="COMPLETED",
            completed_at={"year": 2025, "month": i, "day": 1},
        )
        for i in range(1, 11)
    ]
    media = {
        i: CachedMedia(
            id=i,
            title_romaji=f"Title {i}",
            genres=["Sci-Fi", "Mystery"] if i % 2 else ["Drama"],
            main_studios=["A" if i % 2 else "B"],
            tag_ranks={"Time": 90 if i % 2 else 10, "Rare": 80 if i == 1 else 0},
            episodes=12,
            duration=24,
            popularity=1000,
            favourites=100,
            average_score=70 + i,
        )
        for i in range(1, 13)
    }
    return entries, media


class PersonalizationTests(TestCase):
    def setUp(self):
        self.entries, self.media = make_history()

    def test_normalization_round_trip_and_missing_metadata(self):
        scale = RatingScale.fit(self.entries, self.media, True)
        self.assertEqual((scale.mean, scale.spread), (8, 1))
        for item in (self.media[3], CachedMedia(id=100, title_romaji="Unknown")):
            for score in (1, 7.5, 10):
                self.assertAlmostEqual(scale.restore(scale.normalize(score, item), item), score)
        no_metadata = RatingScale.fit(self.entries, self.media, False)
        self.assertEqual(no_metadata.baseline(self.media[5]), 8)
        for e in self.entries:
            e.score = 6.5
        flat = RatingScale.fit(self.entries, self.media, True)
        self.assertGreater(flat.spread, 0)
        self.assertEqual(flat.relative(6.5), 0)

    def test_training_features_never_see_own_rating(self):
        def samples():
            return build_samples(self.entries, list(self.media.values()), FeatureExtractor(), 5)

        original = samples()
        self.entries[0].score = 1
        changed = samples()
        np.testing.assert_array_equal(original.vectors[0], changed.vectors[0])
        self.assertNotEqual(original.scores[0], changed.scores[0])
        self.assertFalse(np.array_equal(original.vectors[1:], changed.vectors[1:]))

    def test_profile_direction_shrinkage_and_dates(self):
        profile = PreferenceProfile.fit(self.entries, self.media, 50, True)
        self.assertGreater(profile.affinity["tag", "Time"], profile.affinity["tag", "Rare"])
        self.assertGreater(profile.affinity["pair", "Mystery + Sci-Fi"], 0)
        self.assertLess(profile.affinity["studio", "B"], 0)
        self.assertEqual(profile.vector(CachedMedia(id=14, title_romaji="Unknown")), [0] * 5)
        self.assertGreater(profile.vector(self.media[1])[-1], 0)
        for e in self.entries:
            e.completed_at = None
        undated = PreferenceProfile.fit(self.entries, self.media, 50, True)
        self.assertEqual(undated.affinity, profile.affinity)
        self.assertEqual(undated.vector(self.media[1])[-1], 0)

    def test_metadata_and_observed_interactions(self):
        self.media[11].genres = ["Horror", "Music"]
        extractor = FeatureExtractor()
        data = build_samples(self.entries, list(self.media.values()), extractor, 5)
        names = extractor.get_feature_names()
        self.assertIn("genre_Mystery_x_Sci-Fi", names)
        self.assertNotIn("genre_Horror_x_Music", names)
        self.assertEqual(data.vectors[0, names.index("genre_Mystery_x_Sci-Fi")], 1)
        self.assertAlmostEqual(data.vectors[0, names.index("favourite_ratio")], 0.1)
        self.assertEqual(data.vectors.shape[1], len(names) + len(PreferenceProfile.NAMES))
        self.assertTrue(np.isfinite(data.vectors).all())

    def test_unrated_drops_do_not_define_personal_scale(self):
        drop = CachedUserEntry(id=11, media_id=11, status="DROPPED")
        samples = build_samples(
            [*self.entries, drop], list(self.media.values()), FeatureExtractor(), 5
        )
        assert samples.profile is not None
        self.assertEqual(samples.profile.scale.mean, 8)
        self.assertAlmostEqual(
            samples.profile.scale.restore(samples.scores[-1], self.media[11]), 7, places=5
        )
        self.assertLess(samples.weights[-1], 0.3)
        drop.score = 4
        samples = build_samples(
            [*self.entries, drop], list(self.media.values()), FeatureExtractor(), 5
        )
        self.assertEqual(samples.weights[-1], 1)
        self.assertEqual(samples.rated, 11)

    def test_similarity_depends_on_personal_scale(self):
        profile = PreferenceProfile.fit(self.entries, self.media, 50, True)
        matches = [{"similarity": 1.0, "watched_score": 7.0}]
        self.assertLess(adjusted_score(7, matches, profile), 7)
        self.assertGreater(adjusted_score(7, matches), 7)
        for e in self.entries:
            assert e.score is not None
            e.score -= 2
        other = PreferenceProfile.fit(self.entries, self.media, 50, True)
        self.assertGreater(adjusted_score(7, matches, other), 7)
        self.assertEqual(adjusted_score(10, matches, other), 10)
        self.assertEqual(adjusted_score(5, [], profile), 5)

    def test_only_personalized_signatures_use_dates_and_favourites(self):
        def signature(personal):
            return training_signature(self.entries, self.media, personalized=personal)

        old, new = signature(False), signature(True)
        self.entries[0].completed_at = None
        self.assertNotEqual(signature(True), new)
        newer = signature(True)
        self.media[1].favourites = 50
        self.assertNotEqual(signature(True), newer)
        self.assertEqual(signature(False), old)

    def test_reload_and_refresh_both_modes(self):
        with TemporaryDirectory() as root:
            store = DataStore(root)
            store.replace_candidates(list(self.media.values()), requested=12)
            store.save_user_entries("A", self.entries)
            for personalized in (True, False):
                model, metrics = train_model(
                    "A", store, model_name="ridge", personalized=personalized
                )
                self.assertEqual(model.fitted_pipeline.n_features_in_, metrics["n_features"])
                loaded = load_engine("A", root, "ridge")
                self.assertEqual(loaded.loaded_model.profile is not None, personalized)
                items = list(self.media.values())
                np.testing.assert_allclose(
                    loaded.loaded_model.predict_batch(items), model.predict_batch(items)
                )
                for result in loaded.recommend():
                    _, score, details, _ = loaded.explain(result.media.id)
                    self.assertEqual(round(score, 2), result.predicted_score)
                    if personalized:
                        self.assertAlmostEqual(sum(v for _, v, _ in details), score)
                with patch("miraiq.workflow.train_model", wraps=train_model) as train:
                    result = CliRunner().invoke(
                        app, ["recommend", "A", "-c", root, "--model", "ridge"]
                    )
                    self.assertEqual(result.exit_code, 0, result.exception)
                    train.assert_not_called()
