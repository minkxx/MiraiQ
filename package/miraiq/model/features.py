from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import log1p

import numpy as np
from pydantic import BaseModel, Field

from miraiq.data.records import CachedMedia


class AnimeFeatures(BaseModel):
    """Extracted features for ML model."""

    media_id: int
    genres: list[str] = Field(default_factory=list)
    tag_ranks: dict[str, int] = Field(default_factory=dict)
    main_studios: list[str] = Field(default_factory=list)
    format: str | None = None
    season_year: int | None = None
    episodes: int | None = None
    duration: int | None = None
    source: str | None = None
    popularity: int | None = None
    community_score: float | None = None
    favourites: int | None = None

    def to_vector(self, feature_names: list[str]) -> np.ndarray:
        """Convert to feature vector matching feature_names order."""
        vector = []
        for name in feature_names:
            if name.startswith("genre_"):
                # Handle genre interaction features (e.g., genre_Romance_x_Comedy)
                if "_x_" in name:
                    parts = name[6:].split("_x_")
                    if len(parts) == 2:
                        g1, g2 = parts
                        vector.append(1.0 if (g1 in self.genres and g2 in self.genres) else 0.0)
                    else:
                        vector.append(0.0)
                else:
                    genre = name[6:]
                    vector.append(1.0 if genre in self.genres else 0.0)
            elif name.startswith("tag_"):
                tag = name[4:]
                vector.append(float(self.tag_ranks.get(tag, 0)) / 100.0)
            elif name.startswith("studio_"):
                studio = name[7:]
                vector.append(1.0 if studio in self.main_studios else 0.0)
            elif name == "format_TV":
                vector.append(1.0 if self.format == "TV" else 0.0)
            elif name == "format_MOVIE":
                vector.append(1.0 if self.format == "MOVIE" else 0.0)
            elif name == "format_OVA":
                vector.append(1.0 if self.format == "OVA" else 0.0)
            elif name == "format_ONA":
                vector.append(1.0 if self.format == "ONA" else 0.0)
            elif name == "log_popularity":
                vector.append(log1p(max(0, self.popularity or 0)))
            elif name == "favourite_ratio":
                vector.append(
                    (self.favourites or 0) / max(1, self.popularity or 0)
                    if self.popularity
                    else 0.0
                )
            elif name == "log_runtime":
                vector.append(log1p(max(0, (self.duration or 0) * (self.episodes or 0))))
            elif name == "missing_score":
                vector.append(float(self.community_score is None))
            elif name == "season_year":
                vector.append(float(self.season_year or 0) / 2025.0)
            elif name == "episodes":
                vector.append(float(self.episodes or 0) / 100.0)
            elif name == "duration":
                vector.append(float(self.duration or 0) / 60.0)
            elif name == "source_original":
                vector.append(1.0 if self.source == "ORIGINAL" else 0.0)
            elif name == "source_manga":
                vector.append(1.0 if self.source == "MANGA" else 0.0)
            elif name == "source_light_novel":
                vector.append(1.0 if self.source == "LIGHT_NOVEL" else 0.0)
            elif name == "popularity":
                vector.append(float(self.popularity or 0) / 1000000.0)
            elif name == "community_score":
                vector.append((self.community_score or 5.0) / 10.0)
            else:
                vector.append(0.0)
        return np.array(vector, dtype=np.float32)


class FeatureExtractor:
    """Extract feature vectors from anime data."""

    KNOWN_GENRES = [
        "Action",
        "Adventure",
        "Comedy",
        "Drama",
        "Ecchi",
        "Fantasy",
        "Horror",
        "Mahou Shoujo",
        "Mecha",
        "Music",
        "Mystery",
        "Psychological",
        "Romance",
        "Sci-Fi",
        "Slice of Life",
        "Sports",
        "Supernatural",
        "Thriller",
    ]

    def __init__(
        self,
        tag_threshold: int = 50,
        min_studio_count: int = 3,
        include_format: bool = False,
        include_source: bool = False,
        include_metadata: bool = True,
        personalized: bool = True,
    ):
        self._all_tags: set[str] = set()
        self._all_studios: set[str] = set()
        self._feature_names: list[str] = []
        self.personalized = personalized
        self.tag_threshold = tag_threshold
        self._min_studio_count = min_studio_count
        self._include_format = include_format
        self._include_source = include_source
        self.include_metadata = include_metadata

    @classmethod
    def from_names(cls, names: list[str], **settings) -> FeatureExtractor:
        extractor = cls(**settings)
        extractor._feature_names = names.copy()
        return extractor

    def fit(self, media_list: list[CachedMedia]) -> None:
        """Learn all unique tags and studios from the catalog."""
        self._all_tags.clear()
        studio_counts: dict[str, int] = {}

        for media in media_list:
            for tag, rank in media.tag_ranks.items():
                if rank >= self.tag_threshold:
                    self._all_tags.add(tag)
            for studio in media.main_studios:
                studio_counts[studio] = studio_counts.get(studio, 0) + 1

        self._all_studios = {s for s, c in studio_counts.items() if c >= self._min_studio_count}

        self._feature_names = []

        for genre in sorted(self.KNOWN_GENRES):
            self._feature_names.append(f"genre_{genre}")

        if self.personalized:
            pairs = Counter(
                pair for item in media_list for pair in combinations(sorted(set(item.genres)), 2)
            )
            self._feature_names.extend(
                f"genre_{a}_x_{b}" for (a, b), count in sorted(pairs.items()) if count >= 3
            )
        else:
            # Genre interaction features (capture combinations like Rom-Com)
            self._feature_names.append("genre_Romance_x_Comedy")
            self._feature_names.append("genre_Action_x_Adventure")
            self._feature_names.append("genre_Fantasy_x_Adventure")
            self._feature_names.append("genre_Sci_Fi_x_Mystery")
            self._feature_names.append("genre_Drama_x_Romance")
            self._feature_names.append("genre_Drama_x_Psychological")

        for tag in sorted(self._all_tags):
            self._feature_names.append(f"tag_{tag}")

        for studio in sorted(self._all_studios):
            self._feature_names.append(f"studio_{studio}")

        if self._include_format:
            self._feature_names.extend(["format_TV", "format_MOVIE", "format_OVA", "format_ONA"])

        if self.include_metadata:
            self._feature_names.extend(
                [
                    "season_year",
                    "episodes",
                    "duration",
                    "log_popularity" if self.personalized else "popularity",
                    "community_score",
                ]
            )

            if self.personalized:
                self._feature_names.extend(["favourite_ratio", "log_runtime", "missing_score"])

        if self._include_source:
            self._feature_names.extend(
                [
                    "source_original",
                    "source_manga",
                    "source_light_novel",
                ]
            )

    def transform(self, media: CachedMedia) -> AnimeFeatures:
        """Convert CachedMedia to AnimeFeatures."""
        return AnimeFeatures(
            media_id=media.id,
            genres=media.genres,
            tag_ranks=media.tag_ranks,
            main_studios=media.main_studios,
            format=media.format,
            season_year=media.season_year,
            episodes=media.episodes,
            duration=media.duration,
            source=media.source,
            popularity=media.popularity,
            community_score=media.community_score,
            favourites=media.favourites,
        )

    def get_feature_vector(self, features: AnimeFeatures) -> np.ndarray:
        """Convert AnimeFeatures to numpy feature vector."""
        return features.to_vector(self._feature_names)

    def get_feature_names(self) -> list[str]:
        return self._feature_names.copy()

    @property
    def n_features(self) -> int:
        return len(self._feature_names)
