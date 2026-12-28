"""AniList GraphQL API data models."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class MediaFormat(str, Enum):
    TV = "TV"
    TV_SHORT = "TV_SHORT"
    MOVIE = "MOVIE"
    OVA = "OVA"
    ONA = "ONA"
    SPECIAL = "SPECIAL"
    MUSIC = "MUSIC"
    MANGA = "MANGA"
    NOVEL = "NOVEL"
    ONE_SHOT = "ONE_SHOT"


class MediaStatus(str, Enum):
    FINISHED = "FINISHED"
    RELEASING = "RELEASING"
    NOT_YET_RELEASED = "NOT_YET_RELEASED"
    CANCELLED = "CANCELLED"
    HIATUS = "HIATUS"


class MediaSeason(str, Enum):
    WINTER = "WINTER"
    SPRING = "SPRING"
    SUMMER = "SUMMER"
    FALL = "FALL"


class MediaSource(str, Enum):
    ORIGINAL = "ORIGINAL"
    MANGA = "MANGA"
    LIGHT_NOVEL = "LIGHT_NOVEL"
    VISUAL_NOVEL = "VISUAL_NOVEL"
    VIDEO_GAME = "VIDEO_GAME"
    OTHER = "OTHER"
    NOVEL = "NOVEL"
    DOUJINSHI = "DOUJINSHI"
    ANIME = "ANIME"
    WEB_NOVEL = "WEB_NOVEL"
    LIVE_ACTION = "LIVE_ACTION"
    GAME = "GAME"
    COMIC = "COMIC"
    MULTIMEDIA_PROJECT = "MULTIMEDIA_PROJECT"
    PICTURE_BOOK = "PICTURE_BOOK"


class MediaRelationType(str, Enum):
    SEQUEL = "SEQUEL"
    PREQUEL = "PREQUEL"
    ALTERNATIVE = "ALTERNATIVE"
    PARENT = "PARENT"
    SIDE_STORY = "SIDE_STORY"
    CHARACTER = "CHARACTER"
    SUMMARY = "SUMMARY"
    OTHER = "OTHER"
    SOURCE = "SOURCE"
    COMPILATION = "COMPILATION"
    CONTAINS = "CONTAINS"
    ADAPTATION = "ADAPTATION"
    SPIN_OFF = "SPIN_OFF"


class MediaListStatus(str, Enum):
    CURRENT = "CURRENT"
    PLANNING = "PLANNING"
    COMPLETED = "COMPLETED"
    DROPPED = "DROPPED"
    PAUSED = "PAUSED"
    REPEATING = "REPEATING"


class FuzzyDate(BaseModel):
    year: int | None = None
    month: int | None = None
    day: int | None = None


class MediaTitle(BaseModel):
    romaji: str | None = None
    english: str | None = None
    native: str | None = None
    userPreferred: str | None = None

    @property
    def display(self) -> str:
        return self.english or self.romaji or self.native or "Unknown"


class MediaTag(BaseModel):
    id: int
    name: str
    description: str | None = None
    category: str | None = None
    rank: int = 0  # 0-100 relevance percentage
    isGeneralSpoiler: bool = False
    isMediaSpoiler: bool = False
    isAdult: bool = False


class MediaGenre(str, Enum):
    ACTION = "Action"
    ADVENTURE = "Adventure"
    COMEDY = "Comedy"
    DRAMA = "Drama"
    ECCHI = "Ecchi"
    FANTASY = "Fantasy"
    HORROR = "Horror"
    MAHOU_SHOUJO = "Mahou Shoujo"
    MECHA = "Mecha"
    MUSIC = "Music"
    MYSTERY = "Mystery"
    PSYCHOLOGICAL = "Psychological"
    ROMANCE = "Romance"
    SCI_FI = "Sci-Fi"
    SLICE_OF_LIFE = "Slice of Life"
    SPORTS = "Sports"
    SUPERNATURAL = "Supernatural"
    THRILLER = "Thriller"


class Studio(BaseModel):
    id: int
    name: str
    isAnimationStudio: bool = True
    siteUrl: str | None = None


class MediaStudioConnection(BaseModel):
    edges: list[MediaStudioEdge] = Field(default_factory=list)
    nodes: list[Studio] = Field(default_factory=list)


class MediaStudioEdge(BaseModel):
    id: int
    isMain: bool = False
    node: Studio


class MediaRelation(BaseModel):
    id: int
    relationType: MediaRelationType
    node: Media | None = None


class MediaExternalLink(BaseModel):
    id: int
    url: str
    site: str
    siteId: int
    type: str
    language: str | None = None
    color: str | None = None
    icon: str | None = None
    notes: str | None = None


class MediaRecommendation(BaseModel):
    id: int
    rating: int | None = None
    media: Media
    mediaRecommendation: Media | None = None
    userRating: int | None = None


class MediaEdge(BaseModel):
    node: Media


class Media(BaseModel):
    id: int
    idMal: int | None = None
    title: MediaTitle
    format: MediaFormat | None = None
    status: MediaStatus | None = None
    description: str | None = None
    season: MediaSeason | None = None
    seasonYear: int | None = None
    seasonInt: int | None = None
    episodes: int | None = None
    duration: int | None = None
    chapters: int | None = None
    volumes: int | None = None
    countryOfOrigin: str | None = None
    isLicensed: bool = False
    source: MediaSource | None = None
    hashtag: str | None = None
    trailer: Any | None = None
    updatedAt: int | None = None
    startDate: FuzzyDate | None = None
    endDate: FuzzyDate | None = None
    synonyms: list[str] = Field(default_factory=list)
    tags: list[MediaTag] = Field(default_factory=list)
    genres: list[str] = Field(default_factory=list)
    studios: MediaStudioConnection | None = None
    relations: MediaRelationConnection | None = None
    recommendations: MediaRecommendationConnection | None = None
    externalLinks: list[MediaExternalLink] = Field(default_factory=list)
    averageScore: int | None = None  # 0-100
    meanScore: int | None = None
    popularity: int | None = None
    trending: int | None = None
    favourites: int | None = None
    siteUrl: str | None = None
    bannerImage: str | None = None
    coverImage: MediaCoverImage | None = None
    isAdult: bool = False
    nextAiringEpisode: Any | None = None
    stats: Any | None = None

    @property
    def year(self) -> int | None:
        return self.seasonYear or (self.startDate.year if self.startDate else None)

    @property
    def main_studios(self) -> list[str]:
        if not self.studios:
            return []
        return [edge.node.name for edge in self.studios.edges if edge.isMain]

    @property
    def all_studios(self) -> list[str]:
        if not self.studios:
            return []
        return [edge.node.name for edge in self.studios.edges]

    @property
    def tag_ranks(self) -> dict[str, int]:
        return {tag.name: tag.rank for tag in self.tags if tag.rank > 0}

    @property
    def community_score(self) -> float | None:
        if self.averageScore is not None:
            return self.averageScore / 10.0
        return None


class MediaCoverImage(BaseModel):
    extraLarge: str | None = None
    large: str | None = None
    medium: str | None = None
    color: str | None = None


class MediaRelationConnection(BaseModel):
    edges: list[MediaRelationEdge] = Field(default_factory=list)
    nodes: list[Media] = Field(default_factory=list)


class MediaRelationEdge(BaseModel):
    id: int
    relationType: MediaRelationType
    node: Media


class MediaRecommendationConnection(BaseModel):
    edges: list[MediaRecommendationEdge] = Field(default_factory=list)
    nodes: list[MediaRecommendation] = Field(default_factory=list)


class MediaRecommendationEdge(BaseModel):
    node: MediaRecommendation


class MediaListEntry(BaseModel):
    id: int
    mediaId: int
    status: str | None = None  # Can be standard status, custom list name, or null
    score: float | None = None  # Raw score from AniList (1-5 for POINT_5, 1-100 for POINT_100)
    progress: int = 0
    progressVolumes: int | None = 0
    repeat: int = 0
    priority: int = 0
    private: bool = False
    notes: str | None = None
    startedAt: FuzzyDate | None = None
    completedAt: FuzzyDate | None = None
    updatedAt: int | None = None
    media: Media | None = None

    @property
    def personal_rating(self) -> float | None:
        """Convert AniList score to 0-10 scale."""
        if self.score is not None:
            # Score format is handled at sync time based on user's mediaListOptions
            return self.score
        return None

    @property
    def is_rated(self) -> bool:
        return self.score is not None and self.score > 0

    @property
    def is_negative_signal(self) -> bool:
        return self.status == "DROPPED"


class UserAvatar(BaseModel):
    large: str | None = None
    medium: str | None = None


class MediaListOptions(BaseModel):
    scoreFormat: str | None = None
    rowOrder: str | None = None


class User(BaseModel):
    id: int
    name: str
    avatar: UserAvatar | None = None
    about: str | None = None
    siteUrl: str | None = None
    mediaListOptions: MediaListOptions | None = None


class PageInfo(BaseModel):
    total: int
    perPage: int
    currentPage: int
    lastPage: int
    hasNextPage: bool


class MediaListGroup(BaseModel):
    status: str | None = None  # Can be standard status, custom list name, or null
    entries: list[MediaListEntry] = Field(default_factory=list)


class MediaListCollection(BaseModel):
    user: User
    lists: list[MediaListGroup] = Field(default_factory=list)


class Page(BaseModel):
    pageInfo: PageInfo
    media: list[Media] = Field(default_factory=list)
    mediaList: list[MediaListEntry] = Field(default_factory=list)
