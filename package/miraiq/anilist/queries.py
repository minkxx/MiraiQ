"""AniList query documents. Both list and catalog reads use identical media fields."""

ANIME_FIELDS = """
fragment AnimeFields on Media {
    id
    idMal
    title { romaji english native userPreferred }
    format
    status
    description
    season
    seasonYear
    episodes
    duration
    source
    genres
    tags { id name description category rank
           isGeneralSpoiler isMediaSpoiler isAdult }
    studios { edges { id isMain node { id name isAnimationStudio siteUrl } } }
    averageScore
    meanScore
    popularity
    trending
    favourites
    siteUrl
    coverImage { extraLarge large medium color }
    bannerImage
    isAdult
    synonyms
    relations { edges { id relationType node { id title { romaji english } } } }
}
"""

# GraphQL Queries
USER_QUERY = """
query ($userName: String) {
    User(name: $userName) {
        id
        name
        avatar { large medium }
        bannerImage
        about
        siteUrl
        mediaListOptions { scoreFormat rowOrder }
    }
}
"""

USER_LIST_QUERY = (
    """
query ($userName: String, $type: MediaType, $status: MediaListStatus) {
    MediaListCollection(userName: $userName, type: $type, status: $status) {
        user {
            id name
            avatar { large medium }
            bannerImage
            favourites { anime(page: 1, perPage: 50) { pageInfo { hasNextPage } nodes { id } } }
        }
        lists {
            status
            entries {
                id
                mediaId
                status
                score(format: POINT_10_DECIMAL)
                progress
                progressVolumes
                repeat
                priority
                private
                notes
                startedAt { year month day }
                completedAt { year month day }
                updatedAt
                media { ...AnimeFields }
            }
        }
    }
}
"""
    + ANIME_FIELDS
)

POPULAR_ANIME_QUERY = (
    """
query (
    $page: Int,
    $perPage: Int,
    $type: MediaType,
    $sort: [MediaSort],
    $genre_not_in: [String]
) {
    Page(page: $page, perPage: $perPage) {
        pageInfo { total perPage currentPage lastPage hasNextPage }
        media(type: $type, sort: $sort, genre_not_in: $genre_not_in) {
            ...AnimeFields
        }
    }
}
"""
    + ANIME_FIELDS
)

FAVOURITES_QUERY = """
query ($id: Int!, $page: Int!) {
    User(id: $id) {
        favourites { anime(page: $page, perPage: 50) { pageInfo { hasNextPage } nodes { id } } }
    }
}
"""
