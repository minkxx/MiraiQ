# MiraiQ

MiraiQ learns from your AniList ratings and ranks anime locally. Python 3.10 or later is required.

## Quick start

From the repository root, install the package and replace NAME with your AniList username.

```sh
python -m pip install -e ./package
miraiq recommend NAME
```

On first use MiraiQ syncs your list, downloads up to 2,000 candidates if the pool is empty, and trains the missing model. Training requires at least five matched ratings by default. Subsequent runs reuse local data.

```sh
miraiq recommend NAME -n 10 -g Drama --format TV
miraiq recommend NAME --sort difference
miraiq recommend NAME --refresh
```

Use `--refresh` to resync the user and rebuild the selected model with default training settings. It keeps an existing candidate pool. To expand a small pool, run `miraiq catalog` separately. For custom training settings, use `sync` followed by `train`.

## Commands

| Command | Purpose |
| --- | --- |
| `miraiq info NAME` | Inspect the data location, rating coverage, candidate count and saved models. |
| `miraiq sync NAME` | Download the list and its anime metadata without training. |
| `miraiq catalog -n 2000` | Replace the shared candidate list, keeping previously synced metadata. The old `fetch-catalog` command still works. |
| `miraiq train NAME --model ridge` | Train offline using local ratings. |
| `miraiq recommend NAME --model ridge` | Rank candidates with the chosen model. |
| `miraiq explain NAME 123` | Inspect the score, influential features and similar titles for an AniList ID. |
| `miraiq taste NAME` | List saved feature importance values. Importance alone does not indicate preference direction. |
| `miraiq tags --search travel` | Search the candidate pool without training. Also accepts `--genres`, `--studios` and `--formats`. |
| `miraiq evaluate NAME` | Compare regressors offline. The optional `--temporal` split uses release year. |
| `miraiq clear NAME` | Confirm removal of one user's directory. Shared anime metadata stays available. |

The default model is `gbr`. Other choices are `hist_gbr`, `random_forest` and `ridge`. Use `miraiq COMMAND --help` for filters and advanced options.

## Storage

The CLI and library use the same directory regardless of the working directory. An explicit `--cache-dir PATH` or `DataStore(PATH)` takes precedence over `MIRAIQ_CACHE_DIR`. A source checkout defaults to the repository's `.cache` directory. A standalone installation defaults to `~/.miraiq/cache`. To reuse a different existing directory, point `MIRAIQ_CACHE_DIR` at it.

- `media_catalog.json` stores one record per AniList ID and a separate list of candidate IDs. An anime found only in a synced list can inform training without entering the recommendation pool.
- `users/<name>/user_entries.json` contains the user's list and ratings.
- `users/<name>/metadata.json` records the last user sync.
- `users/<name>/models/` holds trained pipelines, ordered feature names and taste summaries.

Original array catalogs are read directly and converted on the next sync or catalog update. Older shared model files under `models/` remain readable. Use trusted local model files only. Run updates to the same directory one at a time.

## Package layout

| Module | Responsibility |
| --- | --- |
| `anilist/` | GraphQL documents, response types, HTTP requests and synchronization |
| `data/` | Shared records, catalog, files, model artifacts and data access |
| `model/` | Feature extraction, sample preparation, regressors, training, evaluation, filtering, similarity, recommendations and explanations |
| `workflow.py` | Automatic first-time setup and refresh |
| `cli/` | Command arguments, terminal output and errors |
| `cache/` | Compatibility with the original backend import |

Run the offline tests from the repository root after installing the package.

```sh
python -m unittest discover -s package/tests -v
```

MIT license.
