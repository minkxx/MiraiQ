# MiraiQ

MiraiQ learns from your AniList ratings and ranks anime locally. Python 3.10 or later is required.

## Quick start

Install MiraiQ from PyPI and replace NAME with your AniList username.

```sh
python -m pip install --upgrade miraiq
miraiq recommend NAME
```

On first use MiraiQ syncs your list, downloads up to 2,000 candidates and trains the missing model. Training requires at least five matched ratings by default. AniList supplies scores on a common decimal scale from 0 to 10. A normal repeat run uses the local cache.

```sh
miraiq recommend NAME -n 10 -g Drama --format TV
miraiq recommend NAME --sort difference
miraiq recommend NAME --refresh
```

Use `--refresh` to resync and rebuild the selected model. Newly trained models remember their training settings and inputs. After a separate sync, the next recommendation rebuilds the selected model if its training inputs changed. Older models lack this information. Use `miraiq train NAME` to upgrade one with your preferred settings.

MiraiQ expands undersized legacy catalogs once. An explicit `miraiq catalog -n 100` records your choice so future recommendations keep the smaller pool. If an automatic expansion fails, MiraiQ warns you and continues with the existing pool when possible.

A missing rated title triggers a list repair. If AniList cannot return its metadata, MiraiQ records the missing ID and waits for an explicit sync before trying it again. Use `miraiq info NAME` to check coverage. An empty sync response cannot erase a nonempty list unless you run `miraiq sync NAME --force`.

## Commands

| Command | Purpose |
| --- | --- |
| `miraiq info NAME` | Inspect the data location, rating coverage, candidate count and saved models. |
| `miraiq feedback NAME 123 more` | Prefer similar titles locally. Also accepts `hide` and `undo`. |
| `miraiq sync NAME` | Download the list and its anime metadata without training. |
| `miraiq catalog -n 2000` | Replace the shared candidate list, keeping previously synced metadata. The old `fetch-catalog` command still works. |
| `miraiq train NAME --model ridge` | Train offline using local ratings. |
| `miraiq recommend NAME --model ridge` | Rank candidates with the chosen model. |
| `miraiq explain NAME 123` | Inspect the score, influential features and similar titles for an AniList ID. |
| `miraiq taste NAME` | Show positive and negative preferences. Classic models show feature importance without direction. |
| `miraiq tags --search travel` | Search the candidate pool without training. Also accepts `--genres`, `--studios` and `--formats`. |
| `miraiq evaluate NAME` | Compare regressors offline. Use `--temporal` to hold out the latest dated completions. |
| `miraiq clear NAME` | Confirm removal of one user's directory. Shared anime metadata stays available. |

Training, recommendations, explanations and taste reports default to `auto`. To choose a specific model, pass `--model` on that command. Built-in choices are `gbr`, `hist_gbr`, `random_forest`, `extra_trees`, `elastic_net` and `ridge`. Use `miraiq COMMAND --help` for filters and advanced options.

Use `miraiq sync NAME --profile-only` to refresh the avatar and banner of a synced profile without replacing the list. Run `miraiq info NAME` to see the cached image URLs.

## Discovery and feedback

| Command | What changes |
| --- | --- |
| `miraiq recommend NAME` | For You uses your personal score and activity. |
| `miraiq recommend NAME --mode hidden-gems` | Give less popular candidates a boost. |
| `miraiq recommend NAME --mode different` | Favor titles less similar to the ones you rated. |
| `miraiq recommend NAME --similar-to 123` | Use a cached AniList ID as a reference and exclude the reference itself. |
| `miraiq recommend NAME --mode comfort` | Favor familiar genres, tags and studios. |
| `miraiq recommend NAME --mode trending` | Blend personal scores with cached AniList trending counts. Run `miraiq catalog` to update them. |
| `miraiq recommend NAME --mode planning` | Search only your planned titles, including synced entries outside the shared candidate pool. |
| `miraiq recommend NAME --mode surprise -n 1` | Randomize the order around your predictions. Add `--seed 42` for repeatability. |

Add `--diversity 0.35` to any mode to reduce similar picks and repeated franchises. The range is 0 (default, no penalty) to 1. Maximal marginal relevance keeps the first pick and penalizes later candidates by their strongest overlap with a previous pick, up to two ranking points at full strength. The penalty treats the same franchise as full overlap. Modes and diversity change the order without changing the displayed scores. Keep the default predicted sort for discovery ranking. Normal genre, tag, release, format and sequel filters still apply.

```sh
miraiq feedback NAME 123 more
miraiq feedback NAME 456 hide
miraiq feedback NAME 456 undo
```

Feedback is local to each user and persists across syncs. `more` favors similar anime. `hide` excludes the title and lowers the scores of similar anime. `undo` removes the latest preference for that ID. A new action replaces the previous action. These commands never edit AniList. The next recommendation uses the changes without retraining.

After `miraiq sync NAME`, favorites and rewatches on your list provide additional positive evidence. Unrated completions and planned titles have smaller effects. Direct feedback overrides these signals on the same title. The strongest positive and negative matches each contribute at most 0.8 points. Ratings and drops still inform training. Use `explain` to see the activity adjustment separately from the raw rating estimate.

Use `miraiq evaluate NAME --auto --diversity 0.35` to check precision and mean pairwise metadata dissimilarity among the first ten results. Higher dissimilarity means more variety. Evaluation uses only the activity in each training fold and ignores local feedback because it has no historical timestamps.

## Synopsis similarity

After syncing the catalog, build an index. Only index builds need the optional dependencies.

```sh
python -m pip install 'miraiq[semantic]'
miraiq embed
miraiq recommend NAME --semantic minilm
miraiq explain NAME 123 --semantic minilm
miraiq evaluate NAME --franchise --semantic minilm
```

The first build downloads a pinned quantized ONNX encoder and tokenizer from Hugging Face. MiniLM uses `sentence-transformers/all-MiniLM-L6-v2` with mean pooling. To try BGE, run `miraiq embed --encoder bge` and use `--semantic bge`. It uses the `Xenova/bge-small-en-v1.5` export with CLS pooling. Both run locally on CPU. No descriptions or ratings are uploaded.

After a sync, rerun the build for each encoder you use. It reuses unchanged descriptions across titles and users. Ranking falls back to metadata for titles with missing or changed text. Evaluation requires an up-to-date index for every available description. Omit `--semantic` for the original ranking.

The encoder reads up to 256 tokens of cleaned text per title. With at least three indexed ratings, MiraiQ subtracts the mean vector of the rated training history before measuring cosine similarity. Positive similarity fills up to 40% of the gap between metadata similarity and one. A close match to a disliked title can lower a recommendation's rank. The synopsis value in `explain` shows positive cosine similarity on a 0 to 1 scale.

This option affects neighbor selection and ranking only. It works with saved models without retraining. Compare NDCG, precision and recall to measure the effect. Raw RMSE and MAE stay unchanged.

## Automatic model selection

```sh
miraiq recommend NAME
miraiq recommend NAME --model gbr
miraiq info NAME
miraiq evaluate NAME --auto
```

The default `auto` strategy adapts to the number of matched ratings.

| Ratings | Selection |
| --- | --- |
| 5–9 | Use Ridge. The training minimum defaults to five and can be changed. |
| 10–29 | Compare installed regressors on five shared shuffled folds and choose the lowest pooled rating RMSE. |
| 30 or more | Also try a weighted ensemble. Keep one regressor if the ensemble fails to improve validation RMSE. |

Each fold learns its features from the training history. MiraiQ collects each regressor's predictions for the ratings it held out. Starting with the strongest regressor, it tries up to 20 additions, allowing repeats. Each model’s share of the best combination determines its weight. For the comparison with a single model, MiraiQ relearns weights with each fold’s prediction rows excluded in turn. The final weights use all out-of-fold predictions.

MiraiQ refits the winning model or ensemble on the complete training history. It saves the result under `auto` without changing explicitly named models. Run `miraiq info NAME` to see the winner and any ensemble weights. An explicit choice such as `--model ridge` bypasses selection.

The next recommendation updates older automatic selections once. After that, MiraiQ reuses the saved selection until the training inputs or installed candidates change, or you request retraining. To add CatBoost, LightGBM and XGBoost, install the optional dependencies and repeat selection.

```sh
python -m pip install 'miraiq[boosting]'
miraiq train NAME
```

You can also install individual libraries and use `--model catboost`, `--model lightgbm` or `--model xgboost`. Keep the selected library installed to load its saved model.

The training score was used to choose the winner. Use `evaluate NAME --auto` to measure selection on unseen titles. It repeats the selection inside each training fold and reports the winners in fold order. Combine it with `--franchise` or `--temporal` to change the outer test. A lower rating error does not guarantee better top-ten recommendations.

## Personalized predictions

New training and evaluation runs use personalized features by default. Check the saved mode with `miraiq info NAME`. Existing models remain usable. Run `miraiq train NAME` to replace the saved default model using cached ratings, or select another model with `--model`. Use `miraiq evaluate NAME --classic` to benchmark the earlier approach without changing saved models. Use `miraiq train NAME --classic` to save a classic model.

MiraiQ learns your usual rating, how widely your scores vary, and how closely they follow community scores. It predicts deviations from that baseline and converts them back to rating points. An unrated drop carries less weight than an explicit score.

Genre, genre pair, tag and studio preferences are pulled toward neutral when examples are scarce. A separate recent preference gives half as much weight to a completion 180 days before the latest dated training entry. Undated ratings still inform overall preferences. During training, each title's preference features come from a separate subset of ratings that excludes its own score.

Use `miraiq explain NAME 123` to see how the baseline, learned correction and similar titles contribute to the result. Similar titles can raise or lower the ranking score by up to half a point in total.

## Confidence and explanations

`miraiq recommend NAME` shows the rank in the current sort order, adjusted score, raw rating estimate, historical accuracy within one point (±1), community average and score gap. Wide terminals also show the strongest signed taste association. Positive values indicate preferences associated with higher ratings. They are descriptive and do not add directly to the score.

`miraiq explain NAME 123` shows the rating range, the number of held-out examples behind it, taste associations, and the rated neighbors that affected ranking. For ensembles it also lists each member’s weight and rating before clipping. The personalized score breakdown adds up to the ranking score before display rounding.

Confidence applies to **Rating**, before any similarity adjustment. It describes rating error rather than the probability of liking a title. Training needs 30 matched explicit ratings for calibration. With at least 90, MiraiQ tries three groups by predicted score, reverting to one group if any has fewer than 30 examples. It uses out-of-fold absolute errors to estimate a range targeting 80% coverage. Automatic selection also refits the choice of models and weights across the prediction folds. These estimates can be optimistic, especially for unfamiliar franchises and recent titles.

Use `miraiq evaluate NAME --auto` to see observed coverage, average range width and accuracy within one point on independent test folds. Also check `--temporal` and `--franchise`. Older saved models without calibration show a dash until retrained. The Python methods `predict_with_confidence` and `predict_batch_with_confidence` now return an empirical fraction from zero to one or `None` as the second value, replacing the training residual standard deviation.

## Benchmarking recommendations

Run these comparisons on the same cached data before and after a model change. Replace NAME with your AniList username. Saving is optional.

```sh
miraiq evaluate NAME --save baseline
miraiq evaluate NAME --franchise --save discovery
miraiq evaluate NAME --temporal --save recent
miraiq evaluate NAME --franchise --compare discovery --save discovery-v2
```

Each run trains temporary models offline. It leaves your fitted models and list untouched. Each fold learns its feature vocabulary only from training examples. Unrated drops can influence training but never count as rating targets.

| Mode | What it measures |
| --- | --- |
| Default | Withholds individual ratings using five shuffled folds when possible. Use `--n-splits` and `--seed` to change the split. The default seed is 42. |
| `--franchise` | Withholds related titles together, including unrated entries from the same family. It balances groups by rating count. Cached prequel, sequel, parent, side story, spin-off, alternative, compilation, contains and summary links connect groups transitively. Missing links can leave related titles separate. |
| `--temporal` | Withholds the most recent dated completions, keeping same-day entries together. The default `--test-size` is 0.2. Incomplete dates are excluded. Current catalog availability and metadata make this an approximation of past recommendations. |

### Reading the table

Every method uses the same held-out ratings and candidate filters. The mean baseline predicts the training average. Community uses AniList scores with the training average as fallback. Popularity ranks by audience size. Only learned models receive the usual similarity adjustment when ranking. Ties retain catalog order.

A relevant title must be in the filtered candidate pool, rated at least 7 and above the training mean, and not dropped. Unwatched titles earn no credit, so precision measures recovery of known likes and cannot predict how many new suggestions you will enjoy.

| Metric | Meaning |
| --- | --- |
| RMSE, MAE | Errors in raw predicted rating points, pooled over held-out ratings. Lower is better. |
| rho | Spearman correlation of ratings, using average ranks for ties. Averaged over folds where defined. |
| N@10 | Binary NDCG at 10. Rewards putting known likes near the top, normalized by the ideal ordering for each fold. |
| P@10 | Known likes divided by returned slots, up to ten per fold. |
| R@10, R@20, R@50 | Fraction of eligible likes recovered by the indicated rank, pooled over folds. |

Higher correlation and ranking metrics are better. Folds with no eligible likes are excluded from ranking averages. A dash means a metric is unavailable. Compare models within each split because the eligible set can change between modes.

Snapshots live in `users/<name>/benchmarks/` under the data directory. Each JSON file contains fold scores, aggregate metrics, runtime versions and a fingerprint of the inputs and split assignments. It excludes raw history and model files. Use a fresh name for each saved run. Comparisons subtract the saved scores from the current ones and reject mismatched protocols or data. After a sync changes your data, establish a new baseline.

## Storage

The CLI and library use the same directory regardless of the working directory. An explicit `--cache-dir PATH` or `DataStore(PATH)` takes precedence over `MIRAIQ_CACHE_DIR`. A source checkout defaults to the repository's `.cache` directory. A standalone installation defaults to `~/.miraiq/cache`. To reuse a different existing directory, point `MIRAIQ_CACHE_DIR` at it.

- `embeddings/` holds shared encoder files and 384-dimensional synopsis vectors keyed by cleaned text and encoder revision.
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
| `model/` | Feature extraction, sample preparation, regressors, model selection, training, evaluation, filtering, similarity, recommendations and explanations |
| `workflow.py` | Automatic first-time setup and refresh |
| `cli/` | Command arguments, terminal output and errors |
| `cache/` | Compatibility with the original backend import |

To develop locally, install the editable package and run the offline tests from the repository root.

```sh
python -m pip install -e ./package
python -m unittest discover -s package/tests -v
```

MIT license.
