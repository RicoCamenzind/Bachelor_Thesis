# Response Prediction - Settings Reference

All parameters live in `config/settings.py` under the `# Response Prediction Pipeline` section.
Change them there; every component reads from settings at import time.

---

## Data Filtering

| Parameter | Default | Effect |
|---|---|---|
| `SURVEY_RESPONSE_RATE_MIN` | `0.1` | Surveys where fewer than 10% of invitees ever responded are excluded. Too niche to learn from. |
| `SURVEY_RESPONSE_RATE_MAX` | `0.8` | Surveys with >80% response rate are excluded. Near-universal participation suggests mandatory behaviour, not voluntary panel engagement. |
| `SURVEY_MIN_INVITES` | `100` | A survey needs at least 100 invitations to contribute reliable statistics. |
| `RAMP_UP_THRESHOLD` | `3` | Users with fewer than this many prior invitations are dropped from each fold's train and test sets. Their point-in-time features are too sparse to be meaningful. |

---

## Sliding Window Validation

| Parameter | Default | Effect |
|---|---|---|
| `WINDOW_SIZE_MONTHS` | `6` | How many months of invitation history the model trains on per fold. Larger = more training data but potentially stale patterns. **Also subject to hyperparameter tuning.** |
| `TEST_SIZE_MONTHS` | `3` | How far into the future each fold evaluates. `3` months means each fold tests on one calendar quarter of unseen invitations. |
| `STRIDE_MONTHS` | `3` | How far the training window slides between consecutive folds. `stride = 3` with `test = 3` produces one fold per calendar quarter. |

**Relationship between parameters:**

```
total folds ≈ (data_span_months − WINDOW_SIZE_MONTHS − TEST_SIZE_MONTHS) / STRIDE_MONTHS
```

With 100 months of data, `WINDOW=6`, `TEST=3`, `STRIDE=3` → ~31 folds.

---

## Feature Engineering

| Parameter | Default | Effect |
|---|---|---|
| `IMPUTATION_STRATEGY` | `'median'` | How to fill missing values in the feature matrix. Options: `'median'` (robust to outliers), `'mean'`, `'zero'`. Fill values are computed from the training set only and applied to the test set. |

---

## Random Forest

| Parameter | Default | Effect |
|---|---|---|
| `RF_N_ESTIMATORS` | `500` | Number of trees. More = stabler probability estimates, slower training. |
| `RF_MAX_DEPTH` | `10` | Maximum tree depth. Limits overfitting. `None` = unlimited (risks memorisation). |
| `RF_MIN_SAMPLES_LEAF` | `20` | A leaf node must contain ≥ 20 training samples. Prevents the model from fitting individual users. |
| `RF_MAX_FEATURES` | `'log2'` | Features considered at each split: `log₂(n_features)`. Decorrelates trees while keeping per-split cost low. Options: `'sqrt'`, `'log2'`, `None` (all features), or an integer. |
| `RF_CLASS_WEIGHT` | `'balanced'` | Upweights the minority class (completions, ~21% of rows). Prevents the model from trivially predicting "no completion". |
| `RF_IMPORTANCE_METHOD` | `'impurity'` | How feature importance is computed after training. `'impurity'` (MDI) is fast; `'permutation'` is slower but less biased toward high-cardinality features. |

---

## Symbolic Regression (PySR)

Disabled by default. Requires the `pysr` package (`pip install pysr`).

| Parameter | Default | Effect |
|---|---|---|
| `USE_SYMBOLIC_REGRESSION` | `False` | Master switch. Set `True` to fit a PySR formula on each fold in addition to the RF. |
| `SR_MAX_FEATURES` | `15` | PySR trains only on the top-N features ranked by RF importance, keeping formula complexity manageable. |
| `SR_POPULATION_SIZE` | `1000` | Number of candidate expressions evolved per generation. |
| `SR_NITERATIONS` | `40` | Number of evolutionary iterations. |
| `SR_MAX_COMPLEXITY` | `20` | Maximum number of nodes in a formula. Higher = more expressive but harder to interpret. |

---

## Performance Score Feature

Controls the `pit_performance_score` feature: a weighted rolling completion rate over the last N invitations for a user, where more recent invitations receive higher weight.

| Parameter | Default | Effect |
|---|---|---|
| `INCLUDE_PERFORMANCE_FEATURE` | `True` | Whether to include `pit_performance_score` in the feature matrix. Set `False` to drop it entirely. |
| `PERFORMANCE_FEATURE_ONLY` | `False` | When `True`, the model is trained on `pit_performance_score` as its **sole feature**, with all other PIT, demographic, survey, and pre-window features excluded. Use this for a controlled single-feature baseline. The `--performance-only` CLI flag sets this at runtime without editing the file. **Requires `INCLUDE_PERFORMANCE_FEATURE=True`** — a `ValueError` is raised at startup if the two flags contradict each other. |
| `PERFORMANCE_WINDOW_SIZE` | `6` | Number of most recent prior invitations to include in the weighted rolling window. |
| `PERFORMANCE_DECAY` | `'log'` | Decay function applied to recency weights. Options: `'log'`, `'exp'`, `'linear'`, `'uniform'`, `'harmonic'`. Determines how quickly the influence of older invitations fades. |
| `PERFORMANCE_EXP_ALPHA` | `0.7` | Exponential decay factor (only used when `PERFORMANCE_DECAY='exp'`). Values closer to 1.0 decay faster. |
| `USE_PRECOMPUTED_PERFORMANCE` | `False` | When `True`, reads the pre-computed `performance` column from `filled_history` (shifted by 1 per user for point-in-time safety) instead of recomputing from scratch. Ignored when `INCLUDE_PERFORMANCE_FEATURE=False`. |
| `PERFORMANCE_SCORE_COL` | `'performance'` | Column name in `filled_history` used when `USE_PRECOMPUTED_PERFORMANCE=True`. |

---

## Evaluation

| Parameter | Default | Effect |
|---|---|---|
| `EVALUATION_THRESHOLD` | `0.5` | Probability cut-off for converting scores to binary predictions (used for precision, recall, F1). Does not affect AUC metrics. Lower = higher recall, lower precision. |
| `FALLBACK_SCORE` | `0.5` | Probability returned by the predictor when features cannot be computed (e.g. brand-new user, no history). Equivalent to "no information — assume average". |
| `BOOTSTRAP_N_SAMPLES` | `500` | Number of bootstrap resamples used in two places: (1) the per-fold 95 % confidence interval on AUC-ROC, and (2) the confidence interval on the mean AUC delta in `compare_fold_results()`. **How it influences results:** A higher value gives narrower, more stable CI bounds at the cost of longer runtime (roughly linear). At 500 resamples each fold's CI is already well-converged for test sets of ≥ 5 000 rows; at 100 the bounds may fluctuate between runs. There is no benefit to exceeding ~2 000 for the fold sizes in this dataset. |
| `PERMUTATION_N_SAMPLES` | `1000` | Number of label shuffles used to build the null AUC distribution in the per-fold permutation significance test. **How it influences results:** More shuffles produce a smoother null distribution and a more precise p-value estimate. 1 000 is sufficient for p-values down to ~0.001; raise to 5 000–10 000 only if you need to resolve very small p-values reliably. Runtime scales linearly (each shuffle is just an AUC computation, not a model fit). |

---

## Hyperparameter Tuning

Activated with `--tune` flag.

| Parameter | Default | Effect |
|---|---|---|
| `TUNING_STRATEGY` | `'random'` | Search strategy. Only `'random'` is currently implemented (RandomizedSearchCV). |
| `TUNING_BUDGET` | `20` | Number of hyperparameter configurations to evaluate. Each configuration generates a full set of folds. Higher = more thorough but much slower. |

The search space includes `WINDOW_SIZE_MONTHS` alongside RF hyperparameters. The best configuration (by mean AUC-ROC across folds) is saved to `Results/response_prediction/best_hyperparams.json`.

---

## Paths

| Parameter | Value | Notes |
|---|---|---|
| `PREDICTION_RESULTS_DIR` | `Results/response_prediction/` | All fold models, metrics, and logs are written here. Created automatically. |
| `CATEGORIZED_SURVEYS_TABLE` | `data/raw/categorized_surveys.csv` | Survey topic categories (cat1/cat2/cat3). Semicolon-separated. |
