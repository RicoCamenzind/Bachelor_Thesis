# Response Prediction Workflow: Complete Methodology Guide

> For a high-level description of what the pipeline models, see [`pipeline-overview.md`](pipeline-overview.md).
> For all configurable parameters, see [`settings-reference.md`](settings-reference.md).
> For every feature with its formula, see [`feature-reference.md`](feature-reference.md).

## Table of Contents
1. [[WORKFLOW#1. Quick Start|Quick Start]] 
2. [[WORKFLOW#2. Architecture Overview|Architecture Overview]]
3. [[WORKFLOW#3. Step 1 - Data Loading and Filtering|Step 1 - Data Loading and Filtering]] 
4. [[WORKFLOW#4. Step 2 - Point-in-Time Feature Computation|Step 2 - Point-in-Time Feature Computation]]
5. [[WORKFLOW#5. Step 3 - Survey Feature Assembly|Step 3 - Survey Feature Assembly]]
6. [[WORKFLOW#6. Step 4 - Feature Matrix Assembly|Step 4 - Feature Matrix Assembly]]
7. [[WORKFLOW#7. Step 5 - Sliding Window Validation|Step 5 - Sliding Window Validation]]
8. [[WORKFLOW#8. Step 6 - Fold Preparation|Step 6 - Fold Preparation]]
9. [[WORKFLOW#9. Step 7 - Model Training (Random Forest)|Step 7 - Model Training (Random Forest)]]
10. [[WORKFLOW#10. Step 8 - Optional Symbolic Regression|Step 8 - Optional: Symbolic Regression]]
11. [[WORKFLOW#11. Step 9 - Evaluation|Step 9 - Evaluation]]
12. [[WORKFLOW#12. Step 10 - Output Artefacts|Step 10 - Output Artefacts]]
13. [[WORKFLOW#13. Decision Framework|Decision Framework]]
14. [[WORKFLOW#14. Troubleshooting|Troubleshooting]]

---

## 1. Quick Start

```bash
# Recommended first run: 2-year subset for fast validation (~3 minutes)
python run_response_prediction_pipeline.py --subset-years 2022 2023

# Full dataset (all years, ~27 folds)
python run_response_prediction_pipeline.py

# Next-survey mode: one prediction per user per fold
python run_response_prediction_pipeline.py --next-survey

# With hyperparameter tuning (window size + RF params)
python run_response_prediction_pipeline.py --tune

# With Symbolic Regression (requires PySR)
python run_response_prediction_pipeline.py --sr

# Baseline run: single-feature model (pit_performance_score only)
python run_response_prediction_pipeline.py --performance-only \
    --results-dir Results/response_prediction_baseline

# Compare full model against baseline (Wilcoxon signed-rank test on paired fold AUCs)
python run_response_prediction_pipeline.py \
    --results-dir Results/response_prediction \
    --compare-dir Results/response_prediction_baseline
```

**Expected runtime (full dataset, default settings):**
- Feature computation: ~5–10 min (1.81 M rows, merge_asof operations)
- Training: ~1–2 min per fold × ~27 folds ≈ 30–55 min total
- With `--subset-years 2022 2023`: ~3–5 min end to end

**Success criteria:**
- Leakage check: `pit_days_since_last ≥ 0` for all rows
- AUC-ROC > 0.5 (better than random; should be ~0.80–0.85)
- No empty folds in the expected date range

---

## 2. Architecture Overview

```
raw data
  filled_history.parquet (generated == False)
  lookup_surveys_complete.parquet
  categorized_surveys.csv
          │
          ▼
 ┌─────────────────────────────────────────────────────┐
 │  Step 1 - Data Loading & Survey Filtering           │
 │  src/features/features_combined.py                  │
 │  load_prediction_data()                             │
 └──────────────────────────┬──────────────────────────┘
                            │ 1.81 M invitation rows (192 surveys)
                            ▼
 ┌─────────────────────────────────────────────────────┐
 │  Step 2 - Point-in-Time User Features               │
 │  src/features/user_features.py                      │
 │  compute_pit_user_features()                        │
 └──────────────────────────┬──────────────────────────┘
                            │ +8 PIT columns per row
                            ▼
 ┌─────────────────────────────────────────────────────┐
 │  Step 3+4 - Survey Features + Feature Matrix        │
 │  src/features/features_combined.py                  │
 │  build_survey_features()  →  assemble_feature_matrix│
 └──────────────────────────┬──────────────────────────┘
                            │ 20-feature design matrix + target y
                            ▼
 ┌─────────────────────────────────────────────────────┐
 │  Step 5–9 - Sliding Window Training & Evaluation    │
 │  src/models/trainer.py                              │
 │  run_sliding_window_pipeline()                      │
 │    for each fold:                                   │
 │      prepare_fold() → train_random_forest()         │
 │      → compute_fold_metrics()                       │
 └──────────────────────────┬──────────────────────────┘
                            │
                            ▼
 ┌─────────────────────────────────────────────────────┐
 │  Step 10 - Outputs                                  │
 │  Results/response_prediction/                       │
 │    rf_fold_N.pkl  ·  fold_N_meta.json               │
 │    fold_results.json  ·  aggregated_metrics.json    │
 │    feature_importance.csv  ·  pipeline.log          │
 └─────────────────────────────────────────────────────┘
```

---

## 3. Step 1 - Data Loading and Filtering

**File:** `src/features/features_combined.py` → `load_prediction_data()`

### Data loaded

| Table | Path | Purpose |
|---|---|---|
| `filled_history.parquet` | `data/raw/` | One row per (user, survey) invitation event |
| `lookup_surveys_complete.parquet` | `data/raw/` | Survey metadata (launchdate, invite count) |
| `categorized_surveys.csv` | `data/raw/` | Topic categories cat1/cat2/cat3 |

`filled_history` is read with `filters=[('generated', '==', False)]` to skip synthetically generated invitation rows. This reduces 33.9 M rows to ~2.17 M real invitation events.

### Survey quality filter

Survey-level response rate and invite count are computed directly from `filled_history` (not from the lookup table) to stay consistent with the filtered data:

```
survey_response_rate = count(completed == 2) / count(all invitations)
invite_count         = count(all invitations)

Keep survey if:
  SURVEY_RESPONSE_RATE_MIN ≤ survey_response_rate ≤ SURVEY_RESPONSE_RATE_MAX
  AND invite_count ≥ SURVEY_MIN_INVITES
```

**Current result:** 192 of 373 surveys pass → 1.81 M invitation rows.

### Data structures at end of Step 1

```python
fh_filtered    # pd.DataFrame - 1.81 M rows, all filled_history columns
survey_feats   # pd.DataFrame - 192 rows, columns:
               #   sid, db, launchdate_year, launchdate_month,
               #   launchdate_weekday, cat1_enc, cat2_enc, cat3_enc
cat_map        # dict - {cat1: {label: int}, cat2: ..., cat3: ...}
```

---

## 4. Step 2 - Point-in-Time Feature Computation

**File:** `src/features/user_features.py` → `compute_pit_user_features()`

This is the most critical step. Every feature is computed using **only history that precedes the current row's `invitedate`** for the same user. No information from after the invitation can enter the feature.

### Sorting requirement

```python
fh = fh.sort_values(['sendyid', 'invitedate']).reset_index(drop=True)
```

All subsequent operations depend on this ordering.

### Expanding-window features

For features derived by accumulating values over prior rows, pandas `groupby` + `cumcount` / `shift(1).cumsum()` are used:

```
For user U with rows sorted by invitedate:

  Row 0 (first invitation):
    pit_prior_invitations = 0          ← cumcount() = 0
    pit_prior_completions = 0          ← nothing to shift

  Row 1 (second invitation):
    pit_prior_invitations = 1          ← cumcount() = 1
    pit_prior_completions = completed[0] == 2 ? 1 : 0

  Row k:
    pit_prior_invitations = k
    pit_prior_completions = sum(completed[0..k-1] == 2)
```

The `shift(1, fill_value=0).cumsum()` pattern ensures row k only sums rows 0 through k-1, never k itself.

### Days since last completion - merge_asof approach

`shift + ffill` on `submitdate` would carry a same-day completion forward into a concurrent invitation, creating apparent negative values. Instead, a `pd.merge_asof` lookup is used:

```
For each row with invitedate = T:
  key = T − 1 nanosecond        ← strictly before T
  last_submitdate = last completion event with submitdate ≤ key
                    for the same sendyid

pit_days_since_last = (T − last_submitdate).days
Fallback (no prior completions): (T − first_subscribed_date).days, clipped to 0
```

Clipping to 0 handles ~8 % of rows where `first_subscribed_date > invitedate` (data quality issue - those users appear to have been invited before their official subscription date was recorded).

### Rolling 90-day completions - merge_asof approach

Computing a per-row rolling count naively would be O(n²). Instead, a cumulative event table is built and two `merge_asof` lookups subtract to get the window count:

```
events table: all completed rows, sorted by (sendyid, submitdate)
             with a running cumulative count per user

For each row with invitedate = T:
  cum_at_invite = cumulative completions at submitdate ≤ T − 1ns
  cum_at_cutoff = cumulative completions at submitdate ≤ (T − 90d) − 1ns

  pit_participations_90d = cum_at_invite − cum_at_cutoff   (clipped to 0)
```

Both lookups are O(n log n) via sorted merge rather than O(n²) brute force.

### Expanding mean of response delays

```python
delay_hours = (submitdate − invitedate).total_seconds() / 3600
# Only set for completed rows; non-completed rows → NaN

pit_avg_delay_hours = expanding mean of prior completed rows' delay_hours
                    = shift(1).expanding().mean()
                      (NaN rows are skipped by expanding().mean())
```

### Data structure at end of Step 2

`fh_filtered` with 8 additional columns:

```
pit_prior_invitations    int       0, 1, 2, ...
pit_prior_completions    float     0.0, 1.0, 2.0, ...
pit_response_rate        float     NaN until first invite, then [0, 1]
pit_completion_rate      float     NaN until first start, then [0, 1]
pit_days_since_last      float     ≥ 0
pit_avg_delay_hours      float     NaN until first completion
pit_panel_age_days       float     ≥ 0
pit_participations_90d   float     ≥ 0
```

---

## 5. Step 3 - Survey Feature Assembly

**File:** `src/features/features_combined.py` → `build_survey_features()`

Survey features are time-independent - all are known at launch time and carry no leakage risk.

### Launchdate components

```python
launchdate_year    = launchdate.year
launchdate_month   = launchdate.month         # 1–12
launchdate_weekday = launchdate.weekday()     # 0=Monday, 6=Sunday
```

### Category encoding

`cat1`, `cat2`, `cat3` from `categorized_surveys.csv` are string labels. They are encoded to integers with a fixed mapping:
- `'unknown'` (missing) → `0`
- All other labels sorted alphabetically → `1, 2, 3, …`

The mapping is saved in `cat_map` and must be reused at inference time to ensure consistent encoding across folds.

---

## 6. Step 4 - Feature Matrix Assembly

**File:** `src/features/features_combined.py` → `assemble_feature_matrix()`

```
fh_pit   (user features)
    +
survey_feats   (survey features, joined on ['sid', 'db'])
    +
static user columns: gebjahr, gender, edu, lang
    encoded with fixed mappings:
      edu:    A1=1, A2=2, A3=3, A4=4, A5=5  (ordinal)
      gender: F=1, M=2, X=3                 (nominal)
      lang:   de=1, fr=2, it=3              (nominal)
    +
target: y = (completed == 2).astype(int)
    =
dataset: one row per invitation, 20 feature columns + y
```

**Important:** `sid` alone is not unique -> surveys exist across multiple databases. All survey joins use `['sid', 'db']` as the composite key.

---

## 7. Step 5 - Sliding Window Validation

**File:** `src/models/trainer.py` → `generate_windows()`

### Window structure

```
                 WINDOW_SIZE_MONTHS
               ←──────────────────→
data:  ────────[════train════][test]──────────────────►
                              ←──→ TEST_SIZE_MONTHS
               │              │
               train_start    train_end = test_start
```

Each successive window shifts `train_start` forward by `STRIDE_MONTHS`.

### Number of folds generated

```
folds = floor((data_end − data_start − WINDOW_SIZE − TEST_SIZE) / STRIDE) + 1
```

With the full 2017–2026 dataset (~105 months), `WINDOW=6, TEST=3, STRIDE=3` produces ~32 folds (some skipped due to sparse data, actual count ~27).

### Why not a random split?

A random split would allow the model to train on a user's future behaviour (e.g., survey sent in 2024) while being tested on their past (2022). The time-ordered split guarantees the model never sees the future during training - matching real deployment conditions exactly.

---

## 8. Step 6 - Fold Preparation

**File:** `src/models/trainer.py` → `prepare_fold()`

For each fold, five operations are applied in order:

### 1. Date slicing

```python
train_df = dataset[(invitedate ≥ train_start) & (invitedate < train_end)]
test_df  = dataset[(invitedate ≥ test_start)  & (invitedate < test_end)]
```

### 2. Ramp-up filter

```python
train_df = train_df[train_df['pit_prior_invitations'] ≥ RAMP_UP_THRESHOLD]
test_df  = test_df[test_df['pit_prior_invitations']  ≥ RAMP_UP_THRESHOLD]
```

Users below the threshold have undefined or near-zero PIT features and would add noise.

> **PERFORMANCE_FEATURE_ONLY mode:** When `pit_prior_invitations` is not in the dataset (i.e. `PERFORMANCE_FEATURE_ONLY=True`), the ramp-up filter is skipped entirely — all rows are kept regardless of prior invitation count.

### 3. Next-survey de-duplication (optional, `--next-survey` flag)

```python
test_df = test_df.sort_values('invitedate').groupby('sendyid').first().reset_index()
```

Keeps only the earliest invitation per user in the test window, one prediction per user.

### 4. Pre-window summary features

Computed from `full_history` (all non-generated rows, not just filtered surveys):

```python
prior = full_history[invitedate < train_start]
stats = prior.groupby('sendyid').agg(
    pre_window_invitations = count(all rows),
    pre_window_completions = count(completed == 2)
)
```

These two features capture long-term engagement that falls before the training window and would otherwise be invisible to the model.

> **PERFORMANCE_FEATURE_ONLY mode:** Pre-window features are **not** added in this mode. The full_history lookup is skipped and `all_feat_cols` contains only `['pit_performance_score']`.

### 5. Imputation

Median fill values are computed from the training set and applied unchanged to the test set. Storing these values in `fold_N_meta.json` ensures inference uses the same fill values as training.

---

## 9. Step 7 - Model Training (Random Forest)

**File:** `src/models/trainer.py` → `train_random_forest()`

A fresh `RandomForestClassifier` is fitted independently for every fold. Key design decisions:

| Choice | Reason |
|---|---|
| `n_estimators=500` | Large ensemble for stable probability estimates across the full feature set. |
| `class_weight='balanced'` | Completions are ~21% of rows. Without balancing, the model learns to always predict "no completion" and still achieves 79% accuracy. |
| `max_depth=10` | Prevents individual trees from memorising user–survey pairs rather than learning generalisable patterns. |
| `min_samples_leaf=20` | Leaf nodes need ≥ 20 examples, preventing overfitting to rare user segments. |
| `max_features='log2'` | log₂(n_features) features per split decorrelates trees and reduces variance. |

The model outputs `predict_proba()[:, 1]`, the estimated probability that `completed == 2`. This score is used both for ranking (AUC) and for binary classification at `EVALUATION_THRESHOLD`.

### Hyperparameter tuning (`--tune` flag)

When enabled, a random search is run over `TUNING_BUDGET` configurations that jointly include RF hyperparameters **and** `window_size_months`. For each candidate:

1. A fresh set of folds is generated with that window size.
2. The RF is trained and evaluated on each fold.
3. Mean AUC-ROC across folds is the score.

Best configuration is saved to `Results/response_prediction/best_hyperparams.json` and used for the final run.

```python
param_dist = {
    'n_estimators':       [50, 100, 200, 300],
    'max_depth':          [5, 8, 10, 15, None],
    'min_samples_leaf':   [10, 20, 50],
    'max_features':       ['sqrt', 'log2'],
    'window_size_months': [3, 6, 12, 18, 24],
}
```

---

## 10. Step 8 - Optional: Symbolic Regression

**File:** `src/models/trainer.py` → `train_symbolic_regression()`

Enabled with `USE_SYMBOLIC_REGRESSION = True` (or `--sr` flag). Requires `pip install pysr`.

PySR evolves populations of mathematical expressions to fit the response probability. Only the top `SR_MAX_FEATURES` features ranked by RF importance are used, keeping formula complexity manageable.

```
Example output formula (illustrative):
  response_prob = 0.23 × pit_response_rate + 0.11 × log(pit_panel_age_days + 1)
                  − 0.04 × pit_days_since_last / 365
```

The formula is saved as a string in `fold_results.json` under `sr_best_equation`. SR results are complementary to RF, not a replacement, RF is used for scoring, SR for interpretability.

---

## 11. Step 9 - Evaluation

**File:** `src/models/evaluation.py` → `compute_fold_metrics()`

All metrics are computed on the test set of each fold using `y_test` (ground truth) and `y_prob` (RF predicted probabilities).

| Metric | Formula / Method | Calibration-free? | Baseline |
|---|---|---|---|
| AUC-ROC | Area under TPR vs FPR curve | Yes | 0.50 (random) |
| AUC-ROC 95 % CI | Bootstrap percentile over `BOOTSTRAP_N_SAMPLES` test-set resamples | Yes | — |
| AUC-PR | Area under Precision vs Recall curve | Yes | ≈ base rate (0.21) |
| Brier | `mean((y − p)²)` | **No** — penalises wrong absolute probabilities | `p×(1−p)` ≈ 0.17–0.20 |
| Precision | `TP / (TP + FP)` at threshold | No | base rate ≈ 0.21 |
| Recall | `TP / (TP + FN)` at threshold | No | 1.0 (flag everyone) |
| F1 | `2 × Precision × Recall / (Precision + Recall)` | No | — |
| Lift top-10% | `(response rate in top 10%) / (overall response rate)` | Yes | 1.0× |
| NDCG top-10% | Normalised DCG at top-10 % of ranked list (binary relevance) | Yes | — |
| NDCG top-20% | Normalised DCG at top-20 % of ranked list (binary relevance) | Yes | — |

> **Note on calibration:** Random Forest compresses predicted probabilities toward 0.5. The Brier score therefore reflects score compression rather than true predictive quality and is retained for reference only. All other metrics in the table that are marked "Yes" are rank-based and do not require calibrated probabilities.

After all folds complete, `aggregate_fold_metrics()` computes mean ± std across folds. Feature importances are averaged in `aggregate_feature_importance()`.

When `--compare-dir` is supplied (Step 5), `compare_fold_results()` is called: it matches folds by `(train_start, test_start)`, runs a **Wilcoxon signed-rank test** (two-sided, non-parametric) on the per-fold AUC-ROC deltas, and bootstraps a 95 % CI on the mean delta using `BOOTSTRAP_N_SAMPLES` resamples of the fold differences. The result is saved to `comparison.json`.

---

## 12. Step 10 - Output Artefacts

All outputs are written to `PREDICTION_RESULTS_DIR` (default: `Results/response_prediction/`).

| File | Contents                                                                 |
|---|---|
| `rf_fold_N.pkl` | Serialised `RandomForestClassifier` for fold N                           |
| `fold_N_meta.json` | `{"fill_values": {...}, "feature_cols": [...]}` - required for inference |
| `fold_results.json` | Per-fold metrics (incl. NDCG, AUC CI), all feature importances, window dates, dataset sizes |
| `aggregated_metrics.json` | Mean ± std ± min ± max for each metric across all folds                  |
| `feature_importance.csv` | Averaged feature importances: `feature, mean_importance, std_importance` |
| `dataset_stats.json` | Row count, user count, survey count, date range, response rate           |
| `best_hyperparams.json` | Best window size + RF params (only if `--tune` was used)                 |
| `sr_fold_N.pkl` | Serialised PySR model (only if `--sr` was used)                          |
| `comparison.json` | Wilcoxon test + bootstrap CI vs reference run (only if `--compare-dir` was used) |
| `pipeline.log` | Full log of the run                                                      |

### Loading a trained model for inference

```python
from src.models.predictor import ResponsePredictor

# Load the best fold by AUC-ROC
predictor = ResponsePredictor.from_best_fold(
    results_dir='Results/response_prediction/',
    metric='auc_roc'
)

# Score new invitation data
scores = predictor.predict(new_invitations_df, survey_feats=survey_feats_df)
# Returns DataFrame: sendyid, sid, db, invitedate, response_prob
```

---

## 13. Decision Framework

### After feature computation

```
PASS if:
  - Leakage check: pit_days_since_last ≥ 0 for all rows (logged as INFO)
  - Dataset not empty after survey filter
  - At least 2 folds generated for the chosen date range

INVESTIGATE if:
  - Leakage warning: rows with pit_days_since_last < 0 after clipping
    → check if first_subscribed_date >> invitedate is widespread
  - Very few folds (< 5): date range too narrow for chosen WINDOW + STRIDE
    → reduce WINDOW_SIZE_MONTHS or STRIDE_MONTHS
```

### After each fold

```
GOOD fold if:
  - AUC-ROC > 0.70
  - Both y_train and y_test have both classes present

SUSPICIOUS fold if:
  - AUC-ROC < 0.55 on an isolated fold
    → inspect the date range; may coincide with unusual survey activity
  - y_test is single-class (all 0 or all 1)
    → fold is skipped automatically; reduce TEST_SIZE_MONTHS or STRIDE_MONTHS

FAILED fold if:
  - Empty after ramp-up filter
    → data gap in that time period; fold is skipped automatically
```

### After all folds complete

```
STRONG result if:
  - Mean AUC-ROC > 0.80
  - AUC-PR > 3× base rate
  - Lift top-10% > 2.5×
  - NDCG top-10% > 0.65

ACCEPTABLE result if:
  - Mean AUC-ROC 0.70–0.80
  - AUC-PR > 2× base rate
  - Lift top-10% > 1.5×
  - NDCG top-10% > 0.55

INVESTIGATE if:
  - Mean AUC-ROC < 0.65
    → check for data leakage; inspect feature distributions
  - High variance across folds (std > 0.05 for AUC-ROC)
    → try larger WINDOW_SIZE_MONTHS for more stable training sets
  - Top features are survey categories, not user history
    → potential leakage; re-run leakage check
  - AUC-ROC CI is very wide (> 0.04) for most folds
    → test sets too small; increase TEST_SIZE_MONTHS or STRIDE_MONTHS

WHEN COMPARING AGAINST BASELINE (--compare-dir):
  - comparison.json p-value < 0.05 AND delta CI does not include 0
    → improvement is statistically significant
  - p-value ≥ 0.05 OR CI straddles 0
    → difference may be fold noise; do not overclaim
```

---

## 14. Troubleshooting

| Issue | Symptom | Root cause | Fix |
|---|---|---|---|
| PyArrow overflow | `ArrowInvalid: overflow` on date subtraction | Mixed PyArrow/NumPy datetime types | Fixed in code: all dates cast to `datetime64[ns]` |
| Merge key NaT error | `Merge keys contain null values` | NaT in `invitedate` or `submitdate` | Fixed in code: NaT rows excluded from merge, assigned 0 |
| Leakage warning | `pit_days_since_last < 0` rows | `first_subscribed_date > invitedate` (data quality) | Fixed in code: clipped to 0; investigate data source |
| Empty folds | `Empty split for window; skipping` | No data in that date range after filtering | Expected for early windows before surveys accumulate |
| AUC = NaN | Single class in test set | Very small test window or sparse survey | Increase `TEST_SIZE_MONTHS` or `WINDOW_SIZE_MONTHS` |
| Slow feature computation | >30 min for 1.8 M rows | `expanding().mean()` in groupby | Expected; full dataset requires 5–10 min on modern hardware |
| Low AUC across all folds | <0.60 | Data quality issue or misconfiguration | Check `pit_prior_invitations` distribution; ensure ramp-up filter is active |
| High variance across folds | AUC std > 0.08 | Training windows too small | Increase `WINDOW_SIZE_MONTHS` (or use `--tune`) |
| Memory error | OOM during feature computation | 1.8 M rows × many columns | Process a date subset first; 16 GB RAM required for full run |

---

*For feature formulas and encoding details, see [`feature-reference.md`](feature-reference.md)*
*For all configurable parameters, see [`settings-reference.md`](settings-reference.md)*