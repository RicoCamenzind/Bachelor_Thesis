# Response Prediction Pipeline

## Problem Statement

The panel has ~144 000 users. Every time a new survey is launched it is sent to some subset of them. The pipeline answers one question:

> **Given a user's full participation history up to the moment an invitation is sent, how likely are they to complete that survey?**

This is a binary classification problem. The label is `1` if the user completed the survey (`completed == 2`), `0` otherwise.

---

## Data Foundation

| Source | Filter | Result |
|---|---|---|
| `filled_history.parquet` | `generated == False` | ~2.17 M real invitation events, 2017–2026 |
| Survey quality filter | response rate ∈ [0.10, 0.80] AND ≥ 100 invitations | 192 of 373 surveys, ~1.81 M rows |

Surveys outside the response-rate window are excluded because surveys with very low rates are too niche to learn from, and surveys with very high rates are likely mandatory or highly incentivised - a different behavioural phenomenon.

---

## Feature Engineering - Point in Time

Every feature must only use information that existed **at the moment the invitation was sent** (`invitedate`). Using anything after that date would constitute future leakage and invalidate evaluation metrics.

The implementation sorts all invitation events chronologically per user and computes each feature as an expanding window: each row only sees rows that come earlier in that user's history.

### User Behavioural Features (point-in-time)

| Feature | What it captures |
|---|---|
| `pit_prior_invitations` | How many surveys this user was invited to before this one |
| `pit_prior_completions` | How many of those they actually completed |
| `pit_response_rate` | `completions / invitations` - general willingness to participate |
| `pit_completion_rate` | `completions / surveys started` - finishing rate among those opened |
| `pit_days_since_last` | Days since their last completed survey at this exact moment; falls back to panel age if never completed |
| `pit_avg_delay_hours` | Expanding mean of hours between invitation and submission in prior completions |
| `pit_panel_age_days` | Days since first subscription at invitation time |
| `pit_participations_90d` | Completions in the 90 days immediately before this invitation |
| `pit_performance_score` | Weighted rolling completion rate over the last N invitations; weight decays by recency (configurable: log / exp / linear / uniform / harmonic). Controlled by `INCLUDE_PERFORMANCE_FEATURE` and `PERFORMANCE_FEATURE_ONLY`. |

> **Implementation note:** `pit_days_since_last` uses `merge_asof` with `submitdate < invitedate` (strictly before) so a completion submitted on the same day as a concurrent invitation is never counted as prior history.

### Static User Demographics

These are carried directly on the invitation record and require no time adjustment.

| Feature | Encoding |
|---|---|
| `gebjahr` | Birth year, numeric |
| `gender` | Nominal: F=1, M=2, X=3, Unknown=0 |
| `edu` | **Ordinal**: A1=1 (lowest education) … A5=5 (highest) |
| `lang` | Nominal: de=1, fr=2, it=3, Unknown=0 |

`edu` is deliberately ordinal because the underlying construct (educational level) has a natural order.

### Survey Characteristics

All known at survey launch time - no leakage.

| Feature | Notes |
|---|---|
| `launchdate_year` | Captures long-term trend shifts |
| `launchdate_month` | Seasonal effects |
| `launchdate_weekday` | Day-of-week effects (0 = Monday) |
| `cat1_enc / cat2_enc / cat3_enc` | Topic categories, integer-encoded; `unknown = 0` |

### Per-Fold Pre-Window Features

Added at training time, not during point-in-time computation.

| Feature | Notes |
|---|---|
| `pre_window_invitations` | Total invitations before the training window starts |
| `pre_window_completions` | Total completions before the training window starts |

These capture long-term engagement history that lies outside the current training window.

**Total: up to 21 features per prediction row** (20 when `INCLUDE_PERFORMANCE_FEATURE = False`; 1 when `PERFORMANCE_FEATURE_ONLY = True` for baseline runs).

---

## Temporal Cross-Validation

A random train/test split cannot be used: it would expose the model to a user's future behaviour during training. Instead, the pipeline uses **sliding window temporal validation**.

```
Timeline ──────────────────────────────────────────────────────────►

 Fold 1   [══ train (6m) ══][test (3m)]
 Fold 2      [══ train (6m) ══][test (3m)]
 Fold 3         [══ train (6m) ══][test (3m)]
                  stride = 3m →
```

For each fold:

1. Invitations with `invitedate` in the **training window** form the training set.
2. The immediately following **test window** forms the test set.
3. The **ramp-up filter** removes users with fewer than 3 prior invitations from both sets - their features are too sparse to be meaningful.
4. **Pre-window summary features** are computed from history strictly before the training window starts.
5. **Imputation fill values** (medians by default) are fitted on the training set and applied unchanged to the test set - no look-ahead.

With `STRIDE = 3 months`, `TEST_SIZE = 3 months`, and data spanning ~105 months (2017–2026), this produces roughly 27 independent evaluation folds on the full dataset.

---

## Prediction Modes

### Default - all invitations in the test window
> *"Given this user's history, will they complete **this specific survey**?"*

Each invitation in the test period is a separate prediction row. A user invited to 4 surveys in January appears 4 times.

### `--next-survey` - one prediction per user
> *"Given this user's history, will they respond the **next time** we contact them?"*

The test set is de-duplicated to the **earliest invitation per user** in the test window. Each user appears exactly once. This mode is appropriate for **prioritising an invite list** before a campaign send.

---

## Model: Random Forest

A `RandomForestClassifier` (scikit-learn) is trained independently on each fold.

| Hyperparameter | Value | Rationale |
|---|---|---|
| `n_estimators` | 500 | Ensemble size - more is stabler but slower |
| `max_depth` | 10 | Limits overfitting; trees cannot memorise individual users |
| `min_samples_leaf` | 20 | A leaf needs ≥ 20 examples |
| `max_features` | `'log2'` | Each split considers log₂(n_features) random features - decorrelates trees |
| `class_weight` | `'balanced'` | Upweights the minority class (~21% completions) |

The model outputs a **probability** in [0, 1] for the positive class (completion). This is used directly as the response propensity score.

### Optional: Symbolic Regression (PySR)

When `USE_SYMBOLIC_REGRESSION = True`, a PySR model is additionally trained on the top `SR_MAX_FEATURES` features ranked by RF importance. It produces a closed-form mathematical expression that is human-readable and interpretable. Disabled by default.

---

## Evaluation Metrics

All metrics are computed on the held-out test set for every fold, then averaged.

### AUC-ROC *(area under the receiver operating characteristic curve)*

**What it measures:** How well the model **ranks** users by their true response probability. At every possible decision threshold, it plots the true-positive rate against the false-positive rate. The area under that curve is AUC-ROC.

| Value | Meaning |
|---|---|
| 0.50 | No better than random ordering |
| 0.70 | Acceptable discriminator |
| 0.80 | Strong discriminator |
| 1.00 | Perfect ranking |

**What it does not measure:** Whether the absolute probability values are correct. A model that perfectly ranks all users but outputs scores of only 0.49 and 0.51 still achieves AUC-ROC = 1.0.

**Result: 0.842** - the model correctly ranks a randomly chosen completer above a randomly chosen non-completer in 84% of cases.

---

### AUC-PR *(area under the precision-recall curve)*

**What it measures:** How well the model identifies actual completers among its top-ranked predictions. It plots precision (what fraction of predicted completers actually complete) against recall (what fraction of all completers are captured) across all thresholds.

**Why it matters here:** With a class imbalance of ~21% completers, AUC-ROC can look good even for a poor model because the majority class (non-completers) dominates. AUC-PR is more informative under imbalance.

**Baseline:** A model outputting random scores achieves AUC-PR ≈ base rate ≈ 0.21.

**Result: 0.585** - roughly 2.8× above the random baseline.

---

### Brier Score

**What it measures:** Mean squared error between predicted probability and true binary label: `mean((y_true − y_prob)²)`. Lower is better.

**Baseline:** A model that always predicts the sample mean `p` achieves `p × (1 − p)`. For `p = 0.21` this equals **0.166**; for `p = 0.27` it equals **0.197**.

**What it adds:** Unlike AUC metrics, the Brier score penalises overconfident wrong predictions. A model predicting 0.95 for a non-completer is penalised far more than one predicting 0.55.

**Result: 0.159** - better than the constant-prediction baseline. This reflects a known property of Random Forest: it compresses probabilities toward 0.5, so calibration (absolute probability accuracy) is modest even when ranking (AUC-ROC) is strong. The ordering is good; the probability scale is not perfectly calibrated.

> **Practical implication:** Treat `response_prob` as a **ranking score**, not as a true probability. Post-hoc calibration (e.g. Platt scaling or isotonic regression) can improve the absolute values if needed.

---

### Precision, Recall, F1 at threshold 0.5

These convert the continuous probability into a hard binary decision at `EVALUATION_THRESHOLD = 0.5`.

| Metric | Definition | Result |
|---|---|---|
| **Precision** | Of all users predicted to complete, what fraction actually does | 0.455 (base rate: 0.21 → 2.2× better) |
| **Recall** | Of all users who actually complete, what fraction is captured | 0.765 - catches roughly 3 in 4 completers |
| **F1** | Harmonic mean of precision and recall | 0.565 |

**Important:** All three depend entirely on the chosen threshold. Lowering the threshold increases recall (more completers caught) at the cost of precision (more false positives). The optimal threshold depends on the operational cost ratio between missing a completer and sending an unnecessary invitation.

---

### Lift at Top Decile

**What it measures:** Among the top 10% of users ranked by the model's predicted probability, how much higher is the actual response rate compared to the overall average?

```
lift = (response rate in top 10%) / (overall response rate)
```

**Why it matters operationally:** If invitation capacity is limited (cost, panel fatigue), lift quantifies the benefit of using the model to select who to contact.

**Result: 3.3×** - the top 10% of model-scored users respond at roughly 3.3× the rate of the average user. For a survey with a typical 21% response rate, the model-selected top 10% yields approximately 69% response.

---

### NDCG at Top 10 % and Top 20 %

**What it measures:** Normalised Discounted Cumulative Gain (NDCG) measures the **quality of the ranking** within the top-K fraction of the predicted score list. Unlike Lift, which only checks whether responders appear in the top bucket, NDCG penalises imperfect ordering within that bucket: a responder ranked 1st contributes more than one ranked at the boundary of the top 10%.

```
NDCG@K = DCG@K / IDCG@K

DCG@K  = Σ (relevance_i / log2(i + 1))   for positions i = 1…K
IDCG@K = DCG@K of the ideal (perfect) ranking
```

For binary labels (0/1), relevance is 1 for completers and 0 for non-completers.

**Why it is meaningful here:** Scores are not calibrated (Random Forest compresses probabilities toward 0.5), so the absolute values are not trustworthy. NDCG is **rank-based** and therefore calibration-free. It directly quantifies what matters practically: how well the model orders users when building a prioritised invite list.

| Value | Meaning |
|---|---|
| 1.0 | Perfect ranking within top-K |
| > base rate | Better than random within top-K |
| ≈ base rate | No useful ranking information |

**Result:** See latest `aggregated_metrics.json` for current values.

---

### AUC-ROC Bootstrap Confidence Interval

Each fold's AUC-ROC is accompanied by a **95 % bootstrap confidence interval** computed by resampling the test set `BOOTSTRAP_N_SAMPLES` times (default 500) with replacement and recalculating AUC on each resample.

**What it tells you:** The width of the interval reflects how stable the AUC estimate is for that specific fold. Wider intervals arise from smaller test sets or borderline-separable data. In the aggregated output, the mean of the lower and upper bounds across folds is reported.

**Why bootstrap, not a parametric CI:** The AUC distribution over test-set resamples is not Gaussian in general — especially for small folds or extreme AUC values — so percentile bootstrap intervals are more appropriate than z-score-based alternatives.

The CI is calibration-free: it only requires the rank ordering of scores, not their absolute values.

---

### Permutation Significance Test

Runs automatically on every fold. Tests the null hypothesis that the model has **no predictive power** by shuffling the true labels `PERMUTATION_N_SAMPLES` times (default 1 000) and recomputing AUC-ROC on the shuffled data each time. The empirical p-value is the fraction of permuted AUCs that are ≥ the observed AUC (one-sided upper tail).

**Why label permutation instead of just checking AUC > 0.5:** Under class imbalance the null AUC is always 0.5 in expectation, but the variance of the null distribution depends on the test-set size. With small folds an AUC of 0.62 may not be statistically distinguishable from chance. The permutation test accounts for this by building the null distribution empirically.

**Per-fold output** (stored in `fold_results.json` → `permutation_test`):

| Field | Meaning | Good value |
|---|---|---|
| `observed_auc` | Model's real AUC-ROC on this fold | Cross-check against `metrics.auc_roc` |
| `null_mean` | Mean AUC under label-permutation null | Should be ≈ 0.50 |
| `null_std` | Spread of the null distribution | Reflects fold size; smaller folds → wider null |
| `p_value` | Fraction of permuted AUCs ≥ observed AUC | **Lower is better**; target < 0.05 |
| `significant_at_05` | `p_value < 0.05` | `true` = model beats chance at 95 % confidence |

**Aggregated output** (saved to `permutation_significance.json`), using **Fisher's combined probability method** to combine the k per-fold p-values into a single χ² statistic:

```
χ²  =  −2 · Σ ln(pᵢ)   ~  χ²(2k)  under the joint null
```

| Field | Meaning | Good value |
|---|---|---|
| `n_folds` | Folds with a valid p-value | — |
| `n_significant_folds` | Folds significant at α = 0.05 | Higher is better; ideally all/most folds |
| `mean_p_value` / `median_p_value` | Average per-fold p-values | **Lower is better**; well below 0.05 |
| `fisher_chi2` | Fisher's χ² statistic | Higher = stronger combined evidence |
| `fisher_p_value` | Combined p-value across all folds | **Lower is better**; headline significance number |
| `significant_at_05` | `fisher_p_value < 0.05` | `true` = consistently above chance across all time periods |

**Typical thesis reporting:** *"The model was significantly better than chance across all folds (Fisher p = X; N/M folds individually significant at α = 0.05)."*

---

### Model Comparison: Wilcoxon Signed-Rank Test

When `--compare-dir` is supplied, the pipeline loads `fold_results.json` from the reference directory, matches folds by `(train_start, test_start)`, and computes:

- **Mean delta AUC** and a **95 % bootstrap CI on the mean delta** (from `BOOTSTRAP_N_SAMPLES` resamples of the per-fold differences)
- **Wilcoxon signed-rank test** (two-sided) on the per-fold AUC differences

The Wilcoxon test is non-parametric, does not assume normally distributed fold AUCs, and is appropriate for the ~26 paired observations produced by the sliding-window setup. A p-value < 0.05 indicates that the difference in AUC between the two runs is statistically significant beyond what fold-to-fold variance alone can explain.

Results are printed to the console and saved to `comparison.json` in the output directory.

---

## Performance Summary

Results from full dataset validation (~27 folds, default mode):

| Metric              | Mean ± std    | Interpretation                                                                 |
| ------------------- | ------------- | ------------------------------------------------------------------------------ |
| AUC-ROC             | 0.842 ± 0.017 | Strong discriminator, well above 0.5 random baseline                           |
| AUC-ROC 95 % CI     | see per-fold  | Bootstrap CI per fold; width reflects test-set size and separation difficulty  |
| AUC-PR              | 0.585 ± 0.054 | ~2.8× above random baseline of 0.21                                            |
| Brier score         | 0.159 ± 0.016 | Better than constant predictor (0.17–0.20); note: not calibrated, use as rough indicator only |
| Precision @0.5      | 0.455 ± 0.066 | 2.2× base rate                                                                 |
| Recall @0.5         | 0.765 ± 0.074 | Catches roughly 3 of 4 actual completers                                       |
| F1                  | 0.565 ± 0.045 | Balanced summary                                                               |
| Lift top-10%        | 3.29× ± 0.50  | Directly actionable for invite-list prioritisation                             |
| NDCG top-10%        | see latest run | Ranking quality within top decile; 1.0 = perfect order                        |
| NDCG top-20%        | see latest run | Ranking quality within top quintile; 1.0 = perfect order                      |

---

## Feature Importance

Top 10 features by mean RF impurity importance across folds:

| Rank | Feature                  | Mean importance |
| ---- | ------------------------ | --------------- |
| 1    | `pit_response_rate`      | 0.221           |
| 2    | `pit_days_since_last`    | 0.158           |
| 3    | `pit_prior_completions`  | 0.133           |
| 4    | `pre_window_completions` | 0.125           |
| 5    | `lang`                   | 0.075           |
| 6    | `gender`                 | 0.074           |
| 7    | `edu`                    | 0.071           |
| 8    | `gebjahr`                | 0.039           |
| 9    | `cat1_enc`               | 0.039           |
| 10   | `launchdate_month`       | 0.038           |

The top four features together account for ~64% of model importance. They all directly capture **engagement history**: response rate, recency, absolute completion count, and long-term participation. Compared to earlier runs with a 12-month training window, demographics (`lang`, `gender`, `edu`) and survey seasonality (`launchdate_month`) now play a notably larger role - with a 6-month window, shorter behavioural history makes demographic signals more useful.

---

## Honest Caveats

| Concern | Detail |
|---|---|
| Brier score ≈ constant baseline | RF probability compression - probabilities are scores, not true probabilities |
| Demographics now more prominent | With a 6-month window, `lang`/`gender`/`edu` rank 5–7; driven by shorter behavioural history per fold |
| Higher variance across folds | AUC-PR std = 0.054, Lift std = 0.50 - quarterly folds span more diverse survey populations; expected with stride = 3m |
| Data quality | ~8% of rows have `first_subscribed_date > invitedate`; these are clipped to 0 days panel age |
| Threshold sensitivity | Precision/Recall at 0.5 assumes equal costs; should be tuned for operational requirements |

---

## How to Run

```bash
# Full dataset
python run_response_prediction_pipeline.py

# Subset for quick validation (recommended first)
python run_response_prediction_pipeline.py --subset-years 2022 2023

# Next-survey mode (one prediction per user per fold)
python run_response_prediction_pipeline.py --next-survey

# With hyperparameter tuning (window size + RF params)
python run_response_prediction_pipeline.py --tune

# With Symbolic Regression (requires PySR)
python run_response_prediction_pipeline.py --sr

# Baseline run: train with pit_performance_score as the only feature
python run_response_prediction_pipeline.py --performance-only \
    --results-dir Results/response_prediction_baseline

# Compare full model against baseline (Wilcoxon test on paired fold AUCs)
python run_response_prediction_pipeline.py \
    --results-dir Results/response_prediction \
    --compare-dir Results/response_prediction_baseline
```

Outputs are written to `Results/response_prediction/` by default; use `--results-dir` to redirect.

---

## Related Files

| File | Role |
|---|---|
| `config/settings.py` | All hyperparameters (survey filters, window sizes, RF params) |
| `src/features/user_features.py` | Point-in-time feature computation |
| `src/features/features_combined.py` | Data loading, survey features, feature matrix assembly |
| `src/models/trainer.py` | Sliding-window loop, RF training, SR training |
| `src/models/evaluation.py` | Metrics computation and aggregation |
| `src/models/predictor.py` | `ResponsePredictor` class for scoring new data |
| `run_response_prediction_pipeline.py` | Main entry point |
