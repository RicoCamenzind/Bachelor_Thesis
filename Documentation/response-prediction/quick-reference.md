# Response Prediction - Quick Reference

---

## Run Commands

```bash
# Full run on all data (~27 folds, ~30–60 min)
python run_response_prediction_pipeline.py

# Quick validation on 2 years only (~2 folds, ~2–5 min)
python run_response_prediction_pipeline.py --subset-years 2022 2023

# One prediction per user per fold (de-duplicates test to each user's first upcoming invitation)
python run_response_prediction_pipeline.py --next-survey

# Hyperparameter search (window size + RF params, ~20× slower)
python run_response_prediction_pipeline.py --tune

# Also train symbolic regression per fold (requires: pip install pysr)
python run_response_prediction_pipeline.py --sr

# Baseline run: single-feature model (pit_performance_score only)
python run_response_prediction_pipeline.py --performance-only \
    --results-dir Results/response_prediction_baseline

# Compare a full run against a reference run (Wilcoxon test on paired fold AUCs)
python run_response_prediction_pipeline.py \
    --results-dir Results/response_prediction \
    --compare-dir Results/response_prediction_baseline

# Combine flags
python run_response_prediction_pipeline.py --subset-years 2022 2023 --next-survey --tune
```

---

## Output Files

All written to `Results/response_prediction/` (configurable with `--results-dir`).

| File | Contents |
|---|---|
| `dataset_stats.json` | Row count, user count, survey count, date range, response rate |
| `fold_results.json` | Per-fold metrics, permutation test, and top features |
| `aggregated_metrics.json` | Mean ± std across all folds for every metric |
| `permutation_significance.json` | Fisher-combined p-value across all folds (label-permutation test) |
| `feature_importance.csv` | Average feature importances across folds, sorted descending |
| `rf_fold_<N>.pkl` | Trained Random Forest for fold N |
| `fold_<N>_meta.json` | Fill values (imputation) and feature list for fold N |
| `best_hyperparams.json` | Best config from `--tune` run |
| `sr_fold_<N>.pkl` | PySR symbolic model for fold N (only with `--sr`) |
| `comparison.json` | Wilcoxon test result vs reference run (only with `--compare-dir`) |
| `pipeline.log` | Full execution log |

---

## Performance at a Glance

Results from full dataset validation (~27 folds, default mode):

| Metric          | Result         | Baseline          | Interpretation                                                                       |
| --------------- | -------------- | ----------------- | ------------------------------------------------------------------------------------ |
| AUC-ROC         | **0.842**      | 0.50 (random)     | Strong ranking — correctly orders 84% of completer/non-completer pairs               |
| AUC-ROC 95 % CI | see per-fold   | —                 | Bootstrap CI; width reflects test-set size and score separation                      |
| AUC-PR          | **0.585**      | ~0.21 (base rate) | ~2.8× above random; good precision under class imbalance                             |
| Brier score     | **0.159**      | 0.17–0.20         | Better than constant predictor; note: scores not calibrated — use as rough indicator |
| Precision @0.5  | **0.455**      | 0.21 (base rate)  | 2.2× improvement                                                                     |
| Recall @0.5     | **0.765**      | —                 | Catches roughly 3 in 4 actual completers                                             |
| F1              | **0.565**      | —                 | Balanced summary at default threshold                                                |
| Lift top-10%    | **3.3×**       | 1.0×              | Top 10% of scored users respond at 3.3× the average rate                             |
| NDCG top-10%    | see latest run | —                 | Ranking quality within top decile; calibration-free; 1.0 = perfect order             |
| NDCG top-20%    | see latest run | —                 | Ranking quality within top quintile; calibration-free; 1.0 = perfect order           |

> **Practical use:** Treat `response_prob` as a **ranking score**, not a true probability. Use it to sort invite lists, not to set precise send thresholds. AUC-ROC, AUC-PR, Lift, and NDCG are all rank-based (calibration-free); Brier score is not meaningful without calibration but is retained for reference.

---

## Top Features

| Rank | Feature | Importance | What it captures |
|---|---|---|---|
| 1 | `pit_response_rate` | 0.221 | Lifetime response fraction (completions / invitations) |
| 2 | `pit_days_since_last` | 0.158 | Days since last completion - recency |
| 3 | `pit_prior_completions` | 0.133 | Absolute number of past completions |
| 4 | `pre_window_completions` | 0.125 | Completions before the training window |
| 5 | `lang` | 0.075 | Panel language - demographic signal |
| 6 | `gender` | 0.074 | Gender - demographic signal |
| 7+ | `edu`, demographics, survey date, categories | 0.22 combined | Secondary signals |

The top 4 features explain ~64% of model importance. All four are direct engagement history signals. With the 6-month training window, demographics (`lang`, `gender`, `edu`) play a larger role than in longer-window runs.

---

## Key Parameters

| Parameter | Default | When to change |
|---|---|---|
| `WINDOW_SIZE_MONTHS` | `6` | Longer window = more training data but potentially stale patterns. Tuned automatically with `--tune`. |
| `TEST_SIZE_MONTHS` | `3` | How far ahead each fold predicts. `3` = one calendar quarter. |
| `RAMP_UP_THRESHOLD` | `3` | Raise if you want to filter more sparse-history users from evaluation. |
| `SURVEY_RESPONSE_RATE_MIN/MAX` | `0.1 / 0.8` | Adjust to include/exclude unusual surveys. |
| `EVALUATION_THRESHOLD` | `0.5` | Lower to increase recall at cost of precision. Tune to your cost ratio. |
| `RF_CLASS_WEIGHT` | `'balanced'` | Set to `None` if class imbalance is not a concern. |
| `INCLUDE_PERFORMANCE_FEATURE` | `True` | Set `False` to drop `pit_performance_score` from the feature set entirely. |
| `PERFORMANCE_FEATURE_ONLY` | `False` | Set `True` (or use `--performance-only`) for a single-feature baseline run. |
| `BOOTSTRAP_N_SAMPLES` | `500` | Resamples for AUC-ROC CI and comparison delta CI. Higher = tighter bounds, longer runtime. |
| `PERMUTATION_N_SAMPLES` | `1000` | Label shuffles for the per-fold permutation significance test. Higher = smoother null distribution, slower runtime. |

Full parameter descriptions: [settings-reference.md](settings-reference.md)

---

## Prediction Modes

| Mode | Command flag | Test set | Best for |
|---|---|---|---|
| Default | *(none)* | All invitations in test window | Estimating overall model performance |
| Next-survey | `--next-survey` | First upcoming invitation per user | Prioritising an invite list before a campaign |

---

## Loading a Trained Model

```python
from src.models.predictor import ResponsePredictor

# Load the best fold by AUC-ROC
predictor = ResponsePredictor.from_best_fold(
    results_dir='Results/response_prediction/',
    metric='auc_roc'
)

# Score new invitations
# invitations: DataFrame with sendyid, invitedate, completed, first_subscribed_date, gebjahr, gender, edu, lang
# survey_feats: DataFrame with sid, db, launchdate, cat1_enc, cat2_enc, cat3_enc
scores = predictor.predict(invitations, survey_feats)
# Returns: DataFrame with response_prob column in [0, 1]
```

---

## Common Issues

| Symptom | Likely cause | Fix |
|---|---|---|
| No folds produced | Date range too narrow after filtering | Use `--subset-years` with at least 2 years; check survey filter settings |
| AUC < 0.5 warning | Label flip or data issue | Verify `completed == 2` is the positive class; check date columns |
| `merge_asof` error | Unsorted timestamps | `invitedate` must be monotone after `sort_values`; check for NaT |
| Very few rows after ramp-up | `RAMP_UP_THRESHOLD` too high or data too sparse | Lower threshold or check data loading |
| Brier score ≈ baseline | Expected - RF compresses probabilities | Use AUC-ROC/AUC-PR for ranking quality; apply Platt scaling if calibrated probs needed |

---

*Full details: [pipeline-overview.md](pipeline-overview.md) · [workflow.md](workflow.md) · [feature-reference.md](feature-reference.md) · [settings-reference.md](settings-reference.md)*