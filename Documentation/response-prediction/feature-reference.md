# Response Prediction - Feature Reference

Up to 21 features make up each prediction row, depending on settings. Features are grouped by origin; all must be computable strictly from information available **at the moment the invitation was sent** (`invitedate`).

- **Default mode** (`INCLUDE_PERFORMANCE_FEATURE=True`): 21 features
- **Without performance score** (`INCLUDE_PERFORMANCE_FEATURE=False`): 20 features
- **Baseline mode** (`PERFORMANCE_FEATURE_ONLY=True`): 1 feature (`pit_performance_score` only; pre-window features also excluded)

---

## Point-in-Time User Behavioural Features

Computed in `src/features/user_features.py → compute_pit_user_features()`.

Implementation approach: rows are sorted by `['sendyid', 'invitedate']`. All values are computed as expanding windows - each row only sees earlier rows for the same user.

---

### `pit_prior_invitations`

**What it is:** How many surveys this user was invited to before the current invitation.

**Formula:**
```
pit_prior_invitations[i] = count of rows j where j < i and sendyid[j] == sendyid[i]
```

**Implementation:** `groupby('sendyid').cumcount()` - gives row index within group, which equals the number of prior rows (0-indexed).

**Edge case:** First-ever invitation → value is 0. The ramp-up filter (`RAMP_UP_THRESHOLD = 3`) subsequently drops any row where this value is below the threshold. In `PERFORMANCE_FEATURE_ONLY` mode this column is absent from the feature matrix, so the ramp-up filter is skipped entirely.

**Range:** 0, 1, 2, … (unbounded)

---

### `pit_prior_completions`

**What it is:** How many of the user's prior invitations resulted in a completed survey (`completed == 2`).

**Formula:**
```
pit_prior_completions[i] = sum of (completed[j] == 2) for j < i, same user
```

**Implementation:** Boolean mask (`completed == 2`) cast to int, then `groupby.transform(lambda x: x.shift(1, fill_value=0).cumsum())`. The `shift(1)` ensures the current row's own outcome is never included.

**Edge case:** No prior completions → 0.

**Range:** 0 … pit_prior_invitations

---

### `pit_response_rate`

**What it is:** The fraction of prior invitations the user completed. General willingness to participate.

**Formula:**
```
pit_response_rate = pit_prior_completions / pit_prior_invitations
```

**Edge case:** `pit_prior_invitations == 0` → response rate is undefined; filled with NaN, imputed with training-set median at fold time.

**Range:** [0, 1]

**Feature importance:** Consistently ranked #1 across folds (~28% of RF importance). The single strongest predictor of future engagement.

---

### `pit_completion_rate`

**What it is:** Among surveys the user started (opened and at least partially answered), what fraction did they finish.

**Formula:**
```
pit_completion_rate = prior_completions / prior_starts
```
where `prior_starts` = count of rows where `completed ∈ {1, 2}` before current invitation.

**Edge case:** No prior starts → NaN → imputed.

**Range:** [0, 1]

**Distinction from `pit_response_rate`:** Response rate counts all invitations in the denominator; completion rate counts only started surveys. A user who ignores most invitations but always finishes what they start will have a low response rate and a high completion rate.

---

### `pit_days_since_last`

**What it is:** How many days have elapsed since the user's most recent completed survey, measured at the exact moment this invitation was sent.

**Formula:**
```
pit_days_since_last = invitedate − max(submitdate[j]) for j < i, same user, completed[j] == 2
```

If the user has never completed a survey before this invitation, falls back to panel age (`pit_panel_age_days`).

**Implementation:** `pd.merge_asof` with `key = invitedate − 1 nanosecond`. The 1 ns subtraction enforces strict inequality (submissions on exactly the same date as the current invitation are excluded).

**Why `merge_asof`:** A loop over user groups would be O(n × u) where u is users. `merge_asof` is O(n log n) and operates on the globally sorted timestamp column.

**Edge case - data quality:** ~8% of rows have `first_subscribed_date > invitedate` (user subscribed after they were invited, a data inconsistency). When used as fallback this would yield a negative age. Both `pit_days_since_last` and `pit_panel_age_days` are clipped to `lower=0`.

**Range:** [0, ∞) days

**Feature importance:** Ranked #3 (~18%). Captures recency of engagement; users who completed a survey recently are more likely to complete the next one.

---

### `pit_avg_delay_hours`

**What it is:** The average number of hours between invitation and submission across all prior completions.

**Formula:**
```
pit_avg_delay_hours[i] = mean of (submitdate[j] − invitedate[j]) in hours
                         for j < i, same user, completed[j] == 2
```

**Implementation:** Delay in hours computed per-row for completions only (`NaN` for non-completions). Then `groupby.transform(lambda x: x.shift(1).expanding().mean())` - `shift(1)` excludes current row; `expanding()` gives cumulative mean.

**Edge case:** No prior completions → NaN → imputed.

**Range:** [0, ∞) hours (typically 0–72h)

**Interpretation:** Users who respond quickly to survey invitations tend to be highly engaged panel members.

---

### `pit_panel_age_days`

**What it is:** How long the user has been a panel member at the time of this invitation.

**Formula:**
```
pit_panel_age_days = invitedate − first_subscribed_date   (clipped to 0)
```

**Edge case - data quality:** ~129,000 users (out of ~144,000) have `first_subscribed_date > invitedate` in at least one row. These rows produce a negative raw value. Clipped to 0 with a logged warning.

**Range:** [0, ∞) days

---

### `pit_participations_90d`

**What it is:** Number of surveys the user completed in the 90 days immediately before this invitation.

**Formula:**
```
pit_participations_90d[i] = count of rows j where:
    invitedate[i] − 90 days ≤ submitdate[j] < invitedate[i]
    and sendyid[j] == sendyid[i]
    and completed[j] == 2
```

**Implementation:** Two `merge_asof` lookups on cumulative completions:
1. Cumulative completions strictly before `invitedate` (upper bound)
2. Cumulative completions strictly before `invitedate − 90 days` (lower bound)

The difference gives completions in the 90-day window.

**Why it adds value beyond `pit_prior_completions`:** Recent engagement matters more than lifetime totals. A user who was very active years ago but inactive recently behaves differently from a recently active user with fewer total completions.

**Range:** [0, ∞) (bounded by 90d / typical survey frequency ≈ 0–15)

---

### `pit_performance_score`

**What it is:** A weighted rolling completion rate over the user's last `PERFORMANCE_WINDOW_SIZE` invitations (default: 6), where more recent invitations carry higher weight. Captures the user's recent engagement trajectory rather than their lifetime average.

**Formula:**
```
pit_performance_score[i] = weighted_mean(completed[j] == 2
                            for j in [i − window, i))
                          × 100
```
where weights are determined by `PERFORMANCE_DECAY` (options: `'log'`, `'exp'`, `'linear'`, `'harmonic'`, `'uniform'`). The weight at position 0 applies to the most recent prior invitation.

**Implementation:** `_weighted_rolling_mean_pit()` in `src/features/user_features.py`. Rows are sorted by `(sendyid, invitedate)`; for position `i`, only positions `max(0, i − window) … i−1` are used (strictly prior, no look-ahead). Result is scaled to `[0, 100]`.

**Edge case:** First-ever invitation per user → `NaN` (no prior history). Imputed with training-set median at fold time.

**Controlled by:** `INCLUDE_PERFORMANCE_FEATURE` (include/exclude), `PERFORMANCE_FEATURE_ONLY` (use as sole feature). Both flags must be consistent — a `ValueError` is raised at `get_feature_columns()` if `PERFORMANCE_FEATURE_ONLY=True` and `INCLUDE_PERFORMANCE_FEATURE=False`.

**Range:** [0, 100] (NaN for the user's first invitation)

---

## Static User Demographics

Carried directly on the invitation record. No time adjustment needed; these are fixed attributes of the user.

---

### `gebjahr` - Birth Year

**What it is:** The user's year of birth.

**Encoding:** Numeric, as-is.

**Usage:** Proxy for age at invitation time. The model can learn non-linear age effects (e.g. middle-aged users may respond differently than very young or very old users).

**Missing values:** Imputed with training-set median.

---

### `gender`

**What it is:** The user's reported gender.

**Encoding:** Nominal integer:

| Raw value | Encoded |
|---|---|
| `F` | 1 |
| `M` | 2 |
| `X` | 3 |
| Missing / unknown | 0 |

**Note:** This is a nominal encoding (no ordering implied). Random Forest handles nominal integers correctly because it evaluates binary splits at every threshold.

---

### `edu` - Education Level

**What it is:** The user's highest completed education level.

**Encoding:** **Ordinal** integer - the underlying construct has a natural order from lowest to highest:

| Raw value | Encoded | Meaning |
|---|---|---|
| `A1` | 1 | Lowest education |
| `A2` | 2 | |
| `A3` | 3 | |
| `A4` | 4 | |
| `A5` | 5 | Highest education |
| Missing | 0 | Unknown |

**Why ordinal:** Unlike gender or language, education levels have a meaningful order. Ordinal encoding preserves this structure, allowing the model to learn monotone relationships (e.g. "higher education → higher response rate") without requiring dummy variables.

---

### `lang` - Language

**What it is:** The user's panel language / region (Switzerland has three official survey languages).

**Encoding:** Nominal integer:

| Raw value | Encoded |
|---|---|
| `de` | 1 |
| `fr` | 2 |
| `it` | 3 |
| Missing / unknown | 0 |

---

## Survey Characteristics

All attributes known at survey launch time. No leakage - they describe the survey being sent, not its outcomes.

---

### `launchdate_year`

**What it is:** Calendar year the survey was launched.

**Encoding:** Numeric integer (e.g. 2022).

**Purpose:** Captures long-term trend shifts in panel engagement over the years.

---

### `launchdate_month`

**What it is:** Calendar month of the survey launch (1–12).

**Encoding:** Numeric integer.

**Purpose:** Captures seasonal effects (e.g. response rates may dip in summer or December).

---

### `launchdate_weekday`

**What it is:** Day of the week the survey was launched (0 = Monday … 6 = Sunday).

**Encoding:** Numeric integer.

**Purpose:** Captures day-of-week response patterns. Surveys launched Monday–Wednesday typically see faster initial response than weekend launches.

---

### `cat1_enc`, `cat2_enc`, `cat3_enc` - Survey Topic Categories

**What they are:** Three levels of topic classification for each survey (broad → narrow).

**Source:** `data/raw/categorized_surveys.csv` (semicolon-separated).

**Encoding:** Integer - alphabetically ordered within each category level; `unknown = 0` for surveys not present in the category table.

**Current feature importance:** Near-zero across all folds. The current category definitions do not appear to add predictive power beyond user history features. Possible explanations:
1. Categories are too coarse to distinguish engagement patterns.
2. Engaged users respond regardless of topic.
3. Category granularity is not matched to what actually drives participation.

---

## Per-Fold Pre-Window Features

Added at training time inside `src/models/trainer.py → add_pre_window_features()`. These are not part of point-in-time computation because they depend on the fold's window boundaries, which are not known until the sliding-window loop runs.

> **PERFORMANCE_FEATURE_ONLY mode:** Both pre-window features are **excluded** in this mode. The `full_history` lookup is skipped entirely and the model trains on `pit_performance_score` alone.

---

### `pre_window_invitations`

**What it is:** Total number of invitations this user received before the training window starts.

**Formula:**
```
pre_window_invitations = count of rows for this user where invitedate < window_start
```

**Purpose:** Captures long-term engagement history that lies outside the current training window. A user with 500 prior invitations (all before the window) has a very different engagement profile from a user with 5.

**Range:** [0, ∞)

**Feature importance:** Moderate; often ranked in the top 8.

---

### `pre_window_completions`

**What it is:** Total number of completed surveys before the training window starts.

**Formula:**
```
pre_window_completions = count of rows for this user where invitedate < window_start AND completed == 2
```

**Purpose:** Long-term completion history. Paired with `pre_window_invitations`, the model can infer a pre-window response rate even without an explicit feature for it.

**Feature importance:** Ranked #4 (~15%) - the most important feature outside the direct PIT user history.

---

## Feature Summary Table

Ranks are approximate and reflect the full-feature model run (`INCLUDE_PERFORMANCE_FEATURE=True`). Importance figures are computed as the mean over all folds using all feature importances (not just the top-N per fold).

| # | Feature | Type | Source | Importance rank |
|---|---|---|---|---|
| 1 | `pit_response_rate` | float [0,1] | PIT user history | 1 |
| 2 | `pit_prior_completions` | int | PIT user history | 2 |
| 3 | `pit_days_since_last` | float days | PIT user history | 3 |
| 4 | `pre_window_completions` | int | Pre-window history | 4 |
| 5 | `gebjahr` | int year | Demographics | 5 |
| 6 | `pit_avg_delay_hours` | float hours | PIT user history | 6 |
| 7 | `pit_panel_age_days` | float days | PIT user history | 7 |
| 8 | `edu` | int [0,5] ordinal | Demographics | 8 |
| 9 | `lang` | int {0,1,2,3} nominal | Demographics | 9 |
| 10 | `pit_participations_90d` | int | PIT user history | 10 |
| 11 | `pit_prior_invitations` | int | PIT user history | ~11 |
| 12 | `pit_completion_rate` | float [0,1] | PIT user history | ~12 |
| 13 | `pre_window_invitations` | int | Pre-window history | ~13 |
| 14 | `gender` | int {0,1,2,3} nominal | Demographics | ~14 |
| 15 | `launchdate_year` | int | Survey characteristics | ~15 |
| 16 | `launchdate_month` | int [1,12] | Survey characteristics | ~16 |
| 17 | `launchdate_weekday` | int [0,6] | Survey characteristics | ~17 |
| 18 | `cat1_enc` | int nominal | Survey categories | ~18 |
| 19 | `cat2_enc` | int nominal | Survey categories | ~19 |
| 20 | `cat3_enc` | int nominal | Survey categories | ~20 |
| 21 | `pit_performance_score` | float [0,100] | PIT user history | varies (enabled by `INCLUDE_PERFORMANCE_FEATURE`) |

The top four features alone account for the majority of RF importance. They all capture **engagement history directly**: overall rate, absolute count, recency, and long-term participation.

---

## Missing Value Handling

Features can be NaN when a user's history is too short to compute a meaningful value (e.g. `pit_response_rate` when `pit_prior_invitations == 0`). Imputation is performed at fold time:

- Fill values are computed from the **training set only**.
- The same fill values are applied to the **test set** (no look-ahead).
- Default strategy: `median` (robust to outliers). Configurable via `IMPUTATION_STRATEGY` in `config/settings.py`.

The ramp-up filter (`RAMP_UP_THRESHOLD = 3`) removes users with fewer than 3 prior invitations from both train and test sets. This eliminates the rows most likely to have sparse/NaN features, but does not fully eliminate NaN (a user can have 3 prior invitations but 0 prior completions, leaving `pit_response_rate` NaN for those rows).

---

*See also: [pipeline-overview.md](pipeline-overview.md) for model context, [settings-reference.md](settings-reference.md) for parameter details.*