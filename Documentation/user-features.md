# User Features

Computed from `filled_history.parquet` and `panel.csv`.
Only non-generated entries (`generated == False`) of `filled_history` are used.

## Features Used in Response Prediction

Point-in-time (PIT) features — all computed strictly from history before each row's `invitedate`.
See [response-prediction/feature-reference.md](response-prediction/feature-reference.md) for full formulas and edge cases.

| Feature | Description |
|---|---|
| `pit_prior_invitations` | Number of surveys this user was invited to before the current one |
| `pit_prior_completions` | Number of those that were completed (`completed == 2`) |
| `pit_response_rate` | `completions / invitations` — general willingness to participate |
| `pit_completion_rate` | `completions / started surveys` — finishing rate among those opened |
| `pit_days_since_last` | Days since last completed survey; falls back to panel age if never completed |
| `pit_avg_delay_hours` | Expanding mean of hours between invitation and submission in prior completions |
| `pit_panel_age_days` | Days since first subscription at invitation time |
| `pit_participations_90d` | Completions in the 90 days immediately before the invitation |

## Static Demographics

| Feature | Encoding |
|---|---|
| `gebjahr` | Birth year (numeric) |
| `gender` | Nominal: F=1, M=2, X=3, Unknown=0 |
| `edu` | Ordinal: A1=1 (lowest) … A5=5 (highest), Unknown=0 |
| `lang` | Nominal: de=1, fr=2, it=3, Unknown=0 |

## Features Used in User Clustering

Computed once over the full invitation history by `calculate_all_user_features()` in `src/features/user_features.py`.
Active set is controlled by `USER_NUMERICAL_FEATURES` and `USER_CATEGORICAL_FEATURES` in `config/settings.py`.

| Feature | Description |
|---|---|
| `response_rate` | Total completions / total invitations |
| `days_since_last` | Days since last completion; fallback = days since registration |
| `total_participations` | Total completions (`completed == 2`) |
| `participations_90d` | Completions in the 90 days before the reference date |
| `completion_rate` | Completions / surveys started (`completed ≥ 1`) |
| `median_response_delay_hours` | Median of `submitdate − invitedate` across all prior completions |
| `panel_age_days` | Days since first subscription |
| `gebjahr` | Birth year |
| `gender` | Nominal: F=1, M=2, X=3 |
| `edu` | Ordinal: A1=1 … A5=5 |
| `lang` | Nominal: de=1, fr=2, it=3 |
