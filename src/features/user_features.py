"""
Feature engineering for person/panel data.

Two modes
---------
1. Full-history features (clustering pipeline)
   ``calculate_all_user_features()`` computes aggregate statistics over the
   entire invitation history for each user and merges them onto the panel
   DataFrame.  All features are computed in a single pass over filled_history.

2. Point-in-time (PIT) features (response prediction pipeline)
   ``compute_pit_user_features()`` attaches PIT columns to every row of
   filled_history.  Each feature is derived *exclusively* from events that
   occurred strictly before that row's invitedate for the same user — no
   future information is used.

Depends on:
    - config/settings.py

Referenced by:
    - src/clustering/user_clustering.py        (full-history mode)
    - src/preprocessing/user_preprocessing_ml.py (full-history mode)
    - src/features/features_combined.py        (PIT mode)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional

import config.settings as settings


# ---------------------------------------------------------------------------
# Full-history features (clustering pipeline)
# ---------------------------------------------------------------------------

def _compute_activity_trend(group: pd.DataFrame) -> str:
    """
    Classify a user's participation trend as increasing, decreasing, or stable.

    Compares the response rate in the first half of their history against the
    second half.  Requires at least 2 rows; single-row groups return 'stable'.
    """
    if len(group) < 2:
        return 'stable'
    group = group.sort_values('invitedate') if 'invitedate' in group.columns else group
    mid = len(group) // 2
    first_rate  = (group.iloc[:mid]['completed'] == 2).mean()
    second_rate = (group.iloc[mid:]['completed'] == 2).mean()
    if second_rate > first_rate * 1.1:
        return 'increasing'
    if second_rate < first_rate * 0.9:
        return 'decreasing'
    return 'stable'


def calculate_all_user_features(
    panel: pd.DataFrame,
    filled_history: pd.DataFrame,
    reference_date: Optional[datetime] = None,
) -> pd.DataFrame:
    """
    Compute all clustering features from the full invitation history and merge
    them onto the panel DataFrame.

    All groupby operations are performed in a single pass to avoid redundant
    scans of filled_history.

    Parameters
    ----------
    panel          : one row per user with at minimum sendyid, first_subscribed_date
    filled_history : invitation history (generated == False)
    reference_date : snapshot date for relative time features; defaults to now

    Returns
    -------
    panel merged with the following columns:
        response_rate, total_participations, participations_90d,
        participations_180d, participations_365d, completion_rate,
        avg_response_delay_hours, median_response_delay_hours,
        days_since_last, activity_trend, panel_age_days
    """
    if reference_date is None:
        reference_date = datetime.now()

    panel = panel.copy()
    fh    = filled_history.copy()

    for col in ('submitdate', 'first_subscribed_date', 'invitedate'):
        if col in fh.columns:
            fh[col] = pd.to_datetime(fh[col]).astype('datetime64[ns]')

    completed = fh[fh['completed'] == 2].copy()
    cutoff_90  = reference_date - timedelta(days=90)
    cutoff_180 = reference_date - timedelta(days=180)
    cutoff_365 = reference_date - timedelta(days=365)

    # ---- Aggregate statistics in one groupby pass over all rows ---------------
    agg = fh.groupby('sendyid').agg(
        total_invitations     =('completed', 'count'),
        total_completions     =('completed', lambda x: (x == 2).sum()),
        total_started         =('completed', lambda x: (x > 0).sum()),
        first_subscribed_date =('first_subscribed_date', 'first'),
    ).reset_index()

    agg['response_rate']  = agg['total_completions'] / agg['total_invitations']
    agg['completion_rate'] = np.where(
        agg['total_started'] > 0,
        agg['total_completions'] / agg['total_started'],
        0.0,
    )
    agg = agg.drop(columns=['total_invitations', 'total_started'])

    # ---- Participation counts (from completed rows only) ----------------------
    part_counts = completed.groupby('sendyid').agg(
        total_participations =('completed', 'count'),
        participations_90d   =('submitdate', lambda x: (x >= cutoff_90).sum()),
        participations_180d  =('submitdate', lambda x: (x >= cutoff_180).sum()),
        participations_365d  =('submitdate', lambda x: (x >= cutoff_365).sum()),
        last_participation_date=('submitdate', 'max'),
    ).reset_index()

    # ---- Response delays (valid completions only: 0 < delay < 24 h) ----------
    completed = completed.copy()
    completed['response_delay_hours'] = (
        (completed['submitdate'] - completed['invitedate']).dt.total_seconds() / 3600
    )
    valid_delays = completed[
        completed['response_delay_hours'].between(0, 1440, inclusive='neither')
    ]
    delays = valid_delays.groupby('sendyid').agg(
        avg_response_delay_hours   =('response_delay_hours', 'mean'),
        median_response_delay_hours=('response_delay_hours', 'median'),
    ).reset_index()

    # ---- Activity trend (apply per user) -------------------------------------
    trends = (
        fh.groupby('sendyid')
        .apply(_compute_activity_trend)
        .reset_index(name='activity_trend')
    )

    # ---- Merge everything onto panel -----------------------------------------
    panel = (
        panel
        .merge(agg,         on='sendyid', how='left')
        .merge(part_counts, on='sendyid', how='left')
        .merge(delays,      on='sendyid', how='left')
        .merge(trends,      on='sendyid', how='left')
    )

    # ---- Days since last participation (fallback: subscription date) ----------
    sub_dates = fh.groupby('sendyid')['first_subscribed_date'].first()
    if 'first_subscribed_date' not in panel.columns:
        panel = panel.merge(sub_dates.reset_index(), on='sendyid', how='left')
    panel['first_subscribed_date'] = pd.to_datetime(
        panel['first_subscribed_date']
    ).astype('datetime64[ns]')

    panel['last_participation_date'] = pd.to_datetime(
        panel.get('last_participation_date')
    )
    panel['days_since_last'] = np.where(
        panel['last_participation_date'].notna(),
        (reference_date - panel['last_participation_date']).dt.days,
        (reference_date - panel['first_subscribed_date']).dt.days,
    )

    panel['panel_age_days'] = (
        reference_date - panel['first_subscribed_date']
    ).dt.days

    # ---- Fill defaults for users with no completion history ------------------
    numeric_defaults = {
        'response_rate': 0.0, 'total_completions': 0.0,
        'completion_rate': 0.0, 'total_participations': 0.0,
        'participations_90d': 0.0, 'participations_180d': 0.0,
        'participations_365d': 0.0,
    }
    for col, val in numeric_defaults.items():
        if col in panel.columns:
            panel[col] = panel[col].fillna(val)
    panel['activity_trend'] = panel['activity_trend'].fillna('no_history')

    return panel.drop(columns=['last_participation_date'], errors='ignore')


# ---------------------------------------------------------------------------
# Point-in-time (PIT) features — for the response prediction pipeline
# ---------------------------------------------------------------------------

def _safe_merge_asof_last(
    left_sendyid: pd.Series,
    left_key: pd.Series,
    right_sendyid: pd.Series,
    right_key: pd.Series,
    right_value: pd.Series,
    fill_value=np.nan,
) -> np.ndarray:
    """
    For each row i, find the last row j in the right table where
    right_sendyid[j] == left_sendyid[i] AND right_key[j] <= left_key[i],
    and return right_value[j].  Returns fill_value when no match or when
    left_key[i] is NaT/NaN.

    Both keys must be timestamp-compatible; right_key must not contain nulls.
    This is a null-safe wrapper around pd.merge_asof.
    """
    n = len(left_key)
    row_ids = np.arange(n)

    left_df = pd.DataFrame({
        '_rid': row_ids,
        'sendyid': left_sendyid.values,
        '_key': left_key.values,
    })
    right_df = pd.DataFrame({
        'sendyid': right_sendyid.values,
        '_key': right_key.values,
        '_val': right_value.values,
    }).dropna(subset=['_key']).sort_values('_key')

    valid   = left_df.dropna(subset=['_key']).sort_values('_key')
    null_mask = left_df['_key'].isna().values

    merged = pd.merge_asof(
        valid[['_rid', 'sendyid', '_key']],
        right_df[['sendyid', '_key', '_val']],
        on='_key',
        by='sendyid',
        direction='backward',
    ).set_index('_rid')['_val']

    result = np.full(n, fill_value, dtype=object)
    # Vectorised assignment (avoids Python-level loop over 1 M+ rows)
    valid_rids = merged.index.values
    result[valid_rids] = merged.values
    # Rows with NaT keys keep fill_value already

    return result


def _rolling_completions_merge_asof(fh: pd.DataFrame, days: int) -> np.ndarray:
    """
    Efficiently count, for each row i, the number of times the same user
    completed a survey in the window [invitedate_i - days, invitedate_i).

    Completions are identified by submitdate (the actual finish time), so
    the window is: submitdate in [invitedate_i - days,  invitedate_i).

    Uses two merge_asof lookups on a pre-built cumulative event table,
    giving O(n log n) total complexity regardless of dataset size.

    Requires fh to be sorted by ['sendyid', 'invitedate'] already.
    """
    # Cumulative completions indexed by (sendyid, submitdate)
    completed = fh[fh['completed'] == 2][['sendyid', 'submitdate']].dropna().copy()
    completed = completed.sort_values(['sendyid', 'submitdate'])
    completed['_cum'] = completed.groupby('sendyid').cumcount() + 1

    # Stable integer row identifier so we can reassemble in original order
    fh = fh.copy()
    fh['_rid'] = np.arange(len(fh))

    def _lookup_cumulative(key_col: str) -> pd.Series:
        """Return cumulative completions as of key_col timestamp (exclusive upper bound).

        merge_asof requires the on-column to be globally sorted (not only within
        groups). We therefore sort both left and right by the key alone. Rows
        with NaT in key_col are dropped from the merge and assigned 0.
        """
        q = fh[['_rid', 'sendyid', key_col]].copy()
        valid     = q.dropna(subset=[key_col]).sort_values(key_col)
        null_rids = q.loc[q[key_col].isna(), '_rid'].values

        right = (completed
                 .rename(columns={'submitdate': '_key'})[['sendyid', '_key', '_cum']]
                 .sort_values('_key'))

        merged = pd.merge_asof(
            valid.rename(columns={key_col: '_key'}),
            right,
            on='_key',
            by='sendyid',
            direction='backward',
        ).set_index('_rid')['_cum'].fillna(0)

        # NaT rows have no prior completions → 0
        null_series = pd.Series(0.0, index=null_rids)
        return pd.concat([merged, null_series])

    # Completions strictly before invitedate: use invitedate - 1 ns
    fh['_key_upper'] = fh['invitedate'] - pd.Timedelta(nanoseconds=1)
    cum_upper = _lookup_cumulative('_key_upper')

    # Completions strictly before (invitedate - days): lower bound of window
    fh['_key_lower'] = fh['invitedate'] - pd.Timedelta(days=days) - pd.Timedelta(nanoseconds=1)
    cum_lower = _lookup_cumulative('_key_lower')

    rolling = (cum_upper.reindex(fh['_rid']).fillna(0)
               - cum_lower.reindex(fh['_rid']).fillna(0)).clip(lower=0)

    return rolling.values


def compute_pit_days_since_last(fh: pd.DataFrame) -> pd.Series:
    """
    Compute point-in-time days since last completion for every row of fh.

    For each invitation, returns the number of days between the user's most
    recent completion strictly before that invitation's invitedate and the
    invitedate itself.  Falls back to days since first subscription when the
    user has no prior completions.  Clipped to 0 to handle the ~8 % of rows
    where first_subscribed_date is recorded after invitedate.

    fh must contain: sendyid, invitedate, submitdate, first_subscribed_date,
    completed.  Must already be sorted by (sendyid, invitedate).
    The datetime columns must already be cast to datetime64[ns] (no timezone).

    Returns a Series aligned to fh.index.
    """
    _complete_flag = (fh['completed'] == 2).astype(float)
    _comp_events = (
        fh[_complete_flag == 1][['sendyid', 'submitdate']]
        .dropna(subset=['submitdate'])
    )
    _key_upper = fh['invitedate'] - pd.Timedelta(nanoseconds=1)
    _last_comp_arr = _safe_merge_asof_last(
        left_sendyid=fh['sendyid'],
        left_key=_key_upper,
        right_sendyid=_comp_events['sendyid'],
        right_key=_comp_events['submitdate'],
        right_value=_comp_events['submitdate'],
        fill_value=pd.NaT,
    )
    last_comp = pd.to_datetime(
        pd.Series(_last_comp_arr, dtype='object', index=fh.index).values
    )
    days = pd.Series(
        (fh['invitedate'].values - last_comp) / np.timedelta64(1, 'D'),
        index=fh.index,
    )
    fallback = (fh['invitedate'] - fh['first_subscribed_date']).dt.days
    return days.fillna(fallback).clip(lower=0)


def _make_decay_weights(window: int, decay: str, alpha: float = 0.7) -> np.ndarray:
    """
    Build a weight vector of length `window` for a weighted rolling mean.

    Convention: weights[0] corresponds to the MOST RECENT prior entry,
    weights[window-1] to the OLDEST. All weights are non-negative; the caller
    normalises them before computing the dot product.

    Supported decay strategies
    --------------------------
    'log'      log(window − k + 1)   slow decay; broad recency boost
    'exp'      alpha^k               aggressive decay; last 1-2 surveys dominate
    'linear'   window − k            gentle, evenly-spaced decay
    'harmonic' 1 / (k + 1)           steeper drop-off than log
    'uniform'  1                     plain moving average (baseline)

    Parameters
    ----------
    window : int   number of prior entries to consider
    decay  : str   one of the five strategies above
    alpha  : float exponential decay factor in (0, 1); only used for 'exp'
    """
    k = np.arange(window, dtype=np.float64)
    if decay == 'log':
        w = np.log(window - k + 1)       # w[0]=log(window+1) > w[-1]=log(2)
    elif decay == 'exp':
        w = alpha ** k                    # w[0]=1 > w[-1]=alpha^(window-1)
    elif decay == 'linear':
        w = (window - k).astype(np.float64)   # w[0]=window > w[-1]=1
    elif decay == 'harmonic':
        w = 1.0 / (k + 1)                # w[0]=1 > w[1]=0.5 > …
    elif decay == 'uniform':
        w = np.ones(window, dtype=np.float64)
    else:
        raise ValueError(
            f"Unknown decay {decay!r}. "
            "Choose from 'log', 'exp', 'linear', 'harmonic', 'uniform'."
        )
    return w


def _weighted_rolling_mean_pit(
    values: np.ndarray,
    weights: np.ndarray,
    window: int,
) -> np.ndarray:
    """
    Point-in-time weighted rolling mean.

    result[i] = weighted mean of values[max(0, i-window) : i]
    (strictly PRIOR to position i — no look-ahead).

    weights[0] = weight for the most recent prior entry (values[i-1])
    weights[p-1] = weight for the oldest entry in the window

    result[0] is always NaN (no prior data).
    """
    n = len(values)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        start = max(0, i - window)
        val = values[start:i]           # strictly prior, oldest-first
        p   = len(val)
        w   = weights[:p]               # weights[0] → val[-1] (most recent)
        wsum = w.sum()
        if wsum == 0.0:
            result[i] = 0.0
        else:
            result[i] = np.dot(val[::-1], w) / wsum   # reverse val → newest first
    return result


def compute_pit_performance_score(
    fh: pd.DataFrame,
    window: int = settings.PERFORMANCE_WINDOW_SIZE,
    decay: str  = settings.PERFORMANCE_DECAY,
    alpha: float = settings.PERFORMANCE_EXP_ALPHA,
) -> np.ndarray:
    """
    Compute a point-in-time performance score for every row of filled_history.

    The score captures how reliably a user has completed surveys in their
    recent history, with more recent surveys weighted more heavily.  It mirrors
    the Dagster ``compute_performance`` asset but is strictly leak-free:
    for each invitation row, only invitations *strictly prior* to that row's
    ``invitedate`` contribute to the score.

    Algorithm
    ---------
    1. Sort rows by (sendyid, invitedate).
    2. For each user, extract the binary completion flag (completed == 2 → 1.0).
    3. Apply ``_weighted_rolling_mean_pit`` with the chosen decay weights.
    4. Scale to [0, 100].
       Position 0 per user (first invitation, no prior history) is NaN;
       handled downstream by the imputation step.

    Parameters
    ----------
    fh     : pd.DataFrame   filled_history (generated==False), already containing
                            sendyid, invitedate, completed.  Must be sorted by
                            (sendyid, invitedate) before passing in (or this
                            function re-sorts internally).
    window : int            number of prior invitations to look back
    decay  : str            weight decay strategy (see ``_make_decay_weights``)
    alpha  : float          exponential decay factor (only for decay='exp')

    Returns
    -------
    np.ndarray of float32, same length and order as ``fh``, containing the
    performance score in [0, 100] (NaN where no prior history exists).
    """
    weights = _make_decay_weights(window, decay, alpha)

    # Assign a stable 0-based row number to fh BEFORE sorting, so we can map
    # results back regardless of what fh.index looks like (may be non-contiguous
    # after filtering).
    work = fh[['sendyid', 'invitedate', 'completed']].copy()
    work['_orig_row'] = np.arange(len(fh))
    work = work.sort_values(['sendyid', 'invitedate']).reset_index(drop=True)
    # work['_orig_row'][j] = 0-based position in the input fh for sorted row j

    out       = np.full(len(work), np.nan, dtype=np.float64)
    comp_flag = (work['completed'].to_numpy() == 2).astype(np.float64)

    for _, grp in work.groupby('sendyid', sort=False):
        idx = grp.index.to_numpy()   # positions in sorted work (0-based, contiguous)
        if len(idx) == 0:
            continue
        perf = _weighted_rolling_mean_pit(comp_flag[idx], weights, window)
        # perf[0] is always NaN (first invitation has no prior history).
        # Positions ≥ 1 are always finite floats from _weighted_rolling_mean_pit.
        # NaN at position 0 is left as-is and handled downstream by imputation.
        out[idx] = perf

    # Map results back to the original row order of fh
    result   = np.full(len(fh), np.nan, dtype=np.float32)
    orig_rows = work['_orig_row'].to_numpy()   # shape (len(fh),), values 0..len(fh)-1
    result[orig_rows] = (out * 100.0).astype(np.float32)
    return result


def compute_pit_user_features(fh: pd.DataFrame) -> pd.DataFrame:
    """
    Attach point-in-time user features to every row of filled_history.

    For each invitation row (sendyid, sid, db, invitedate), every feature
    is derived solely from events with invitedate_prior < current invitedate
    (strictly prior), so no future information can leak into the features.

    The DataFrame must already be filtered to generated == False before
    calling this function.

    Parameters
    ----------
    fh : pd.DataFrame
        Raw filled_history (generated == False) with at minimum:
        sendyid, completed, invitedate, submitdate, first_subscribed_date,
        gebjahr, gender, edu, lang.

    Returns
    -------
    pd.DataFrame
        Same rows as input, sorted by (sendyid, invitedate), with these
        additional columns:

        pit_prior_invitations   — how many surveys this user was invited to
                                  before this one
        pit_prior_completions   — how many they completed before this one
        pit_response_rate       — prior_completions / prior_invitations
        pit_completion_rate     — prior completions / prior surveys started
        pit_days_since_last     — days since last completion at invite time;
                                  falls back to panel age if no prior completions
        pit_avg_delay_hours     — expanding mean of response-delay hours over
                                  all prior completions
        pit_panel_age_days      — days since first subscription at invite time
        pit_participations_90d  — completions in the 90 days before invitedate
    """
    fh = fh.copy()

    # ---- Ensure correct datetime types ----------------------------------------
    # Explicitly cast to datetime64[ns] to avoid PyArrow ArrowInvalid overflow
    # when doing arithmetic between PyArrow-backed and NumPy-backed columns.
    for col in ('invitedate', 'submitdate', 'first_subscribed_date'):
        if col in fh.columns:
            fh[col] = pd.to_datetime(fh[col], utc=False).dt.tz_localize(None).astype('datetime64[ns]')

    # Sort: all cumulative operations depend on chronological order per user
    fh = fh.sort_values(['sendyid', 'invitedate']).reset_index(drop=True)

    # ---- Binary helpers (dropped before return) --------------------------------
    fh['_complete'] = (fh['completed'] == 2).astype(float)
    fh['_started']  = (fh['completed'] >= 1).astype(float)

    # ---- Prior invitation / completion counts ----------------------------------
    # groupby.cumcount() = number of preceding rows in the same group → exact
    # count of invitations BEFORE the current row (0 for the very first).
    fh['pit_prior_invitations'] = fh.groupby('sendyid').cumcount()

    # shift(1) moves each value one step forward so cumsum only covers prior rows.
    fh['pit_prior_completions'] = (
        fh.groupby('sendyid')['_complete']
        .transform(lambda x: x.shift(1, fill_value=0).cumsum())
    )
    _prior_started = (
        fh.groupby('sendyid')['_started']
        .transform(lambda x: x.shift(1, fill_value=0).cumsum())
    )

    # ---- Response rate at time of invite ---------------------------------------
    # Undefined (NaN) when there are no prior invitations; imputed downstream.
    fh['pit_response_rate'] = np.where(
        fh['pit_prior_invitations'] > 0,
        fh['pit_prior_completions'] / fh['pit_prior_invitations'],
        np.nan,
    )

    # ---- Completion rate at time of invite -------------------------------------
    # Fraction of surveys the user actually finished among those they started.
    fh['pit_completion_rate'] = np.where(
        _prior_started > 0,
        fh['pit_prior_completions'] / _prior_started,
        np.nan,
    )

    # ---- Days since last completion at time of invite -------------------------
    fh['pit_days_since_last'] = compute_pit_days_since_last(fh)

    # ---- Expanding mean of prior response delays (hours) ----------------------
    # response_delay_hours is only set for completed rows; non-completed → NaN.
    # shift(1) + expanding().mean() naturally skips NaN rows.
    fh['_delay'] = np.where(
        fh['_complete'] == 1,
        (fh['submitdate'] - fh['invitedate']).dt.total_seconds() / 3600,
        np.nan,
    )
    fh['_delay'] = fh['_delay'].clip(0, 1440)
    fh['pit_avg_delay_hours'] = (
        fh.groupby('sendyid')['_delay']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    # ---- Panel age at time of invite -------------------------------------------
    # Clip to 0: a small number of rows have first_subscribed_date > invitedate
    # (data quality issue); we treat those users as having just joined.
    fh['pit_panel_age_days'] = (
        (fh['invitedate'] - fh['first_subscribed_date']).dt.days.clip(lower=0)
    )

    # ---- Rolling 90-day completions (merge_asof approach) ----------------------
    fh['pit_participations_90d'] = _rolling_completions_merge_asof(fh, days=90)

    # ---- Weighted performance score -------------------------------------------
    # Skipped entirely when INCLUDE_PERFORMANCE_FEATURE=False (the column is
    # not in the feature matrix so there is no point computing it).
    #
    # When included, two source modes (USE_PRECOMPUTED_PERFORMANCE):
    #   False — compute from scratch; result[i] uses only completed[0..i-1].
    #   True  — shift the pre-computed Dagster column by 1 per user (the stored
    #           value includes the current row's outcome, so the shift is required
    #           for PIT safety).
    if settings.INCLUDE_PERFORMANCE_FEATURE:
        if (
            settings.USE_PRECOMPUTED_PERFORMANCE
            and settings.PERFORMANCE_SCORE_COL in fh.columns
        ):
            fh['pit_performance_score'] = (
                fh.groupby('sendyid', sort=False)[settings.PERFORMANCE_SCORE_COL]
                .shift(1)
            )
        else:
            fh['pit_performance_score'] = compute_pit_performance_score(fh)

    # ---- Drop internal helpers --------------------------------------------------
    fh.drop(columns=['_complete', '_started', '_delay'],
            inplace=True, errors='ignore')

    return fh


if __name__ == "__main__":
    from src.preprocessing.user_preprocessing import load_panel_data

    print("Loading data...")
    panel, filled_history = load_panel_data()

    print("Calculating features...")
    panel_with_features = calculate_all_user_features(panel, filled_history)

    print(f"\nFinal panel shape: {panel_with_features.shape}")
    print("\nSample features:")
    feature_cols = ['sendyid', 'response_rate', 'days_since_last', 'total_participations', 'activity_trend']
    print(panel_with_features[feature_cols].head(10))
    print("\nFeature summary:")
    print(panel_with_features[['response_rate', 'days_since_last', 'total_participations', 'panel_age_days']].describe())
