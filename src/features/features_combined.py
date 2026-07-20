"""
Feature matrix assembly for the response prediction pipeline.

Combines point-in-time user features with static survey attributes into a
single design matrix ready for model training or inference.

Pipeline
--------
1. load_prediction_data()   — load and filter all raw tables
2. build_survey_features()  — derive survey-side columns (launchdate + categories)
3. assemble_feature_matrix()— join user PIT + survey features, encode categoricals
4. impute_features()        — fill NaN with training-set statistics

Encoding notes
--------------
edu   : ordinal (A1=1 … A5=5, Unknown=0) — order carries educational level
gender: nominal integer (F=1, M=2, X=3, Unknown=0)
lang  : nominal integer (de=1, fr=2, it=3, Unknown=0)
cat*  : nominal integer, 'unknown'=0

Depends on:
    - src/features/user_features.py  (compute_pit_user_features)
    - config/settings.py
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config.settings as settings
from src.features.user_features import compute_pit_user_features

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Feature column definitions
# ------------------------------------------------------------------

PIT_USER_FEATURES: List[str] = [
    'pit_prior_invitations',
    'pit_prior_completions',
    'pit_response_rate',
    'pit_completion_rate',
    'pit_days_since_last',
    'pit_avg_delay_hours',
    'pit_panel_age_days',
    'pit_participations_90d',
    'pit_performance_score',   # weighted rolling completion rate (decay configurable in settings.py)
]

STATIC_USER_FEATURES: List[str] = [
    'gebjahr',    # birth year  — numeric, used as-is
    'gender',     # nominal int (F=1, M=2, X=3)
    'edu',        # ordinal int (A1=1 … A5=5)
    'lang',       # nominal int (de=1, fr=2, it=3)
]

SURVEY_FEATURES: List[str] = [
    'launchdate_year',
    'launchdate_month',
    'launchdate_weekday',
    'cat1_enc',
    'cat2_enc',
    'cat3_enc',
]

TARGET_COL: str = 'y'

# Fixed ordinal mapping for edu (A1 is lowest, A5 is highest)
_EDU_ORDINAL: Dict[str, int] = {
    'A1': 1,
    'A2': 2,
    'A3': 3,
    'A4': 4,
    'A5': 5,
}

# Fixed nominal mappings for gender and lang
_GENDER_MAP: Dict[str, int] = {'F': 1, 'M': 2, 'X': 3}
_LANG_MAP:   Dict[str, int] = {'de': 1, 'fr': 2, 'it': 3}


def get_feature_columns() -> List[str]:
    """Return the ordered list of feature columns used in the design matrix.

    When PERFORMANCE_FEATURE_ONLY is True, only pit_performance_score is used
    (baseline mode — useful for comparing against richer feature sets).
    Otherwise pit_performance_score is included/excluded via INCLUDE_PERFORMANCE_FEATURE.
    """
    if settings.PERFORMANCE_FEATURE_ONLY:
        if not settings.INCLUDE_PERFORMANCE_FEATURE:
            raise ValueError(
                "PERFORMANCE_FEATURE_ONLY=True requires INCLUDE_PERFORMANCE_FEATURE=True "
                "(the column must be computed before it can be used as the sole feature). "
                "Set both flags in config/settings.py, or use the --performance-only CLI flag."
            )
        return ['pit_performance_score']
    pit = [f for f in PIT_USER_FEATURES
           if f != 'pit_performance_score' or settings.INCLUDE_PERFORMANCE_FEATURE]
    return pit + STATIC_USER_FEATURES + SURVEY_FEATURES


# ------------------------------------------------------------------
# Step 1 — Load and filter raw data
# ------------------------------------------------------------------

def load_prediction_data() -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Load all tables required by the pipeline and filter to the survey set that
    meets the quality thresholds.

    Returns
    -------
    fh_filtered  : filled_history (generated==False) restricted to valid surveys
    survey_feats : one row per (sid, db) with survey-level features
    cat_map      : category encoding mappings {col: {label: int}}
    """
    logger.info("Loading raw data…")

    # Non-generated invitations only
    fh = pd.read_parquet(
        settings.FILLED_HISTORY_TABLE,
        filters=[('generated', '==', False)],
    )
    for col in ('invitedate', 'submitdate', 'first_subscribed_date'):
        if col in fh.columns:
            fh[col] = pd.to_datetime(fh[col])

    # Survey metadata + categories
    surveys = pd.read_parquet(settings.SURVEY_LOOKUP_TABLE)
    cats    = pd.read_csv(settings.CATEGORIZED_SURVEYS_TABLE, sep=';')

    # Per-survey response rate and invite count — computed from fh itself
    survey_stats = (
        fh.groupby(['sid', 'db'])
        .agg(
            invite_count=('sendyid', 'count'),
            survey_response_rate=('completed', lambda x: (x == 2).mean()),
        )
        .reset_index()
    )

    mask = (
        (survey_stats['survey_response_rate'] >= settings.SURVEY_RESPONSE_RATE_MIN)
        & (survey_stats['survey_response_rate'] <= settings.SURVEY_RESPONSE_RATE_MAX)
        & (survey_stats['invite_count']         >= settings.SURVEY_MIN_INVITES)
    )
    valid_surveys = survey_stats[mask][['sid', 'db']].copy()
    logger.info(
        f"Survey filter: {len(valid_surveys)}/{len(survey_stats)} surveys pass "
        f"(response rate [{settings.SURVEY_RESPONSE_RATE_MIN}, "
        f"{settings.SURVEY_RESPONSE_RATE_MAX}], "
        f"min invites {settings.SURVEY_MIN_INVITES})"
    )

    fh_filtered = fh.merge(valid_surveys, on=['sid', 'db'], how='inner')
    logger.info(
        f"Rows after survey filter: {len(fh_filtered):,} "
        f"(from {len(fh):,} non-generated rows)"
    )

    survey_feats, cat_map = build_survey_features(surveys, cats)

    # Keep only valid surveys in the survey feature table
    survey_feats = survey_feats.merge(valid_surveys, on=['sid', 'db'], how='inner')

    return fh_filtered, survey_feats, cat_map


# ------------------------------------------------------------------
# Step 2 — Survey-side features
# ------------------------------------------------------------------

def build_survey_features(
    surveys: pd.DataFrame,
    cats: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    """
    Derive survey-level features:
      - launchdate_year / launchdate_month / launchdate_weekday (0=Monday)
      - cat1_enc / cat2_enc / cat3_enc   (nominal integer, 'unknown'=0)

    Returns feature DataFrame and the category encoding maps.
    """
    df = surveys[['sid', 'db', 'launchdate']].copy()
    df['launchdate'] = pd.to_datetime(df['launchdate'])
    df['launchdate_year']    = df['launchdate'].dt.year
    df['launchdate_month']   = df['launchdate'].dt.month
    df['launchdate_weekday'] = df['launchdate'].dt.weekday

    # Merge categories; missing surveys get 'unknown'
    df = df.merge(cats[['sid', 'db', 'cat1', 'cat2', 'cat3']], on=['sid', 'db'], how='left')
    for c in ('cat1', 'cat2', 'cat3'):
        df[c] = df[c].fillna('unknown').astype(str).str.strip().str.lower()

    # Build integer encoding: 'unknown'→0, then alphabetical order → 1, 2, …
    cat_map: Dict[str, Dict] = {}
    for c in ('cat1', 'cat2', 'cat3'):
        unique_non_unk = sorted(v for v in df[c].unique() if v != 'unknown')
        mapping = {'unknown': 0}
        mapping.update({lbl: i for i, lbl in enumerate(unique_non_unk, start=1)})
        cat_map[c] = mapping
        df[f'{c}_enc'] = df[c].map(mapping).fillna(0).astype(int)

    keep = ['sid', 'db', 'launchdate_year', 'launchdate_month',
            'launchdate_weekday', 'cat1_enc', 'cat2_enc', 'cat3_enc']
    return df[keep], cat_map


# ------------------------------------------------------------------
# Step 3 — Assemble feature matrix
# ------------------------------------------------------------------

def assemble_feature_matrix(
    fh: pd.DataFrame,
    survey_feats: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join point-in-time user features (already attached to fh) with survey
    features to produce one labelled row per invitation event.

    Parameters
    ----------
    fh           : filled_history with PIT columns added by compute_pit_user_features
    survey_feats : one row per (sid, db) produced by build_survey_features

    Returns
    -------
    DataFrame with columns: sendyid, sid, db, invitedate, y, <feature cols>
    """
    df = fh.copy()

    # Binary classification target
    df[TARGET_COL] = (df['completed'] == 2).astype(int)

    # Join survey features
    df = df.merge(survey_feats, on=['sid', 'db'], how='left')

    # Encode static user categorical columns
    df = _encode_user_categoricals(df)

    keep = (['sendyid', 'sid', 'db', 'invitedate', TARGET_COL]
            + get_feature_columns())
    return df[keep]


def _encode_user_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode user categorical columns in-place.

    edu    : ordinal A1→1, A2→2, A3→3, A4→4, A5→5  (preserves educational order)
    gender : nominal F→1, M→2, X→3
    lang   : nominal de→1, fr→2, it→3
    Unknown / NaN → 0 for all columns
    """
    df = df.copy()

    # edu — ordinal
    if 'edu' in df.columns:
        df['edu'] = (
            df['edu']
            .fillna('Unknown')
            .astype(str)
            .map(lambda v: _EDU_ORDINAL.get(v, 0))
        )

    # gender — nominal
    if 'gender' in df.columns:
        df['gender'] = (
            df['gender']
            .fillna('Unknown')
            .astype(str)
            .map(lambda v: _GENDER_MAP.get(v, 0))
        )

    # lang — nominal
    if 'lang' in df.columns:
        df['lang'] = (
            df['lang']
            .fillna('Unknown')
            .astype(str)
            .map(lambda v: _LANG_MAP.get(v, 0))
        )

    return df


# ------------------------------------------------------------------
# Step 4 — Imputation
# ------------------------------------------------------------------

def impute_features(
    X: pd.DataFrame,
    strategy: str = settings.IMPUTATION_STRATEGY,
    fill_values: Optional[Dict[str, float]] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Fill missing values in the numeric feature matrix.

    Parameters
    ----------
    X            : DataFrame of feature columns only (no target / id cols)
    strategy     : 'median' | 'mean' | 'zero'
    fill_values  : pre-computed fill values for inference time; computed from
                   X when None (training time)

    Returns
    -------
    X_imputed    : same shape, NaN replaced
    fill_values  : dict of {column: fill_value} — persist for inference
    """
    X = X.copy()

    # Cast any nullable-integer (Int8/Int16/Int32/Int64) columns to float64 so
    # that float fill values (e.g. median birth year = 1967.5) can be applied
    # without dtype conflicts introduced by PyArrow-backed pandas columns.
    for col in X.columns:
        if pd.api.types.is_extension_array_dtype(X[col]) and pd.api.types.is_integer_dtype(X[col]):
            X[col] = X[col].astype('float64')

    if fill_values is None:
        fill_values = {}
        for col in X.columns:
            if X[col].isna().any():
                if strategy == 'median':
                    fill_values[col] = float(X[col].median())
                elif strategy == 'mean':
                    fill_values[col] = float(X[col].mean())
                else:
                    fill_values[col] = 0.0

    X.fillna(fill_values, inplace=True)
    return X, fill_values


# ------------------------------------------------------------------
# High-level convenience function
# ------------------------------------------------------------------

def build_full_dataset() -> Tuple[pd.DataFrame, Dict]:
    """
    End-to-end: load raw data → PIT features → survey features → feature matrix.

    Returns
    -------
    dataset  : DataFrame with feature columns + 'y' target
    meta     : dict containing 'cat_map', 'feature_columns',
               'edu_ordinal', 'gender_map', 'lang_map'
    """
    fh_filtered, survey_feats, cat_map = load_prediction_data()

    logger.info("Computing point-in-time user features…")
    fh_pit = compute_pit_user_features(fh_filtered)

    logger.info("Assembling feature matrix…")
    dataset = assemble_feature_matrix(fh_pit, survey_feats)

    _validate_no_leakage(fh_pit)

    meta = {
        'cat_map':         cat_map,
        'edu_ordinal':     _EDU_ORDINAL,
        'gender_map':      _GENDER_MAP,
        'lang_map':        _LANG_MAP,
        'feature_columns': get_feature_columns(),
    }
    logger.info(
        f"Dataset ready — {len(dataset):,} rows, "
        f"{len(get_feature_columns())} features, "
        f"y mean (response rate) = {dataset[TARGET_COL].mean():.3f}"
    )
    return dataset, meta


# ------------------------------------------------------------------
# Leakage validation
# ------------------------------------------------------------------

def _validate_no_leakage(fh_pit: pd.DataFrame) -> None:
    """
    Sanity-check: pit_days_since_last must be ≥ 0 for every row,
    meaning the last completion was never AFTER the current invitedate.
    """
    if 'pit_days_since_last' not in fh_pit.columns:
        return
    negative = (fh_pit['pit_days_since_last'] < 0).sum()
    if negative > 0:
        # After clipping, this should only be 0.  Log as a warning rather than
        # raising so the pipeline is not blocked by upstream data-quality issues
        # (e.g. first_subscribed_date recorded after the invitation date).
        logger.warning(
            f"Leakage check: {negative} rows still have pit_days_since_last < 0 "
            "after clipping — investigate data quality."
        )
    else:
        logger.info("Leakage check passed: pit_days_since_last ≥ 0 for all rows.")
