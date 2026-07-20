"""
Model training for the response prediction pipeline.

Temporal cross-validation design
---------------------------------
For each fold the data is split purely on invitedate:

  Train window  : [train_start,  train_start + window_size_months)
  Test window   : [train_end,    train_end   + test_size_months)
  Stride        : sliding the train_start forward by stride_months each fold

For every invitation in a window the user's history features (pit_*) were
already computed from all events that occurred *before* that invitation's
invitedate — so the window only controls which invitations enter the training
set, not how far back in time the features look.

window_size_months is therefore also a hyperparameter: a larger training window
gives the model more examples but may include stale behaviour patterns.

Ramp-up filter
--------------
Users with fewer than RAMP_UP_THRESHOLD prior invitations are removed from each
fold's train and test sets.  This avoids cold-start rows where most PIT features
are undefined.

Pre-window summary features
---------------------------
For each fold, two additional features describe each user's *overall* history
before the training window starts:
  pre_window_invitations  — total invitations before train_start
  pre_window_completions  — total completions before train_start

These capture long-term engagement that falls outside the current window.

Hyperparameter tuning
---------------------
When tune_hyperparams=True, a RandomizedSearchCV is run over both model
hyperparameters and the window_size_months values listed in
WINDOW_SIZE_MONTHS_GRID (config).  A fresh set of folds is generated for each
candidate window size and the average AUC-ROC across those folds is used as
the score.

Depends on:
    - src/features/features_combined.py
    - src/models/evaluation.py
    - config/settings.py
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterSampler

import config.settings as settings
from src.features.features_combined import (
    TARGET_COL,
    get_feature_columns,
    impute_features,
)
from src.features.user_features import compute_pit_performance_score, compute_pit_days_since_last

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Sliding-window generator
# ------------------------------------------------------------------

def generate_windows(
    min_date: pd.Timestamp,
    max_date: pd.Timestamp,
    window_size_months: int = settings.WINDOW_SIZE_MONTHS,
    test_size_months:   int = settings.TEST_SIZE_MONTHS,
    stride_months:      int = settings.STRIDE_MONTHS,
) -> List[Dict[str, pd.Timestamp]]:
    """
    Produce a list of {train_start, train_end, test_start, test_end} windows.

    The training window covers the most recent `window_size_months` of history
    before the test period.  Successive windows slide forward by stride_months.
    Windows whose test_end would exceed max_date are discarded.
    """
    windows = []
    train_start = min_date.normalize()

    while True:
        train_end  = train_start + relativedelta(months=window_size_months)
        test_start = train_end
        test_end   = test_start + relativedelta(months=test_size_months)

        if test_end > max_date:
            break

        windows.append({
            'train_start': train_start,
            'train_end':   train_end,
            'test_start':  test_start,
            'test_end':    test_end,
        })
        train_start += relativedelta(months=stride_months)

    logger.info(
        f"Generated {len(windows)} windows "
        f"(window_size={window_size_months}m, stride={stride_months}m, "
        f"test_size={test_size_months}m)"
    )
    return windows


# ------------------------------------------------------------------
# Per-fold helpers
# ------------------------------------------------------------------

def add_pre_window_features(
    df_fold: pd.DataFrame,
    full_history: pd.DataFrame,
    window_start: pd.Timestamp,
) -> pd.DataFrame:
    """
    Attach two pre-window summary columns to df_fold.

    pre_window_invitations  : invitations for the user before window_start
    pre_window_completions  : completions for the user before window_start

    These capture long-term behaviour that lies outside the training window.
    """
    prior = full_history[full_history['invitedate'] < window_start]
    stats = (
        prior.groupby('sendyid')
        .agg(
            pre_window_invitations=('completed', 'count'),
            pre_window_completions=('completed', lambda x: (x == 2).sum()),
        )
        .reset_index()
    )
    return df_fold.merge(stats, on='sendyid', how='left').fillna(
        {'pre_window_invitations': 0, 'pre_window_completions': 0}
    )


def apply_ramp_up_filter(
    df: pd.DataFrame,
    min_prior: int = settings.RAMP_UP_THRESHOLD,
) -> pd.DataFrame:
    """
    Drop rows where the user had fewer than `min_prior` prior invitations at
    the time of the invitation.  Prevents cold-start rows with undefined PIT
    features from entering train/test sets.

    When pit_prior_invitations is not in the dataset (e.g. performance-only
    baseline mode), the filter is skipped.
    """
    if 'pit_prior_invitations' not in df.columns:
        return df
    before = len(df)
    df = df[df['pit_prior_invitations'] >= min_prior].copy()
    removed = before - len(df)
    if removed:
        logger.debug(f"Ramp-up filter removed {removed:,} cold-start rows.")
    return df


def apply_inactivity_filter(
    df: pd.DataFrame,
    max_days: int = settings.INACTIVITY_THRESHOLD,
) -> pd.DataFrame:
    """
    Drop rows where the user has been inactive for longer than max_days at
    the time of the invitation (point-in-time safe).

    Uses pit_days_since_last: days since last completion before this invitedate,
    or days since first subscription if the user has never completed.  Both
    cases are already computed point-in-time in compute_pit_user_features() /
    compute_pit_days_since_last(), so no future information leaks in.

    Skipped when pit_days_since_last is absent (raises a warning) or when
    APPLY_INACTIVITY_FILTER is False in settings.
    """
    if not settings.APPLY_INACTIVITY_FILTER:
        return df
    if 'pit_days_since_last' not in df.columns:
        logger.warning(
            "apply_inactivity_filter: pit_days_since_last not present — skipping."
        )
        return df
    before = len(df)
    df = df[df['pit_days_since_last'] <= max_days].copy()
    removed = before - len(df)
    if removed:
        logger.debug(
            f"Inactivity filter removed {removed:,} rows "
            f"(pit_days_since_last > {max_days} days)."
        )
    return df


# ------------------------------------------------------------------
# Fold preparation
# ------------------------------------------------------------------

def prepare_fold(
    dataset: pd.DataFrame,
    full_history: pd.DataFrame,
    window: Dict[str, pd.Timestamp],
    feature_cols: List[str],
    next_survey_only: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                     List[str], Dict[str, float]]]:
    """
    Slice dataset into train / test for one window, apply all preprocessing,
    and return numpy arrays ready for sklearn.

    Parameters
    ----------
    next_survey_only : if True, the test set is de-duplicated to each user's
        FIRST invitation inside the test window (one-step-ahead forecast per
        user).  If False (default), all invitations in the test window are
        included as separate prediction targets.

    Returns None if either split is empty after filtering.
    """
    train_mask = (
        (dataset['invitedate'] >= window['train_start'])
        & (dataset['invitedate'] <  window['train_end'])
    )
    test_mask = (
        (dataset['invitedate'] >= window['test_start'])
        & (dataset['invitedate'] <  window['test_end'])
    )

    train_df = apply_ramp_up_filter(dataset[train_mask].copy())
    test_df  = apply_ramp_up_filter(dataset[test_mask].copy())

    # PIT inactivity filter — removes trivially predictable negatives who have
    # been absent for more than INACTIVITY_THRESHOLD days at invite time.
    train_df = apply_inactivity_filter(train_df)
    test_df  = apply_inactivity_filter(test_df)

    # Keep only the earliest invitation per user in the test window so the
    # model answers "will this user respond to the *next* survey?" rather than
    # averaging over all surveys in the test period.
    if next_survey_only and len(test_df) > 0:
        test_df = (
            test_df
            .sort_values('invitedate')
            .groupby('sendyid', sort=False)
            .first()
            .reset_index()
        )
        logger.debug(
            f"next_survey_only: test set reduced to {len(test_df):,} users "
            f"(one row per user)."
        )

    if len(train_df) == 0 or len(test_df) == 0:
        logger.warning(f"Empty split for window {window}; skipping fold.")
        return None

    if settings.PERFORMANCE_FEATURE_ONLY:
        extra_cols = []
    else:
        extra_cols = ['pre_window_invitations', 'pre_window_completions']
        train_df = add_pre_window_features(train_df, full_history, window['train_start'])
        test_df  = add_pre_window_features(test_df,  full_history, window['train_start'])

    all_feat_cols = feature_cols + extra_cols

    X_train_df = train_df[all_feat_cols]
    X_test_df  = test_df[all_feat_cols]
    y_train    = train_df[TARGET_COL].values
    y_test     = test_df[TARGET_COL].values

    # Impute: fit statistics on train, apply same values to test
    X_train, fill_values = impute_features(X_train_df)
    X_test,  _           = impute_features(X_test_df, fill_values=fill_values)

    return (
        X_train.values, y_train,
        X_test.values,  y_test,
        all_feat_cols, fill_values,
    )


# ------------------------------------------------------------------
# Random Forest
# ------------------------------------------------------------------

def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: Optional[Dict] = None,
) -> RandomForestClassifier:
    """
    Fit a Random Forest classifier.  If `params` is provided it overrides the
    corresponding values from config.settings.
    """
    p = dict(
        n_estimators  = settings.RF_N_ESTIMATORS,
        max_depth     = settings.RF_MAX_DEPTH,
        min_samples_leaf = settings.RF_MIN_SAMPLES_LEAF,
        max_features  = settings.RF_MAX_FEATURES,
        class_weight  = settings.RF_CLASS_WEIGHT,
        n_jobs        = -1,
        random_state  = 42,
    )
    if params:
        p.update(params)

    clf = RandomForestClassifier(**p)
    clf.fit(X_train, y_train)
    return clf


# ------------------------------------------------------------------
# Hyperparameter tuning (nested over both RF params AND window size)
# ------------------------------------------------------------------

def tune_hyperparameters(
    dataset: pd.DataFrame,
    full_history: pd.DataFrame,
    feature_cols: List[str],
    n_iter: int = settings.TUNING_BUDGET,
    next_survey_only: bool = False,
) -> Dict:
    """
    Random search over RF hyperparameters AND window_size_months.

    For each candidate configuration, a fresh set of sliding windows is
    generated and the mean AUC-ROC across all folds is used as the score.

    Returns the best parameter dict found.
    """
    param_dist = {
        'n_estimators':       [50, 100, 200, 300],
        'max_depth':          [5, 8, 10, 15, None],
        'min_samples_leaf':   [10, 20, 50],
        'max_features':       ['sqrt', 'log2'],
        'window_size_months': getattr(settings, 'WINDOW_SIZE_MONTHS_GRID',
                                      [3, 6, 12, 18, 24]),
    }

    rng = np.random.RandomState(42)
    candidates = list(ParameterSampler(param_dist, n_iter=n_iter, random_state=rng))

    best_score  = -np.inf
    best_params = candidates[0]

    for i, candidate in enumerate(candidates):
        wsm = candidate.pop('window_size_months')
        rf_params = candidate

        windows = generate_windows(
            min_date=dataset['invitedate'].min(),
            max_date=dataset['invitedate'].max(),
            window_size_months=wsm,
        )
        if not windows:
            continue

        fold_aucs = []
        for window in windows:
            prepared = prepare_fold(dataset, full_history, window, feature_cols,
                                    next_survey_only=next_survey_only)
            if prepared is None:
                continue
            X_tr, y_tr, X_te, y_te, _, _ = prepared
            if len(np.unique(y_te)) < 2:
                continue
            rf = train_random_forest(X_tr, y_tr, params=rf_params)
            prob = rf.predict_proba(X_te)[:, 1]
            fold_aucs.append(roc_auc_score(y_te, prob))

        if not fold_aucs:
            continue

        mean_auc = float(np.mean(fold_aucs))
        candidate['window_size_months'] = wsm   # restore for logging
        logger.info(f"  Candidate {i+1}/{n_iter}: params={candidate}  "
                    f"mean AUC={mean_auc:.4f} ({len(fold_aucs)} folds)")

        if mean_auc > best_score:
            best_score  = mean_auc
            best_params = dict(candidate)

    logger.info(f"Best params (AUC={best_score:.4f}): {best_params}")
    return best_params


# ------------------------------------------------------------------
# Symbolic Regression (optional, requires PySR)
# ------------------------------------------------------------------

def train_symbolic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: List[str],
    rf_importances: np.ndarray,
) -> Optional[Any]:
    """
    Train a PySR model on the top SR_MAX_FEATURES features (ranked by RF
    importance).  Returns None if PySR is not installed.
    """
    try:
        from pysr import PySRRegressor
    except ImportError:
        logger.warning("PySR not installed — skipping symbolic regression.")
        return None

    top_idx      = np.argsort(rf_importances)[::-1][: settings.SR_MAX_FEATURES]
    X_sr         = X_train[:, top_idx]
    sr_feat_names = [feature_names[i] for i in top_idx]

    model = PySRRegressor(
        population_size = settings.SR_POPULATION_SIZE,
        niterations     = settings.SR_NITERATIONS,
        maxsize         = settings.SR_MAX_COMPLEXITY,
        binary_operators= ['+', '-', '*', '/'],
        unary_operators = ['exp', 'log', 'sqrt', 'abs'],
        verbosity       = 0,
        random_state    = 42,
    )
    model.fit(X_sr, y_train.astype(float), variable_names=sr_feat_names)
    logger.info(f"SR best equation: {model.get_best()['equation']}")
    return model


# ------------------------------------------------------------------
# Main pipeline entry point
# ------------------------------------------------------------------

def run_sliding_window_pipeline(
    dataset: pd.DataFrame,
    full_history: pd.DataFrame,
    results_dir: Path = settings.PREDICTION_RESULTS_DIR,
    tune_hyperparams: bool = False,
    use_sr: bool = settings.USE_SYMBOLIC_REGRESSION,
    next_survey_only: bool = False,
) -> List[Dict]:
    """
    Full sliding-window training and evaluation loop.

    Parameters
    ----------
    dataset       : output of features_combined.build_full_dataset()
    full_history  : raw filled_history (generated==False) for pre-window features
    results_dir   : directory to persist models and metrics
    tune_hyperparams : if True, run hyperparameter search (adds considerable runtime)
    use_sr        : if True, also train PySR symbolic regression per fold

    Returns
    -------
    List of per-fold result dicts (also written to results_dir/fold_results.json).
    """
    from src.models.evaluation import (
        compute_fold_metrics,
        extract_rf_importance,
        permutation_significance_test,
    )

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = get_feature_columns()

    # --- Optional: tune window size + RF hyperparameters first ---
    best_rf_params: Dict = {}
    chosen_window_size = settings.WINDOW_SIZE_MONTHS
    if tune_hyperparams:
        logger.info("Running hyperparameter search…")
        best = tune_hyperparameters(dataset, full_history, feature_cols,
                                    next_survey_only=next_survey_only)
        chosen_window_size = best.pop('window_size_months', settings.WINDOW_SIZE_MONTHS)
        best_rf_params = best
        _save_json({'window_size_months': chosen_window_size,
                    'rf_params': best_rf_params},
                   results_dir / 'best_hyperparams.json')

    windows = generate_windows(
        min_date=dataset['invitedate'].min(),
        max_date=dataset['invitedate'].max(),
        window_size_months=chosen_window_size,
    )

    fold_results: List[Dict] = []

    for fold_idx, window in enumerate(windows):
        logger.info(
            f"Fold {fold_idx + 1}/{len(windows)}: "
            f"train [{window['train_start'].date()} – {window['train_end'].date()}), "
            f"test  [{window['test_start'].date()}  – {window['test_end'].date()})"
        )

        prepared = prepare_fold(dataset, full_history, window, feature_cols,
                                next_survey_only=next_survey_only)
        if prepared is None:
            continue

        X_tr, y_tr, X_te, y_te, all_feat_cols, fill_values = prepared

        logger.info(
            f"  Train {len(X_tr):,} rows (y_mean={y_tr.mean():.3f})  "
            f"Test {len(X_te):,} rows (y_mean={y_te.mean():.3f})"
        )

        # --- Random Forest ---
        rf = train_random_forest(X_tr, y_tr, params=best_rf_params or None)
        y_prob = rf.predict_proba(X_te)[:, 1]

        # --- Evaluation ---
        metrics          = compute_fold_metrics(y_te, y_prob, settings.EVALUATION_THRESHOLD)
        perm_test        = permutation_significance_test(y_te, y_prob)
        importances      = extract_rf_importance(rf, all_feat_cols,
                                                 method=settings.RF_IMPORTANCE_METHOD)

        fold_result: Dict = {
            'fold':              fold_idx,
            'train_start':       str(window['train_start'].date()),
            'train_end':         str(window['train_end'].date()),
            'test_start':        str(window['test_start'].date()),
            'test_end':          str(window['test_end'].date()),
            'n_train':           int(len(X_tr)),
            'n_test':            int(len(X_te)),
            'train_y_mean':      float(y_tr.mean()),
            'test_y_mean':       float(y_te.mean()),
            'metrics':           metrics,
            'permutation_test':  perm_test,
            'top_features':      importances.to_dict(orient='records'),
        }

        # --- Optional: Symbolic Regression ---
        if use_sr:
            sr = train_symbolic_regression(
                X_tr, y_tr, all_feat_cols, rf.feature_importances_
            )
            if sr is not None:
                fold_result['sr_best_equation'] = str(sr.get_best()['equation'])
                _save_model(sr, results_dir / f"sr_fold_{fold_idx}.pkl")

        # --- Persist fold artefacts ---
        _save_model(rf, results_dir / f"rf_fold_{fold_idx}.pkl")
        _save_json(
            {'fill_values': fill_values, 'feature_cols': all_feat_cols},
            results_dir / f"fold_{fold_idx}_meta.json",
        )

        fold_results.append(fold_result)
        logger.info(
            f"  AUC-ROC={metrics['auc_roc']:.4f} "
            f"[{metrics['auc_roc_ci_low']:.4f}, {metrics['auc_roc_ci_high']:.4f}]  "
            f"NDCG@10={metrics['ndcg_top10']:.4f}  "
            f"NDCG@20={metrics['ndcg_top20']:.4f}  "
            f"Brier={metrics['brier']:.4f}  "
            f"AUC-PR={metrics['auc_pr']:.4f}"
        )

    _save_json({'folds': fold_results}, results_dir / 'fold_results.json')
    logger.info(
        f"Pipeline complete — {len(fold_results)} folds evaluated. "
        f"Results saved to {results_dir}"
    )
    return fold_results


# ------------------------------------------------------------------
# Direct-score baseline (no RF training)
# ------------------------------------------------------------------

def run_direct_score_baseline(
    results_dir: Path = settings.PREDICTION_RESULTS_DIR,
) -> List[Dict]:
    """
    Evaluate a point-in-time performance score directly as a ranking baseline
    (no RF training).

    Loads filled_history directly — no build_full_dataset() call needed.  Applies
    the same survey quality filter as the full pipeline, then computes a
    leak-free performance score via compute_pit_performance_score(): for each
    invitation row, only outcomes from strictly prior invitations (by invitedate)
    contribute to the score.  This avoids the leakage risk of the Dagster-stored
    ``performance`` column, which is computed at pipeline-run time and may
    incorporate future outcomes.

    The score is in [0, 100]; NaN (first invitation per user) is filled with 0.0
    and the whole range is normalised to [0, 1] before evaluation.

    pit_prior_invitations is derived via cumcount so the ramp-up filter is
    applied identically to the full-model pipeline.
    """
    from src.models.evaluation import (
        compute_fold_metrics,
        permutation_significance_test,
    )

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Direct-score baseline — loading filled_history…")
    needed = ['sendyid', 'sid', 'db', 'completed', 'invitedate',
              'submitdate', 'first_subscribed_date']
    fh = pd.read_parquet(
        settings.FILLED_HISTORY_TABLE,
        filters=[('generated', '==', False)],
        columns=needed,
    )
    for col in ('invitedate', 'submitdate', 'first_subscribed_date'):
        if col in fh.columns:
            fh[col] = (
                pd.to_datetime(fh[col], utc=False)
                .dt.tz_localize(None)
                .astype('datetime64[ns]')
            )

    # Apply the same survey quality filter as the full pipeline
    survey_stats = (
        fh.groupby(['sid', 'db'])
        .agg(
            invite_count=('sendyid', 'count'),
            survey_rr=('completed', lambda x: (x == 2).mean()),
        )
        .reset_index()
    )
    valid_surveys = survey_stats.loc[
        (survey_stats['survey_rr'] >= settings.SURVEY_RESPONSE_RATE_MIN)
        & (survey_stats['survey_rr'] <= settings.SURVEY_RESPONSE_RATE_MAX)
        & (survey_stats['invite_count'] >= settings.SURVEY_MIN_INVITES),
        ['sid', 'db'],
    ]
    fh = fh.merge(valid_surveys, on=['sid', 'db'], how='inner')
    logger.info(
        f"Survey filter: {len(valid_surveys)} surveys, {len(fh):,} rows retained."
    )

    # Sort chronologically per user — required for cumcount
    fh = fh.sort_values(['sendyid', 'invitedate']).reset_index(drop=True)

    # pit_prior_invitations: number of invitations strictly before the current row
    fh['pit_prior_invitations'] = fh.groupby('sendyid').cumcount()

    # pit_days_since_last: needed by apply_inactivity_filter (PIT-safe)
    logger.info("Computing PIT days-since-last for inactivity filter…")
    fh['pit_days_since_last'] = compute_pit_days_since_last(fh)

    # Leak-free performance score: computed from strictly prior outcomes only,
    # using the same decay as the full pipeline (settings.PERFORMANCE_WINDOW_SIZE
    # and settings.PERFORMANCE_DECAY).  NaN at position 0 per user (no prior data).
    logger.info("Computing leak-free PIT performance score…")
    fh['pit_performance_score'] = compute_pit_performance_score(fh)

    # Binary classification label
    fh['y'] = (fh['completed'] == 2).astype(int)

    # Save dataset stats for this baseline run
    _save_json(
        {
            'n_rows':        int(len(fh)),
            'n_users':       int(fh['sendyid'].nunique()),
            'n_surveys':     int(fh.groupby(['sid', 'db']).ngroups),
            'date_range':    [str(fh['invitedate'].min().date()),
                              str(fh['invitedate'].max().date())],
            'response_rate': float(fh['y'].mean()),
            'feature_cols':  ['pit_performance_score'],
        },
        results_dir / 'dataset_stats.json',
    )

    windows = generate_windows(
        min_date=fh['invitedate'].min(),
        max_date=fh['invitedate'].max(),
    )

    fold_results: List[Dict] = []

    for fold_idx, window in enumerate(windows):
        logger.info(
            f"Direct-score baseline fold {fold_idx + 1}/{len(windows)}: "
            f"test [{window['test_start'].date()} – {window['test_end'].date()})"
        )

        test_mask = (
            (fh['invitedate'] >= window['test_start'])
            & (fh['invitedate'] <  window['test_end'])
        )
        test_df = apply_ramp_up_filter(fh[test_mask].copy())
        test_df = apply_inactivity_filter(test_df)

        if len(test_df) == 0:
            logger.warning(f"Empty test split for window {window}; skipping fold.")
            continue

        y_test = test_df['y'].values

        if len(np.unique(y_test)) < 2:
            logger.warning(f"Single class in test fold {fold_idx}; skipping.")
            continue

        y_score = (
            test_df['pit_performance_score']
            .fillna(0.0)
            .clip(0.0, 100.0)
            .to_numpy(dtype=np.float64) / 100.0
        )

        metrics   = compute_fold_metrics(y_test, y_score, settings.EVALUATION_THRESHOLD)
        perm_test = permutation_significance_test(y_test, y_score)

        fold_results.append({
            'fold':             fold_idx,
            'train_start':      str(window['train_start'].date()),
            'train_end':        str(window['train_end'].date()),
            'test_start':       str(window['test_start'].date()),
            'test_end':         str(window['test_end'].date()),
            'n_train':          0,
            'n_test':           int(len(test_df)),
            'train_y_mean':     float('nan'),
            'test_y_mean':      float(y_test.mean()),
            'metrics':          metrics,
            'permutation_test': perm_test,
            'top_features':     [],
        })

        logger.info(
            f"  AUC-ROC={metrics['auc_roc']:.4f}  "
            f"AUC-PR={metrics['auc_pr']:.4f}  "
            f"Lift@10%={metrics.get('lift_top10', float('nan')):.3f}"
        )

    _save_json({'folds': fold_results}, results_dir / 'fold_results.json')
    logger.info(
        f"Direct-score baseline complete — {len(fold_results)} folds evaluated. "
        f"Results saved to {results_dir}"
    )
    return fold_results


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _save_model(model: Any, path: Path) -> None:
    with open(path, 'wb') as f:
        pickle.dump(model, f)


def _save_json(obj: Any, path: Path) -> None:
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=str)
