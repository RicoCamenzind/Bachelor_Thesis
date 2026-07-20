"""
Evaluation metrics for the response prediction pipeline.

Computes per-fold and aggregated metrics:
  - AUC-ROC  (+ 95 % bootstrap CI)
  - AUC-PR  (precision-recall curve area)
  - Brier score
  - Precision / Recall / F1 at a fixed decision threshold
  - Lift at top-decile
  - NDCG at top 10 % and top 20 % of predicted scores

Significance testing:
  - permutation_significance_test()  — label-permutation test per fold; checks
    whether the observed AUC-ROC is significantly above chance (null: no
    predictive signal).
  - aggregate_permutation_results()  — combines per-fold p-values across all
    folds using Fisher's combined probability method.

Comparison utility:
  - compare_fold_results()  — Wilcoxon signed-rank test between two pipeline runs

Also provides feature importance extraction for Random Forest models.

Depends on:
    - config/settings.py
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    ndcg_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config.settings as settings

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Per-fold metrics
# ------------------------------------------------------------------

def compute_fold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = settings.EVALUATION_THRESHOLD,
) -> Dict[str, float]:
    """
    Compute all classification metrics for one fold.

    Parameters
    ----------
    y_true     : binary ground-truth labels
    y_prob     : predicted probabilities for the positive class
    threshold  : decision threshold for binary predictions

    Returns
    -------
    Dict with keys: auc_roc, auc_roc_ci_low, auc_roc_ci_high,
                    auc_pr, brier, precision, recall, f1,
                    lift_top10, ndcg_top10, ndcg_top20
    """
    _nan_keys = (
        'auc_roc', 'auc_roc_ci_low', 'auc_roc_ci_high',
        'auc_pr', 'brier', 'precision', 'recall', 'f1',
        'lift_top10', 'ndcg_top10', 'ndcg_top20',
    )
    if len(np.unique(y_true)) < 2:
        logger.warning("Only one class present in y_true — skipping AUC metrics.")
        return {k: float('nan') for k in _nan_keys}

    y_pred = (y_prob >= threshold).astype(int)

    auc_roc = float(roc_auc_score(y_true, y_prob))
    auc_pr  = float(average_precision_score(y_true, y_prob))
    brier   = float(brier_score_loss(y_true, y_prob))

    # 95 % bootstrap CI on AUC-ROC (calibration-free uncertainty estimate)
    ci_low, ci_high = _bootstrap_auc_ci(y_true, y_prob)

    # Threshold-dependent metrics
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall    = float(recall_score(y_true, y_pred, zero_division=0))
    f1        = float(f1_score(y_true, y_pred, zero_division=0))

    # Rank-based metrics (calibration-free)
    lift_top10 = _lift_at_top_decile(y_true, y_prob)
    ndcg_top10 = _ndcg_at_k(y_true, y_prob, k_frac=0.10)
    ndcg_top20 = _ndcg_at_k(y_true, y_prob, k_frac=0.20)

    return {
        'auc_roc':          auc_roc,
        'auc_roc_ci_low':   ci_low,
        'auc_roc_ci_high':  ci_high,
        'auc_pr':           auc_pr,
        'brier':            brier,
        'precision':        precision,
        'recall':           recall,
        'f1':               f1,
        'lift_top10':       lift_top10,
        'ndcg_top10':       ndcg_top10,
        'ndcg_top20':       ndcg_top20,
    }


def _lift_at_top_decile(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Lift = (response rate in top 10 % of predicted scores)
           / (overall response rate).
    """
    base_rate = y_true.mean()
    if base_rate == 0:
        return float('nan')
    n_top = max(1, int(len(y_true) * 0.1))
    top_idx = np.argsort(y_prob)[::-1][:n_top]
    top_rate = y_true[top_idx].mean()
    return float(top_rate / base_rate)


def _ndcg_at_k(y_true: np.ndarray, y_prob: np.ndarray, k_frac: float) -> float:
    """
    NDCG at the top k_frac fraction of the ranked list.

    Uses binary relevance (0/1 labels).  k_frac=0.10 means top 10 % of
    test-set rows by predicted score.
    """
    k = max(1, int(len(y_true) * k_frac))
    return float(ndcg_score(y_true.reshape(1, -1), y_prob.reshape(1, -1), k=k))


def _bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = settings.BOOTSTRAP_N_SAMPLES,
    ci: float = 0.95,
) -> Tuple[float, float]:
    """
    Estimate a bootstrap confidence interval for AUC-ROC.

    Parameters
    ----------
    n_bootstrap : number of bootstrap resamples
    ci          : confidence level (default 0.95 → 95 % CI)

    Returns
    -------
    (ci_low, ci_high) — lower and upper bounds of the CI
    """
    rng = np.random.RandomState(42)
    n = len(y_true)
    aucs: List[float] = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))
    if not aucs:
        return float('nan'), float('nan')
    alpha = (1.0 - ci) / 2.0
    return (
        float(np.percentile(aucs, 100.0 * alpha)),
        float(np.percentile(aucs, 100.0 * (1.0 - alpha))),
    )


# ------------------------------------------------------------------
# Metric aggregation across folds
# ------------------------------------------------------------------

def aggregate_fold_metrics(fold_results: List[Dict]) -> Dict[str, Dict[str, float]]:
    """
    Compute mean ± std of each metric across all folds.

    Parameters
    ----------
    fold_results : list of fold result dicts as returned by run_sliding_window_pipeline

    Returns
    -------
    Dict mapping metric name → {'mean': …, 'std': …, 'min': …, 'max': …}
    """
    # Use the union of keys across all folds (preserving first-seen order) so
    # that metrics added in later folds are not silently dropped.
    metric_keys = list(dict.fromkeys(k for r in fold_results for k in r['metrics']))
    aggregated = {}
    for key in metric_keys:
        values = [r['metrics'][key] for r in fold_results
                  if not np.isnan(r['metrics'].get(key, float('nan')))]
        if not values:
            aggregated[key] = {'mean': float('nan'), 'std': float('nan'),
                               'min': float('nan'), 'max': float('nan')}
        else:
            aggregated[key] = {
                'mean': float(np.mean(values)),
                'std':  float(np.std(values)),
                'min':  float(np.min(values)),
                'max':  float(np.max(values)),
            }
    return aggregated


def print_aggregated_metrics(aggregated: Dict[str, Dict[str, float]]) -> None:
    """Pretty-print aggregated metrics."""
    print("\n=== Aggregated Metrics (mean ± std) ===")
    for key, stats in aggregated.items():
        print(f"  {key:<15}: {stats['mean']:.4f} ± {stats['std']:.4f}  "
              f"[{stats['min']:.4f}, {stats['max']:.4f}]")


# ------------------------------------------------------------------
# Feature importance
# ------------------------------------------------------------------

def extract_rf_importance(
    model,
    feature_names: List[str],
    method: str = settings.RF_IMPORTANCE_METHOD,
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Extract feature importances from a fitted RandomForestClassifier.

    Parameters
    ----------
    model        : fitted sklearn RandomForestClassifier
    feature_names: list of feature names matching model's input
    method       : 'impurity' (fast MDI) or 'permutation' (model-agnostic,
                   requires X_test and y_test)
    X_test       : test feature matrix (required for permutation method)
    y_test       : test labels       (required for permutation method)

    Returns
    -------
    DataFrame sorted by importance descending with columns:
        feature, importance
    """
    if method == 'permutation':
        if X_test is None or y_test is None:
            logger.warning("Permutation importance requires X_test and y_test; "
                           "falling back to impurity.")
            method = 'impurity'
        else:
            result = permutation_importance(
                model, X_test, y_test,
                n_repeats=10, random_state=42, n_jobs=-1,
                scoring='roc_auc',
            )
            importances = result.importances_mean
    if method == 'impurity':
        importances = model.feature_importances_

    df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    return df.sort_values('importance', ascending=False).reset_index(drop=True)


def aggregate_feature_importance(fold_results: List[Dict]) -> pd.DataFrame:
    """
    Average feature importances across all folds.

    Parameters
    ----------
    fold_results : list of fold dicts from run_sliding_window_pipeline

    Returns
    -------
    DataFrame sorted by mean importance with columns: feature, mean_importance, std_importance
    """
    records = []
    for r in fold_results:
        for entry in r.get('top_features', []):
            records.append(entry)

    if not records:
        return pd.DataFrame(columns=['feature', 'mean_importance', 'std_importance'])

    df = pd.DataFrame(records)
    agg = (
        df.groupby('feature')['importance']
        .agg(mean_importance='mean', std_importance='std')
        .reset_index()
        .sort_values('mean_importance', ascending=False)
        .reset_index(drop=True)
    )
    return agg


# ------------------------------------------------------------------
# Model comparison
# ------------------------------------------------------------------

def compare_fold_results(
    results_a: List[Dict],
    results_b: List[Dict],
    label_a: str = 'model_a',
    label_b: str = 'model_b',
    metric: str = 'auc_roc',
) -> Dict:
    """
    Compare two sets of fold results using a Wilcoxon signed-rank test on the
    per-fold metric values.  Folds are matched by (train_start, test_start).

    The Wilcoxon signed-rank test is non-parametric and appropriate here
    because (a) the fold AUC values are paired on the same data slices,
    (b) normality cannot be assumed with ~26 folds, and (c) it is rank-based
    so it does not require calibrated scores.

    Parameters
    ----------
    results_a, results_b : fold result lists from run_sliding_window_pipeline
    label_a, label_b     : human-readable names for printing
    metric               : which metric key to compare (default: 'auc_roc')

    Returns
    -------
    Dict with keys: metric, label_a, label_b, n_matched_folds,
                    mean_a, mean_b, mean_delta, delta_ci_low, delta_ci_high,
                    wilcoxon_statistic, wilcoxon_p_value, significant_at_05
    """
    # Index folds by (train_start, test_start) to pair them correctly
    def _index(results):
        return {(r['train_start'], r['test_start']): r['metrics'].get(metric, float('nan'))
                for r in results}

    idx_a = _index(results_a)
    idx_b = _index(results_b)
    common_keys = sorted(set(idx_a) & set(idx_b))

    pairs = [(idx_a[k], idx_b[k]) for k in common_keys
             if not (np.isnan(idx_a[k]) or np.isnan(idx_b[k]))]

    if len(pairs) < 2:
        logger.warning(
            f"compare_fold_results: only {len(pairs)} matched folds — "
            "cannot run Wilcoxon test."
        )
        return {'error': 'insufficient matched folds', 'n_matched_folds': len(pairs)}

    vals_a = np.array([p[0] for p in pairs])
    vals_b = np.array([p[1] for p in pairs])
    deltas = vals_b - vals_a

    # Wilcoxon signed-rank test (two-sided)
    stat, p_value = scipy_stats.wilcoxon(deltas, alternative='two-sided')

    # Bootstrap CI on mean delta
    rng = np.random.RandomState(42)
    boot_means = [
        np.mean(rng.choice(deltas, size=len(deltas), replace=True))
        for _ in range(settings.BOOTSTRAP_N_SAMPLES)
    ]
    delta_ci_low  = float(np.percentile(boot_means, 2.5))
    delta_ci_high = float(np.percentile(boot_means, 97.5))

    result = {
        'metric':               metric,
        'label_a':              label_a,
        'label_b':              label_b,
        'n_matched_folds':      len(pairs),
        f'mean_{label_a}':      float(vals_a.mean()),
        f'mean_{label_b}':      float(vals_b.mean()),
        'mean_delta':           float(deltas.mean()),
        'delta_ci_low':         delta_ci_low,
        'delta_ci_high':        delta_ci_high,
        'wilcoxon_statistic':   float(stat),
        'wilcoxon_p_value':     float(p_value),
        'significant_at_05':    bool(p_value < 0.05),
    }

    print(f"\n=== Model Comparison ({metric}) ===")
    print(f"  {label_a:<20}: {vals_a.mean():.4f} ± {vals_a.std():.4f}")
    print(f"  {label_b:<20}: {vals_b.mean():.4f} ± {vals_b.std():.4f}")
    print(f"  Mean delta ({label_b} − {label_a}): {deltas.mean():+.4f}  "
          f"95% CI [{delta_ci_low:+.4f}, {delta_ci_high:+.4f}]")
    print(f"  Wilcoxon signed-rank: W={stat:.1f}, p={p_value:.4f}  "
          f"({'significant' if p_value < 0.05 else 'not significant'} at α=0.05)")

    return result


# ------------------------------------------------------------------
# Randomisation (label-permutation) significance test
# ------------------------------------------------------------------

def permutation_significance_test(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_permutations: int = settings.PERMUTATION_N_SAMPLES,
) -> Dict[str, float]:
    """
    Label-permutation test for a single fold.

    Tests the null hypothesis that the model has no predictive power by
    repeatedly shuffling the true labels and measuring the AUC-ROC on the
    shuffled data.  The empirical p-value is the fraction of permuted AUCs
    that are >= the observed AUC (one-sided upper tail).

    Under the null the expected AUC-ROC is 0.5 regardless of class balance,
    so this test is robust to the class imbalance common in survey response
    data.

    Parameters
    ----------
    y_true         : binary ground-truth labels
    y_prob         : predicted probabilities for the positive class
    n_permutations : number of label shuffles used to build the null
                     distribution (default: PERMUTATION_N_SAMPLES)

    Returns
    -------
    Dict with keys:
        observed_auc      — AUC-ROC on the real labels
        null_mean         — mean AUC-ROC under the null distribution
        null_std          — std  AUC-ROC under the null distribution
        p_value           — one-sided permutation p-value
        significant_at_05 — bool, True if p_value < 0.05
    """
    _nan_keys = ('observed_auc', 'null_mean', 'null_std', 'p_value')
    if len(np.unique(y_true)) < 2:
        logger.warning("Only one class present — skipping permutation test.")
        return {k: float('nan') for k in _nan_keys} | {'significant_at_05': False}

    observed_auc = float(roc_auc_score(y_true, y_prob))

    rng = np.random.RandomState(42)
    null_aucs: List[float] = []
    for _ in range(n_permutations):
        y_shuffled = rng.permutation(y_true)
        if len(np.unique(y_shuffled)) < 2:
            continue
        null_aucs.append(float(roc_auc_score(y_shuffled, y_prob)))

    null_arr = np.array(null_aucs)
    p_value  = float((null_arr >= observed_auc).mean())

    return {
        'observed_auc':      observed_auc,
        'null_mean':         float(null_arr.mean()),
        'null_std':          float(null_arr.std()),
        'p_value':           p_value,
        'significant_at_05': bool(p_value < 0.05),
    }


def aggregate_permutation_results(fold_results: List[Dict]) -> Dict:
    """
    Combine per-fold permutation p-values across all folds.

    Uses Fisher's combined probability method:

        χ²  =  −2 · Σ ln(pᵢ)   ~  χ²(2k)  under the joint null

    where k is the number of folds contributing a valid p-value.  The
    combined p-value answers "is the model consistently above chance across
    all temporal folds?" rather than just in any single fold.

    Parameters
    ----------
    fold_results : list of fold dicts from run_sliding_window_pipeline,
                   each containing a 'permutation_test' sub-dict

    Returns
    -------
    Dict with keys:
        n_folds               — number of folds with valid permutation results
        mean_p_value          — arithmetic mean of per-fold p-values
        median_p_value        — median of per-fold p-values
        n_significant_folds   — folds significant at α=0.05
        fisher_chi2           — Fisher's χ² statistic
        fisher_p_value        — combined p-value (Fisher's method)
        significant_at_05     — bool, True if fisher_p_value < 0.05
    """
    pvals = [
        r['permutation_test']['p_value']
        for r in fold_results
        if 'permutation_test' in r
        and not np.isnan(r['permutation_test'].get('p_value', float('nan')))
    ]

    if not pvals:
        logger.warning("aggregate_permutation_results: no valid per-fold p-values found.")
        return {'error': 'no permutation test results found'}

    pvals_arr = np.array(pvals)

    # Clip to avoid log(0); a p-value of 0 is treated as 1/n_permutations
    clipped   = np.clip(pvals_arr, 1e-10, 1.0)
    chi2_stat = float(-2.0 * np.sum(np.log(clipped)))
    fisher_p  = float(scipy_stats.chi2.sf(chi2_stat, df=2 * len(pvals)))

    result = {
        'n_folds':             len(pvals),
        'mean_p_value':        float(pvals_arr.mean()),
        'median_p_value':      float(np.median(pvals_arr)),
        'n_significant_folds': int((pvals_arr < 0.05).sum()),
        'fisher_chi2':         chi2_stat,
        'fisher_p_value':      fisher_p,
        'significant_at_05':   bool(fisher_p < 0.05),
    }

    print("\n=== Permutation Significance Test (aggregated) ===")
    print(f"  Folds analysed     : {result['n_folds']}")
    print(f"  Significant folds  : {result['n_significant_folds']} / {result['n_folds']} (α=0.05)")
    print(f"  Per-fold p-values  : mean={result['mean_p_value']:.4f}  "
          f"median={result['median_p_value']:.4f}")
    print(f"  Fisher combined    : χ²={chi2_stat:.2f}  p={fisher_p:.4f}  "
          f"({'significant' if result['significant_at_05'] else 'not significant'} at α=0.05)")

    return result
