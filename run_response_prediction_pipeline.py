"""
Response Prediction Pipeline — main entry point.

Usage
-----
    # Full run on all data
    python run_response_prediction_pipeline.py

    # Quick validation on a date-range subset
    python run_response_prediction_pipeline.py --subset-years 2022 2023

    # With hyperparameter tuning
    python run_response_prediction_pipeline.py --tune

    # Also train Symbolic Regression (requires PySR)
    python run_response_prediction_pipeline.py --sr

    # Baseline run: Sotomo's pre-computed performance score used directly (no RF training)
    python run_response_prediction_pipeline.py --performance-only \
        --results-dir Results/response_prediction_baseline

    # Compare this run against a reference run (e.g. baseline)
    # Runs a Wilcoxon signed-rank test on paired per-fold AUC-ROC values
    python run_response_prediction_pipeline.py \
        --results-dir Results/response_prediction \
        --compare-dir Results/response_prediction_baseline

Outputs (written to Results/response_prediction/)
--------------------------------------------------
    rf_fold_<N>.pkl               trained Random Forest for fold N
    fold_<N>_meta.json            fill-values and feature list for fold N
    fold_results.json             per-fold metrics, permutation test, and top features
    aggregated_metrics.json       mean ± std across all folds
    permutation_significance.json Fisher-combined p-value across folds
    feature_importance.csv        averaged feature importances
    best_hyperparams.json         (only if --tune is used)
    sr_fold_<N>.pkl               (only if --sr is used)
    comparison.json               (only if --compare-dir is used)
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import config.settings as settings
from src.features.features_combined import build_full_dataset
from src.models.evaluation import (
    aggregate_feature_importance,
    aggregate_fold_metrics,
    aggregate_permutation_results,
    compare_fold_results,
    print_aggregated_metrics,
)
from src.models.trainer import run_direct_score_baseline, run_sliding_window_pipeline

# ── project root on sys.path so relative imports work ──────────────────────
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ── logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(name)s — %(message)s',
    datefmt='%H:%M:%S',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(settings.PREDICTION_RESULTS_DIR / 'pipeline.log',
                            mode='w'),
    ],
)
logger = logging.getLogger(__name__)


# ── CLI ─────────────────────────────────────────────────────────────────────
def _parse_args():
    p = argparse.ArgumentParser(description='Response Prediction Pipeline')
    p.add_argument('--subset-years', nargs=2, type=int, metavar=('START', 'END'),
                   help='Restrict to invitations in [START, END] (e.g. 2022 2023)')
    p.add_argument('--tune', action='store_true',
                   help='Run hyperparameter search (window size + RF params)')
    p.add_argument('--sr', action='store_true',
                   help='Also train Symbolic Regression per fold (requires PySR)')
    p.add_argument('--next-survey', action='store_true',
                   help='Test on each user\'s first upcoming invitation only '
                        '(one-step-ahead per user instead of all invitations in the window)')
    p.add_argument('--results-dir', type=Path,
                   default=settings.PREDICTION_RESULTS_DIR,
                   help='Directory to write all outputs')
    p.add_argument('--performance-only', action='store_true',
                   help='Use the pre-computed Sotomo performance score directly as a '
                        'ranking baseline (score ÷ 100, no RF training)')
    p.add_argument('--compare-dir', type=Path, default=None,
                   metavar='DIR',
                   help='After evaluation, compare this run against fold_results.json '
                        'in DIR using a Wilcoxon signed-rank test on per-fold AUC-ROC')
    return p.parse_args()


# ── helpers ──────────────────────────────────────────────────────────────────
def _save_json(obj, path: Path) -> None:
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=str)


# ── main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    args = _parse_args()
    results_dir: Path = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Response Prediction Pipeline")
    logger.info("=" * 60)

    # ── Direct-score baseline (performance score only, no RF training) ────────
    if args.performance_only:
        logger.info(
            "Baseline mode: using pre-computed performance score directly "
            "(shift-by-1 per user for PIT safety, then ÷100 — no RF training)."
        )
        fold_results = run_direct_score_baseline(results_dir=results_dir)

        if not fold_results:
            logger.error("No folds produced results — check date range and filters.")
            return

        logger.info("Aggregating baseline results…")
        aggregated = aggregate_fold_metrics(fold_results)
        print_aggregated_metrics(aggregated)
        _save_json(aggregated, results_dir / 'aggregated_metrics.json')
        perm_summary = aggregate_permutation_results(fold_results)
        _save_json(perm_summary, results_dir / 'permutation_significance.json')
        logger.info(f"\nAll outputs saved to: {results_dir}")
        logger.info("Baseline complete.")
        return

    # ── Step 1: Build feature matrix ────────────────────────────────────────
    logger.info("Step 1 — Loading data and computing features…")
    dataset, meta = build_full_dataset()

    # Optional: restrict to a date subset for quick validation
    if args.subset_years:
        start_year, end_year = args.subset_years
        mask = (
            (dataset['invitedate'].dt.year >= start_year)
            & (dataset['invitedate'].dt.year <= end_year)
        )
        dataset = dataset[mask].copy()
        logger.info(
            f"Subset filter: {len(dataset):,} rows "
            f"(years {start_year}–{end_year})"
        )

    if dataset.empty:
        logger.error("Dataset is empty after filtering — aborting.")
        return

    stats = {
        'n_rows':        int(len(dataset)),
        'n_users':       int(dataset['sendyid'].nunique()),
        'n_surveys':     int(dataset.groupby(['sid', 'db']).ngroups),
        'date_range':    [str(dataset['invitedate'].min().date()),
                          str(dataset['invitedate'].max().date())],
        'response_rate': float(dataset['y'].mean()),
        'feature_cols':  meta['feature_columns'],
    }
    _save_json(stats, results_dir / 'dataset_stats.json')
    logger.info(
        f"Dataset: {stats['n_rows']:,} rows, "
        f"{stats['n_users']:,} users, "
        f"{stats['n_surveys']} surveys, "
        f"response_rate={stats['response_rate']:.3f}"
    )

    # ── Step 2: Load the full (unfiltered) history for pre-window features ──
    logger.info("Step 2 — Loading full history for pre-window features…")
    full_history = pd.read_parquet(
        settings.FILLED_HISTORY_TABLE,
        filters=[('generated', '==', False)],
        columns=['sendyid', 'completed', 'invitedate'],
    )
    full_history['invitedate'] = pd.to_datetime(full_history['invitedate'])

    # ── Step 3: Run sliding-window pipeline ─────────────────────────────────
    logger.info("Step 3 — Running sliding-window training…")
    fold_results = run_sliding_window_pipeline(
        dataset=dataset,
        full_history=full_history,
        results_dir=results_dir,
        tune_hyperparams=args.tune,
        use_sr=args.sr,
        next_survey_only=args.next_survey,
    )

    if not fold_results:
        logger.error("No folds produced results — check date range and filters.")
        return

    # ── Step 4: Aggregate and report ────────────────────────────────────────
    logger.info("Step 4 — Aggregating results…")
    aggregated = aggregate_fold_metrics(fold_results)
    print_aggregated_metrics(aggregated)
    _save_json(aggregated, results_dir / 'aggregated_metrics.json')

    # Permutation significance test aggregated across folds (Fisher's method)
    perm_summary = aggregate_permutation_results(fold_results)
    _save_json(perm_summary, results_dir / 'permutation_significance.json')

    # Feature importances averaged across folds
    if any(fold.get('top_features') for fold in fold_results):
        importance_df = aggregate_feature_importance(fold_results)
        importance_df.to_csv(results_dir / 'feature_importance.csv', index=False)
        logger.info("\nTop 10 features (mean importance across folds):")
        for _, row in importance_df.head(10).iterrows():
            logger.info(f"  {row['feature']:<30} {row['mean_importance']:.4f}")

    # Leakage sanity check (AUC must be > 0.5 random baseline)
    mean_auc = aggregated.get('auc_roc', {}).get('mean', float('nan'))
    if mean_auc < 0.5:
        logger.warning(
            f"Mean AUC-ROC = {mean_auc:.4f} < 0.5 — model is worse than random. "
            "Check for data issues or label distribution."
        )
    else:
        logger.info(f"Mean AUC-ROC = {mean_auc:.4f} > 0.5 ✓")

    # ── Step 5: Optional comparison against a reference run ─────────────────
    if args.compare_dir is not None:
        ref_results_path = Path(args.compare_dir) / 'fold_results.json'
        if not ref_results_path.exists():
            logger.warning(
                f"--compare-dir: fold_results.json not found in {args.compare_dir}"
            )
        else:
            logger.info(f"Step 5 — Comparing against reference run in {args.compare_dir}…")
            with open(ref_results_path) as f:
                ref_fold_results = json.load(f)['folds']
            comparison = compare_fold_results(
                results_a=ref_fold_results,
                results_b=fold_results,
                label_a=Path(args.compare_dir).name,
                label_b=results_dir.name,
            )
            _save_json(comparison, results_dir / 'comparison.json')
            logger.info(f"Comparison saved to {results_dir / 'comparison.json'}")

    logger.info(f"\nAll outputs saved to: {results_dir}")
    logger.info("Pipeline complete.")


if __name__ == '__main__':
    main()
