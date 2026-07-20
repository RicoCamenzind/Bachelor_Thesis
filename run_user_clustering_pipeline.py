"""Main entry point for AI-Optimized User Clustering Workflow.

Uses the generic `ClusteringPipeline` (Phases 1-5) with user-specific preprocessing.

Usage:
    python run_user_clustering_pipeline.py
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from datetime import datetime

from config.settings import PANEL_CLUSTERED
from src.clustering.pipeline import ClusteringPipeline
from src.preprocessing.user_preprocessing_ml import load_and_preprocess_users


# =====================================
# CLUSTERING CONFIGURATION
# =====================================
K_SELECTION_METRIC = 'bic'  # Options: 'bic', 'aic', 'silhouette', 'davies_bouldin'
STABILITY_TOLERANCE = 0.03
TIEBREAKER_METRIC = 'bic'

# Performance tunables (use smaller values for large panel sizes)
SAMPLE_SIZE = 50000  # Subsample size for Phase 1 K selection
STABILITY_ITERATIONS = 50  # Reduce to speed up stability analysis

GENERATE_VISUALIZATIONS = True
SAVE_FINAL_MODEL = True
SAVE_CLUSTERED_PANEL = True


def print_configuration():
    """Print current configuration settings."""
    print("\n" + "─" * 60)
    print("CONFIGURATION")
    print("─" * 60)

    print("\nClustering Settings:")
    print(f"  K Selection Metric: {K_SELECTION_METRIC}")
    print(f"  Stability Tolerance: {STABILITY_TOLERANCE}")
    print(f"  Tiebreaker Metric: {TIEBREAKER_METRIC}")
    print(f"  Generate Visualizations: {GENERATE_VISUALIZATIONS}")
    print(f"  Save Final Model: {SAVE_FINAL_MODEL}")
    print(f"  Save Clustered Panel: {SAVE_CLUSTERED_PANEL}")
    print("─" * 60)


def run_pipeline():
    """Run complete user clustering pipeline."""
    start_time = datetime.now()
    print("\n" + "=" * 80)
    print(" " * 20 + "USER CLUSTERING PIPELINE")
    print(" " * 25 + f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    print_configuration()

    try:
        # ===== PHASE 0: PREPROCESSING =====
        print("\n" + "═" * 80)
        print("PHASE 0: PREPROCESSING")
        print("═" * 80)

        conditions, panel = load_and_preprocess_users(fit=True)

        print(f"\n✓ Preprocessing complete:")
        print(f"  Total users: {len(panel)}")
        print(f"  Conditions generated: {len(conditions)}")
        for cond_name, cond_data in conditions.items():
            print(f"    {cond_name}: {cond_data['X'].shape}")

        # ===== PHASES 1-5: CLUSTERING PIPELINE =====
        pipeline = ClusteringPipeline(
            entity_type='user',
            k_selection_metric=K_SELECTION_METRIC,
            stability_tolerance=STABILITY_TOLERANCE,
            tiebreaker_metric=TIEBREAKER_METRIC,
            stability_iterations=STABILITY_ITERATIONS,
            sample_size=SAMPLE_SIZE,
        )
        pipeline.run_full_pipeline(conditions, panel, visualize=GENERATE_VISUALIZATIONS)

        # ===== SAVE MODEL =====
        if SAVE_FINAL_MODEL:
            print("\n" + "─" * 60)
            print("SAVING MODEL")
            print("─" * 60)
            pipeline.save_final_model()

        # ===== SAVE CLUSTERED PANEL =====
        if SAVE_CLUSTERED_PANEL:
            X_best = conditions[pipeline.winning_condition]['X']
            labels = pipeline.winning_gmm.predict(X_best)
            probabilities = pipeline.winning_gmm.predict_proba(X_best).max(axis=1)

            panel_clustered = panel.copy()
            panel_clustered['cluster'] = labels
            panel_clustered['cluster_confidence'] = probabilities

            panel_clustered.to_parquet(PANEL_CLUSTERED, index=False)
            print(f"\nSaved clustered panel to: {PANEL_CLUSTERED}")

        # ===== SUMMARY =====
        end_time = datetime.now()
        elapsed = (end_time - start_time).total_seconds() / 60

        print("\n" + "=" * 80)
        print(" " * 25 + "PIPELINE SUMMARY")
        print("=" * 80)

        print(f"\n✓ Winning Condition: {pipeline.winning_condition}")
        print(f"  Optimal K: {pipeline.winning_k}")
        print(f"  Selection Reason: {pipeline.selection_reason}")

        if pipeline.stability_a_results and pipeline.winning_condition:
            stability_score = pipeline.stability_a_results[pipeline.winning_condition]['stability_score']
            print(f"  Type A Stability: {stability_score:.4f}")

        if pipeline.stability_b_results:
            consistency = pipeline.stability_b_results.get("mean_consistency", None)
            if consistency:
                print(f"  Type B Consistency: {consistency:.4f}")

        if pipeline.downstream_validation:
            r2_improvement = pipeline.downstream_validation.get("improvement_r2", 0)
            baseline_r2 = pipeline.downstream_validation['baseline']['r2_mean']
            cluster_r2 = pipeline.downstream_validation['cluster_model']['r2_mean']
            improvement_pct = (r2_improvement / baseline_r2 * 100) if baseline_r2 != 0 else 0
            print(f"\n  Downstream Validation:")
            print(f"    Baseline R²: {baseline_r2:.4f}")
            print(f"    Cluster Model R²: {cluster_r2:.4f}")
            print(f"    R² Improvement: {r2_improvement:+.4f} ({improvement_pct:+.1f}%)")

        if pipeline.feature_importance and 'block_importance' in pipeline.feature_importance:
            print(f"\n  Feature Block Importance:")
            for block, pct in sorted(
                pipeline.feature_importance['block_importance'].items(),
                key=lambda x: x[1],
                reverse=True
            ):
                print(f"    {block}: {pct:.1f}%")

        print(f"\nTotal runtime: {elapsed:.1f} minutes")
        print(f"Completed: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")

        print("\n" + "=" * 80)
        print(" " * 28 + "✓ PIPELINE COMPLETE")
        print("=" * 80 + "\n")

        return {
            'winning_condition': pipeline.winning_condition,
            'winning_k': pipeline.winning_k,
            'selection_reason': pipeline.selection_reason,
            'k_results': pipeline.k_results,
            'stability_a': pipeline.stability_a_results,
            'stability_b': pipeline.stability_b_results,
            'feature_importance': pipeline.feature_importance,
            'downstream_validation': pipeline.downstream_validation,
            'runtime_minutes': elapsed,
            'configuration': {
                'k_selection_metric': K_SELECTION_METRIC,
                'stability_tolerance': STABILITY_TOLERANCE,
                'tiebreaker_metric': TIEBREAKER_METRIC,
            }
        }

    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    results = run_pipeline()
