"""
Main entry point for AI-Optimized Survey Clustering Workflow.

Orchestrates all 5 phases:
  Phase 0: Preprocessing (feature engineering, dimensionality reduction)
  Phase 1: K Selection (multi-condition model selection)
  Phase 2: Stability Type A (co-clustering analysis)
  Phase 3: Stability Type B (held-out assignment consistency)
  Phase 4: Feature Importance (discriminant analysis)
  Phase 5: Downstream Validation (response rate prediction)

Usage:
    python run_survey_clustering_pipeline.py
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from datetime import datetime

from src.preprocessing.survey_preprocessing_ml import load_and_preprocess_surveys
from src.clustering.pipeline import ClusteringPipeline


# =====================================
# FEATURE SELECTION CONFIGURATION
# =====================================
# Adjust which numerical features to use in clustering
# Simply comment/uncomment or remove features from the list below
SELECTED_NUMERICAL_FEATURES = [
    'dropout_rate',
    'subscribed_count',
    'unsubscribed_count',
    'amount_of_invites',
    'response_rate',
    'launchdate_year',
    'launchdate_month'
]

# Set to False to use the default features from config
USE_CUSTOM_FEATURES = True


# =====================================
# CLUSTERING CONFIGURATION
# =====================================
# K Selection Metric: which metric to use for selecting optimal K
# Options: 'bic', 'aic', 'silhouette', 'davies_bouldin'
# - 'bic': Bayesian Information Criterion (higher is better)
# - 'aic': Akaike Information Criterion (higher is better)
# - 'silhouette': Silhouette Score (higher is better)
# - 'davies_bouldin': Davies-Bouldin Index (lower is better)
K_SELECTION_METRIC = 'bic'

# Stability Tolerance: if stability scores across conditions are within this range,
# use the tiebreaker metric to select the winning condition
# Example: 0.02 means if all stability scores are within 2% of each other, use tiebreaker
STABILITY_TOLERANCE = 0.03

# Tiebreaker Metric: which metric to use when stability scores are too close
# Options: 'bic', 'aic', 'silhouette', 'davies_bouldin'
TIEBREAKER_METRIC = 'bic'

# Whether to generate visualizations
GENERATE_VISUALIZATIONS = True

# Whether to save the final model
SAVE_FINAL_MODEL = True


def print_configuration():
    """Print current configuration settings."""
    print("\n" + "─" * 60)
    print("CONFIGURATION")
    print("─" * 60)
    
    print("\nFeature Selection:")
    if USE_CUSTOM_FEATURES:
        print(f"  Mode: Custom features ({len(SELECTED_NUMERICAL_FEATURES)} selected)")
        for feat in SELECTED_NUMERICAL_FEATURES:
            print(f"    - {feat}")
    else:
        print("  Mode: Default features from config")
    
    print("\nClustering Settings:")
    print(f"  K Selection Metric: {K_SELECTION_METRIC}")
    print(f"  Stability Tolerance: {STABILITY_TOLERANCE}")
    print(f"  Tiebreaker Metric: {TIEBREAKER_METRIC}")
    print(f"  Generate Visualizations: {GENERATE_VISUALIZATIONS}")
    print(f"  Save Final Model: {SAVE_FINAL_MODEL}")
    print("─" * 60)


def run_pipeline():
    """Run complete survey clustering pipeline."""
    
    start_time = datetime.now()
    print("\n" + "=" * 80)
    print(" " * 20 + "AI-OPTIMIZED SURVEY CLUSTERING PIPELINE")
    print(" " * 25 + f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    # Print configuration
    print_configuration()

    try:
        # ===== PHASE 0: PREPROCESSING =====
        print("\n" + "═" * 80)
        print("PHASE 0: PREPROCESSING")
        print("═" * 80)
        
        # Prepare features for preprocessing
        features_to_use = SELECTED_NUMERICAL_FEATURES if USE_CUSTOM_FEATURES else None
        
        print("\nLoading and preprocessing surveys...")
        conditions, surveys = load_and_preprocess_surveys(fit=True, numerical_features=features_to_use)
        
        print(f"\n✓ Preprocessing complete:")
        print(f"  Total surveys: {len(surveys)}")
        print(f"  Conditions generated: {len(conditions)}")
        for cond_name, cond_data in conditions.items():
            print(f"    {cond_name}: {cond_data['X'].shape}")

        # ===== PHASES 1-5: CLUSTERING PIPELINE =====
        pipeline = ClusteringPipeline(
            entity_type='survey',
            k_selection_metric=K_SELECTION_METRIC,
            stability_tolerance=STABILITY_TOLERANCE,
            tiebreaker_metric=TIEBREAKER_METRIC
        )
        pipeline.run_full_pipeline(conditions, surveys, visualize=GENERATE_VISUALIZATIONS)

        # ===== SAVE MODEL =====
        if SAVE_FINAL_MODEL:
            print("\n" + "─" * 60)
            print("SAVING MODEL")
            print("─" * 60)
            pipeline.save_final_model()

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
                'custom_features': SELECTED_NUMERICAL_FEATURES if USE_CUSTOM_FEATURES else None
            }
        }

    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    results = run_pipeline()