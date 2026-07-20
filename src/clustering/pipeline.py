"""
Phases 1-5: Generic Clustering Pipeline with Configurable Optimization
Complete 5-phase AI-optimized clustering workflow with hybrid condition selection.
Works for both surveys and users.
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_validate

from config.settings import (
    ML_K_RANGE,
    ML_STABILITY_ITERATIONS,
    ML_HOLDOUT_FRACTION,
    ML_CONSISTENCY_THRESHOLD_GOOD,
    ML_CONSISTENCY_THRESHOLD_CAUTION,
    ML_CV_FOLDS,
    PROCESSED_DATA_DIR,
    PLOTS_DIR,
    SURVEY_NUMERICAL_FEATURES,
    USER_NUMERICAL_FEATURES,
    SURVEYS_CLUSTERED,
    PANEL_CLUSTERED,
    SURVEY_CLUSTERING_METRICS,
    USER_CLUSTERING_METRICS,
)


class ClusteringPipeline:
    """5-phase clustering pipeline with configurable K selection and hybrid condition selection."""

    # Condition descriptions for plot titles
    CONDITION_DESCRIPTIONS = {
        # Original keys
        'numerical_only': {
            'short': 'Numerical Only',
            'full': 'Numerical features only (baseline)',
        },
        'numerical_categorical': {
            'short': 'Numerical + Categorical',
            'full': 'Numerical + Categorical (PCA)',
        },
        'numerical_title': {
            'short': 'Numerical + Title',
            'full': 'Numerical + Title embeddings (PCA)',
        },
        'numerical_description': {
            'short': 'Numerical + Description',
            'full': 'Numerical + Description embeddings (PCA)',
        },
        'numerical_title_description': {
            'short': 'Numerical + Title + Description',
            'full': 'Numerical + Title (PCA) + Description (PCA)',
        },
        'all_features': {
            'short': 'All Features',
            'full': 'All features (Numerical + Categorical + Title + Description)',
        },
        'all_features_pca': {
            'short': 'All Features (Noise Reduced)',
            'full': 'All features with noise reduction (PCA @ 0.95 variance)',
        },
        # Alternative keys (numbered conditions)
        'condition_1': {
            'short': 'Numerical Only',
            'full': 'Numerical features only (baseline)',
        },
        'condition_2': {
            'short': 'Numerical + Title',
            'full': 'Numerical + Title embeddings (PCA)',
        },
        'condition_3': {
            'short': 'Numerical + Description',
            'full': 'Numerical + Description embeddings (PCA)',
        },
        'condition_4': {
            'short': 'Numerical + Title + Description',
            'full': 'Numerical + Title (PCA) + Description (PCA)',
        },
        'condition_5': {
            'short': 'All Features (Noise Reduced)',
            'full': 'All features with noise reduction (PCA @ 0.95 variance)',
        },
    }

    # Metric configuration: direction and display properties
    METRIC_CONFIG = {
        'bic': {
            'direction': 'maximize',
            'label': 'BIC',
            'better': 'Higher is Better',
            'find_optimal': 'idxmax'
        },
        'aic': {
            'direction': 'maximize',
            'label': 'AIC',
            'better': 'Higher is Better',
            'find_optimal': 'idxmax'
        },
        'silhouette': {
            'direction': 'maximize',
            'label': 'Silhouette Score',
            'better': 'Higher is Better',
            'find_optimal': 'idxmax'
        },
        'davies_bouldin': {
            'direction': 'minimize',
            'label': 'Davies-Bouldin Index',
            'better': 'Lower is Better',
            'find_optimal': 'idxmin'
        }
    }

    def __init__(
        self,
        entity_type: str,
        k_range=ML_K_RANGE,
        stability_iterations=ML_STABILITY_ITERATIONS,
        holdout_fraction=ML_HOLDOUT_FRACTION,
        k_selection_metric='bic',
        stability_tolerance=0.02,
        tiebreaker_metric='bic',
        sample_size: Optional[int] = None,
        downstream_target: Optional[str] = None,
    ):
        """
        Initialize clustering pipeline.

        Args:
            entity_type: Type of entities to cluster ('survey' or 'user')
            k_range: Range of K values to test
            stability_iterations: Number of bootstrap iterations
            holdout_fraction: Fraction of data to hold out
            k_selection_metric: Metric for K selection ('bic', 'silhouette', 'davies_bouldin', 'aic')
            stability_tolerance: If stability scores are within this range, use tiebreaker
            tiebreaker_metric: Metric to use when stability scores are similar ('bic', 'aic', 'silhouette', 'davies_bouldin')
            downstream_target: Target column for downstream validation (e.g., 'response_rate' for surveys)
        """
        self.entity_type = entity_type.lower()
        if self.entity_type not in ['survey', 'user']:
            raise ValueError("entity_type must be 'survey' or 'user'")

        # Configure entity-specific settings
        if self.entity_type == 'survey':
            self.numerical_features = SURVEY_NUMERICAL_FEATURES
            self.clustered_output_path = SURVEYS_CLUSTERED
            self.metrics_output_path = SURVEY_CLUSTERING_METRICS
            self.plots_subdir = "survey_clustering"
            self.entity_name = "Survey"
            self.entity_name_plural = "Surveys"
            if downstream_target is None:
                downstream_target = 'response_rate'
        else:  # user
            self.numerical_features = USER_NUMERICAL_FEATURES
            self.clustered_output_path = PANEL_CLUSTERED
            self.metrics_output_path = USER_CLUSTERING_METRICS
            self.plots_subdir = "user_clustering"
            self.entity_name = "User"
            self.entity_name_plural = "Users"
            if downstream_target is None:
                downstream_target = 'response_rate'  # or another suitable target

        self.downstream_target = downstream_target

        self.k_range = k_range
        self.stability_iterations = stability_iterations
        self.holdout_fraction = holdout_fraction
        self.k_selection_metric = k_selection_metric.lower()
        self.stability_tolerance = stability_tolerance
        self.tiebreaker_metric = tiebreaker_metric.lower()
        self.sample_size = sample_size

        # Validate metrics
        valid_metrics = list(self.METRIC_CONFIG.keys())
        if self.k_selection_metric not in valid_metrics:
            raise ValueError(f"k_selection_metric must be one of {valid_metrics}, got '{self.k_selection_metric}'")
        if self.tiebreaker_metric not in valid_metrics:
            raise ValueError(f"tiebreaker_metric must be one of {valid_metrics}, got '{self.tiebreaker_metric}'")

        # Results storage
        self.k_results = {}
        self.stability_a_results = {}
        self.stability_b_results = {}
        self.feature_importance = {}
        self.downstream_validation = {}

        # Final selections
        self.winning_condition = None
        self.winning_k = None
        self.winning_gmm = None
        self.selection_reason = None

    def _get_condition_description(self, cond_name: str, style: str = 'full') -> str:
        """
        Get human-readable description for a condition.

        Args:
            cond_name: Condition key name
            style: 'short' or 'full'

        Returns:
            Description string
        """
        # Direct lookup
        if cond_name in self.CONDITION_DESCRIPTIONS:
            return self.CONDITION_DESCRIPTIONS[cond_name][style]

        # Try lowercase
        cond_lower = cond_name.lower()
        if cond_lower in self.CONDITION_DESCRIPTIONS:
            return self.CONDITION_DESCRIPTIONS[cond_lower][style]

        # Try partial match (e.g., 'cond_1' matches 'condition_1')
        for key in self.CONDITION_DESCRIPTIONS:
            if key in cond_name or cond_name in key:
                return self.CONDITION_DESCRIPTIONS[key][style]

        # Fallback: format the raw name nicely
        formatted = cond_name.replace('_', ' ').replace('-', ' ').title()
        return formatted

    def _find_optimal_k(self, metrics_df: pd.DataFrame, metric: str) -> Tuple[int, float]:
        """
        Find optimal K based on metric and its direction.

        Args:
            metrics_df: DataFrame with metrics for each K
            metric: Metric name to optimize

        Returns:
            Tuple of (optimal_k, optimal_value)
        """
        config = self.METRIC_CONFIG[metric]

        if config['direction'] == 'maximize':
            optimal_idx = metrics_df[metric].idxmax()
        else:  # minimize
            optimal_idx = metrics_df[metric].idxmin()

        optimal_k = int(metrics_df.loc[optimal_idx, 'k'])
        optimal_value = metrics_df.loc[optimal_idx, metric]

        return optimal_k, optimal_value

    def _compare_metric_values(self, values: Dict[str, float], metric: str) -> str:
        """
        Find the best condition based on metric direction.

        Args:
            values: Dict mapping condition names to metric values
            metric: Metric name

        Returns:
            Name of the best condition
        """
        config = self.METRIC_CONFIG[metric]

        if config['direction'] == 'maximize':
            return max(values.keys(), key=lambda x: values[x])
        else:  # minimize
            return min(values.keys(), key=lambda x: values[x])

    def _select_winning_condition(self) -> str:
        """
        Select winning condition using stability with tiebreaker logic.

        Logic:
        1. Find the best stability score
        2. Find all conditions within tolerance of the best
        3. If multiple candidates → use tiebreaker among them
        4. If single candidate → that's the winner

        Returns:
            Name of the winning condition
        """
        conditions = list(self.stability_a_results.keys())

        # Gather stability scores
        stability_scores = {
            cond: self.stability_a_results[cond]['stability_score']
            for cond in conditions
        }

        # Gather tiebreaker metric values (at optimal K for each condition)
        tiebreaker_values = {}
        for cond in conditions:
            optimal_k = self.k_results[cond]['optimal_k']
            metrics_df = self.k_results[cond]['metrics']
            tiebreaker_values[cond] = metrics_df.loc[
                metrics_df['k'] == optimal_k,
                self.tiebreaker_metric
            ].values[0]

        # Sort conditions by stability (descending)
        sorted_conditions = sorted(conditions, key=lambda x: stability_scores[x], reverse=True)

        # Find the best stability score
        best_stability = stability_scores[sorted_conditions[0]]

        # Find all conditions within tolerance of the best
        candidates_within_tolerance = [
            cond for cond in sorted_conditions
            if best_stability - stability_scores[cond] <= self.stability_tolerance
        ]

        # Print analysis
        tiebreaker_label = self.METRIC_CONFIG[self.tiebreaker_metric]['label']
        print(f"\n  Condition Selection Analysis:")
        print(f"  {'Condition':<30} {'Stability':>10} {tiebreaker_label:>15} {'Optimal K':>10} {'Status':>12}")
        print(f"  {'-'*30} {'-'*10} {'-'*15} {'-'*10} {'-'*12}")

        for cond in sorted_conditions:
            status = "CANDIDATE" if cond in candidates_within_tolerance else ""
            print(f"  {cond:<30} {stability_scores[cond]:>10.4f} "
                f"{tiebreaker_values[cond]:>15.2f} {self.k_results[cond]['optimal_k']:>10} {status:>12}")

        print(f"\n  Best stability: {best_stability:.4f}")
        print(f"  Tolerance: {self.stability_tolerance}")
        print(f"  Candidates within tolerance: {len(candidates_within_tolerance)}")

        # Decision logic
        if len(candidates_within_tolerance) > 1:
            # Multiple conditions within tolerance → use tiebreaker among them
            print(f"  → {len(candidates_within_tolerance)} candidates within tolerance, using {tiebreaker_label} as tiebreaker")

            # Filter tiebreaker values to only candidates
            candidate_tiebreaker = {c: tiebreaker_values[c] for c in candidates_within_tolerance}
            winning_condition = self._compare_metric_values(candidate_tiebreaker, self.tiebreaker_metric)
            self.selection_reason = f"tiebreaker ({tiebreaker_label})"
        else:
            # Single clear winner
            print(f"  → Single best candidate, selecting by stability")
            winning_condition = sorted_conditions[0]
            self.selection_reason = "stability"

        return winning_condition

    def run_full_pipeline(self, conditions: Dict, data: pd.DataFrame, visualize: bool = True):
        """
        Execute all 5 phases.

        Args:
            conditions: Dict of condition matrices
            data: DataFrame of entities to cluster
            visualize: Whether to generate visualizations
        """
        metric_label = self.METRIC_CONFIG[self.k_selection_metric]['label']

        print("\n" + "="*80)
        print(f"PHASE 1: K SELECTION ({metric_label} Optimization) - {self.entity_name_plural}")
        print("="*80)
        self.phase_1_k_selection(conditions)

        print("\n" + "="*80)
        print("PHASE 2: STABILITY TYPE A (Co-clustering)")
        print("="*80)
        self.phase_2_stability_coclustering(conditions)

        print("\n" + "="*80)
        print("PHASE 3: STABILITY TYPE B (Held-Out Consistency)")
        print("="*80)
        self.phase_3_stability_heldout(conditions)

        print("\n" + "="*80)
        print("PHASE 4: FEATURE IMPORTANCE (Discriminant Analysis)")
        print("="*80)
        self.phase_4_feature_importance(conditions, data)

        print("\n" + "="*80)
        print("PHASE 5: DOWNSTREAM VALIDATION (Target Prediction)")
        print("="*80)
        self.phase_5_downstream_validation(data, conditions)

        if visualize:
            self._generate_all_visualizations()

    def phase_1_k_selection(self, conditions: Dict):
        """
        Phase 1: Find optimal K per condition using configured metric.

        Args:
            conditions: Dict of condition matrices
        """
        metric_config = self.METRIC_CONFIG[self.k_selection_metric]

        for cond_name, cond_data in conditions.items():
            X_full = cond_data['X']
            n_samples = X_full.shape[0]

            # Optionally subsample for speed (useful for large datasets)
            if self.sample_size is not None and self.sample_size < n_samples:
                subsample_idx = np.random.choice(n_samples, size=self.sample_size, replace=False)
                X = X_full[subsample_idx]
                print(f"  Using random subsample of {self.sample_size}/{n_samples} rows for K selection")
            else:
                X = X_full

            metrics_list = []

            print(f"\n  Condition: {cond_name}")

            for k in self.k_range:
                gmm = GaussianMixture(
                    n_components=k,
                    covariance_type='diag',
                    max_iter=300,
                    n_init=10,
                )
                labels = gmm.fit_predict(X)

                # Compute all metrics
                silhouette = silhouette_score(X, labels)
                davies_bouldin = davies_bouldin_score(X, labels)
                bic = gmm.bic(X)
                aic = gmm.aic(X)

                metrics_list.append({
                    'k': k,
                    'silhouette': silhouette,
                    'davies_bouldin': davies_bouldin,
                    'bic': bic,
                    'aic': aic
                })

                print(f"    K={k:2d}: Silhouette={silhouette:.4f}, "
                      f"DBI={davies_bouldin:.4f}, BIC={bic:.1f}, AIC={aic:.1f}")

            metrics_df = pd.DataFrame(metrics_list)

            # Find optimal K using configured metric
            optimal_k, optimal_value = self._find_optimal_k(metrics_df, self.k_selection_metric)

            self.k_results[cond_name] = {
                'metrics': metrics_df,
                'optimal_k': optimal_k,
                'selection_metric': self.k_selection_metric,
                'optimal_metric_value': optimal_value,
                'metric_direction': metric_config['direction']
            }

            direction_label = metric_config['better']
            print(f"  → OPTIMAL K = {optimal_k} ({metric_config['label']}={optimal_value:.4f}, {direction_label})")

        # Save Phase 1 results
        self._save_phase1_results()

    def phase_2_stability_coclustering(self, conditions: Dict):
        """
        Phase 2: Bootstrap stability analysis via co-clustering.

        Args:
            conditions: Dict of condition matrices
        """
        for cond_name, cond_data in conditions.items():
            X = cond_data['X']
            optimal_k = self.k_results[cond_name]['optimal_k']
            n_samples = X.shape[0]

            print(f"\n  {cond_name} (K={optimal_k}): Computing co-clustering matrix...")

            # For large datasets, subsample for stability analysis
            if n_samples > 10000:
                subsample_size = min(10000, n_samples)
                subsample_idx = np.random.choice(n_samples, size=subsample_size, replace=False)
                X_stability = X[subsample_idx]
                print(f"    Using subsample of {subsample_size}/{n_samples} rows for stability analysis")
            else:
                X_stability = X

            co_cluster_matrix = np.zeros((X_stability.shape[0], X_stability.shape[0]))
            bic_values = []

            for iteration in range(self.stability_iterations):
                # Bootstrap sample with hold-out
                hold_out_size = int(X_stability.shape[0] * self.holdout_fraction)
                indices = np.random.choice(X_stability.shape[0], size=X_stability.shape[0] - hold_out_size, replace=False)
                X_sampled = X_stability[indices]

                # Fit GMM on sample
                gmm = GaussianMixture(
                    n_components=optimal_k,
                    covariance_type='diag',
                    max_iter=300,
                    n_init=10,
                    random_state=42 + iteration
                )
                labels = gmm.fit_predict(X_stability)  # Predict on full dataset

                # Update co-clustering matrix
                for i in range(X_stability.shape[0]):
                    for j in range(i, X_stability.shape[0]):
                        if labels[i] == labels[j]:
                            co_cluster_matrix[i, j] += 1
                            co_cluster_matrix[j, i] += 1

                bic_values.append(gmm.bic(X_stability))

                if (iteration + 1) % 10 == 0:
                    print(f"    Iteration {iteration + 1}/{self.stability_iterations}")

            co_cluster_matrix /= self.stability_iterations

            # Stability score: mean of max(p, 1-p)
            stability_score = np.mean([
                max(co_cluster_matrix[i, j], 1 - co_cluster_matrix[i, j])
                for i in range(X_stability.shape[0])
                for j in range(i + 1, X_stability.shape[0])
            ])

            self.stability_a_results[cond_name] = {
                'co_cluster_matrix': co_cluster_matrix,
                'stability_score': stability_score,
                'bic_values': bic_values
            }

            print(f"  {cond_name}: Stability Score = {stability_score:.4f}")

        # Use hybrid selection logic
        self.winning_condition = self._select_winning_condition()
        self.winning_k = self.k_results[self.winning_condition]['optimal_k']

        winning_stability = self.stability_a_results[self.winning_condition]['stability_score']
        winning_metrics = self.k_results[self.winning_condition]['metrics']
        winning_tiebreaker = winning_metrics.loc[
            winning_metrics['k'] == self.winning_k,
            self.tiebreaker_metric
        ].values[0]

        print(f"\n  {'='*60}")
        print(f"  WINNING CONDITION: {self.winning_condition}")
        print(f"    Optimal K = {self.winning_k}")
        print(f"    Stability = {winning_stability:.4f}")
        print(f"    {self.METRIC_CONFIG[self.tiebreaker_metric]['label']} = {winning_tiebreaker:.2f}")
        print(f"    Selected by: {self.selection_reason}")
        print(f"  {'='*60}")

        # Save Phase 2 results
        self._save_phase2_results()

    def phase_3_stability_heldout(self, conditions: Dict):
        """
        Phase 3: Per-entity consistency via held-out iterations.

        Args:
            conditions: Dict of condition matrices
        """
        X = conditions[self.winning_condition]['X']
        n_samples = X.shape[0]

        print(f"\n  Computing per-{self.entity_name.lower()} consistency ({self.stability_iterations} iterations)...")

        all_assignments = np.zeros((n_samples, self.stability_iterations))

        for iteration in range(self.stability_iterations):
            # Bootstrap sample
            hold_out_size = int(n_samples * self.holdout_fraction)
            indices = np.random.choice(n_samples, size=n_samples - hold_out_size, replace=False)
            X_sampled = X[indices]

            # Fit and predict
            gmm = GaussianMixture(
                n_components=self.winning_k,
                covariance_type='diag',
                max_iter=300,
                n_init=10,
                random_state=42 + iteration
            )
            labels = gmm.fit_predict(X)
            all_assignments[:, iteration] = labels

            if (iteration + 1) % 50 == 0:
                print(f"    Iteration {iteration + 1}/{self.stability_iterations}")

        # Compute per-entity consistency
        consistency_scores = []
        confidence_levels = []

        for i in range(n_samples):
            mode_cluster = np.bincount(all_assignments[i].astype(int)).argmax()
            consistency = np.sum(all_assignments[i] == mode_cluster) / self.stability_iterations
            consistency_scores.append(consistency)

            if consistency >= ML_CONSISTENCY_THRESHOLD_GOOD:
                confidence_levels.append('HIGH')
            elif consistency >= ML_CONSISTENCY_THRESHOLD_CAUTION:
                confidence_levels.append('CAUTION')
            else:
                confidence_levels.append('LOW')

        consistency_df = pd.DataFrame({
            f'{self.entity_type}_id': range(n_samples),
            'consistency_score': consistency_scores,
            'confidence_level': confidence_levels
        })

        mean_consistency = np.mean(consistency_scores)

        self.stability_b_results = {
            'consistency_scores': consistency_df,
            'mean_consistency': mean_consistency,
            'high_confidence': sum(1 for c in confidence_levels if c == 'HIGH'),
            'caution': sum(1 for c in confidence_levels if c == 'CAUTION'),
            'low_confidence': sum(1 for c in confidence_levels if c == 'LOW')
        }

        print(f"\n  Mean Consistency: {mean_consistency:.4f}")
        print(f"  HIGH: {self.stability_b_results['high_confidence']}, "
              f"CAUTION: {self.stability_b_results['caution']}, "
              f"LOW: {self.stability_b_results['low_confidence']}")

        # Decision guidance
        if mean_consistency >= ML_CONSISTENCY_THRESHOLD_GOOD:
            print(f"  → Excellent consistency, proceed with confidence")
        elif mean_consistency >= ML_CONSISTENCY_THRESHOLD_CAUTION:
            print(f"  → Acceptable consistency, proceed with caution")
        else:
            print(f"  → Low consistency, consider revising K or features")

        # Save Phase 3 results
        self._save_phase3_results()

    def phase_4_feature_importance(self, conditions: Dict, data: pd.DataFrame):
        """
        Phase 4: Feature importance via discriminant analysis.

        Args:
            conditions: Dict of condition matrices
            data: DataFrame of entities
        """
        X = conditions[self.winning_condition]['X']
        columns = conditions[self.winning_condition]['columns']

        print(f"\n  Fitting final GMM (K={self.winning_k}) on {self.winning_condition}...")

        # Fit final GMM
        gmm = GaussianMixture(
            n_components=self.winning_k,
            covariance_type='diag',
            max_iter=300,
            n_init=50,
            random_state=42
        )
        labels = gmm.fit_predict(X)
        self.winning_gmm = gmm

        # Compute discriminant scores
        centroids = gmm.means_
        overall_mean = X.mean(axis=0)

        between_var = np.zeros(X.shape[1])
        within_var = np.zeros(X.shape[1])

        for k in range(self.winning_k):
            cluster_mask = labels == k
            n_k = cluster_mask.sum()

            # Between-cluster variance
            between_var += n_k * (centroids[k] - overall_mean) ** 2

        between_var /= (self.winning_k - 1)

        for i in range(X.shape[1]):
            for k in range(self.winning_k):
                cluster_mask = labels == k
                within_var[i] += np.sum((X[cluster_mask, i] - centroids[k, i]) ** 2)

        within_var /= (X.shape[0] - self.winning_k)

        # Discriminant scores
        discriminant_scores = between_var / (within_var + 1e-6)

        feature_importance_df = pd.DataFrame({
            'feature': columns,
            'discriminant_score': discriminant_scores,
            'between_var': between_var,
            'within_var': within_var
        }).sort_values('discriminant_score', ascending=False)

        # Block importance
        blocks = conditions[self.winning_condition]['blocks']
        block_importance = {}
        total_score = feature_importance_df['discriminant_score'].sum()

        for block_name, indices in blocks.items():
            # Handle both integer indices and string feature names
            if all(isinstance(idx, (int, np.integer)) for idx in indices):
                block_features = [columns[i] for i in indices]
            else:
                block_features = indices

            block_score = feature_importance_df[
                feature_importance_df['feature'].isin(block_features)
            ]['discriminant_score'].sum()
            block_importance[block_name] = block_score / total_score * 100

        self.feature_importance = {
            'feature_scores': feature_importance_df,
            'block_importance': block_importance,
            'centroids': centroids,
            'labels': labels
        }

        print(f"\n  Top 5 features:")
        for idx, row in feature_importance_df.head(5).iterrows():
            print(f"    {row['feature']}: {row['discriminant_score']:.4f}")

        print(f"\n  Block importance:")
        for block, pct in sorted(block_importance.items(), key=lambda x: x[1], reverse=True):
            print(f"    {block}: {pct:.1f}%")

        # Save Phase 4 results
        self._save_phase4_results()

    def phase_5_downstream_validation(self, data: pd.DataFrame, conditions: Dict):
        """
        Phase 5: Validate clustering via downstream task (target prediction).

        Args:
            data: DataFrame of entities
            conditions: Dict of condition matrices
        """
        # Select available numerical features for prediction
        available_features = [
            f for f in self.numerical_features
            if f in data.columns and f != self.downstream_target
        ]

        if self.downstream_target not in data.columns:
            print(f"  WARNING: '{self.downstream_target}' not found in data. Skipping Phase 5.")
            self.downstream_validation = {}
            return

        if not available_features:
            print("  WARNING: No numerical features available. Using all numeric columns.")
            available_features = data.select_dtypes(include=[np.number]).columns.tolist()
            available_features = [f for f in available_features if f != self.downstream_target]

        # Prepare data
        X_original = data[available_features].copy()
        y_target = data[self.downstream_target].copy()

        # Convert to numeric
        X_original = X_original.apply(pd.to_numeric, errors='coerce')
        y_target = pd.to_numeric(y_target, errors='coerce')

        # Remove rows with NaN values
        valid_mask = (~X_original.isna().any(axis=1)) & (~y_target.isna())
        X_original = X_original[valid_mask].values.astype(np.float64)
        y_target = y_target[valid_mask].values.astype(np.float64)

        if len(X_original) == 0:
            print("  WARNING: No valid samples after removing NaN. Skipping Phase 5.")
            self.downstream_validation = {}
            return

        print(f"\n  Using {len(X_original)} valid samples with {X_original.shape[1]} features")

        # Cluster assignments
        X_winning = conditions[self.winning_condition]['X']
        X_winning = X_winning[valid_mask]

        cluster_labels = self.winning_gmm.predict(X_winning)
        cluster_onehot = np.eye(self.winning_k)[cluster_labels]

        print(f"  Running {ML_CV_FOLDS}-fold cross-validation...")

        # Baseline model: original features only
        baseline_model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42)
        baseline_cv = cross_validate(
            baseline_model, X_original, y_target,
            cv=ML_CV_FOLDS,
            scoring=['neg_mean_squared_error', 'r2', 'neg_mean_absolute_error'],
            return_train_score=False
        )

        baseline_rmse = np.sqrt(-baseline_cv['test_neg_mean_squared_error'])
        baseline_r2 = baseline_cv['test_r2']
        baseline_mae = -baseline_cv['test_neg_mean_absolute_error']

        # Cluster model: original + cluster features
        X_cluster = np.hstack([X_original, cluster_onehot])
        cluster_model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42)
        cluster_cv = cross_validate(
            cluster_model, X_cluster, y_target,
            cv=ML_CV_FOLDS,
            scoring=['neg_mean_squared_error', 'r2', 'neg_mean_absolute_error'],
            return_train_score=False
        )

        cluster_rmse = np.sqrt(-cluster_cv['test_neg_mean_squared_error'])
        cluster_r2 = cluster_cv['test_r2']
        cluster_mae = -cluster_cv['test_neg_mean_absolute_error']

        # Improvements
        rmse_improvement = (baseline_rmse.mean() - cluster_rmse.mean()) / baseline_rmse.mean() * 100
        r2_improvement = cluster_r2.mean() - baseline_r2.mean()
        mae_improvement = (baseline_mae.mean() - cluster_mae.mean()) / baseline_mae.mean() * 100

        self.downstream_validation = {
            'baseline': {
                'rmse_mean': baseline_rmse.mean(),
                'rmse_std': baseline_rmse.std(),
                'r2_mean': baseline_r2.mean(),
                'r2_std': baseline_r2.std(),
                'mae_mean': baseline_mae.mean(),
                'mae_std': baseline_mae.std()
            },
            'cluster_model': {
                'rmse_mean': cluster_rmse.mean(),
                'rmse_std': cluster_rmse.std(),
                'r2_mean': cluster_r2.mean(),
                'r2_std': cluster_r2.std(),
                'mae_mean': cluster_mae.mean(),
                'mae_std': cluster_mae.std()
            },
            'improvement_rmse_pct': rmse_improvement,
            'improvement_r2': r2_improvement,
            'improvement_mae_pct': mae_improvement
        }

        print(f"\n  Results:")
        print(f"    Baseline R²: {baseline_r2.mean():.4f} ± {baseline_r2.std():.4f}")
        print(f"    Cluster Model R²: {cluster_r2.mean():.4f} ± {cluster_r2.std():.4f}")
        print(f"    R² Improvement: {r2_improvement:+.4f}")
        print(f"    RMSE Improvement: {rmse_improvement:+.1f}%")
        print(f"    MAE Improvement: {mae_improvement:+.1f}%")

        # Save Phase 5 results
        self._save_phase5_results(baseline_rmse, baseline_r2, baseline_mae,
                                  cluster_rmse, cluster_r2, cluster_mae)

    # ==================== VISUALIZATION METHODS ====================

    def _generate_all_visualizations(self):
        """Generate visualizations for all phases."""
        PLOTS_DIR.mkdir(exist_ok=True, parents=True)

        print("\n  Generating visualizations...")

        self._generate_phase1_plots()
        self._generate_phase2_plots()
        self._generate_phase3_plots()
        self._generate_phase4_plots()
        self._generate_phase5_plots()

        print(f"  Visualizations saved to {PLOTS_DIR}")

    def _generate_phase1_plots(self):
        """Generate Phase 1: K Selection plots."""
        PHASE_1_PLOTS_DIR = PLOTS_DIR / self.plots_subdir / "phase_1"
        PHASE_1_PLOTS_DIR.mkdir(exist_ok=True, parents=True)

        # Per-condition plots (keeping this part unchanged)
        for cond_name, results in self.k_results.items():
            metrics_df = results['metrics']
            optimal_k = results['optimal_k']
            selection_metric = results['selection_metric']
            metric_direction = results['metric_direction']

            # Get condition description
            cond_short = self._get_condition_description(cond_name, 'short')
            cond_full = self._get_condition_description(cond_name, 'full')

            # Get metric config
            metric_config = self.METRIC_CONFIG[selection_metric]
            primary_values = metrics_df[selection_metric]
            ylabel_primary = f"{metric_config['label']} ({metric_config['better']})"

            # Create figure
            fig, axes = plt.subplots(2, 2, figsize=(14, 11))

            # Add super title with condition description
            fig.suptitle(
                f"{cond_short}\n{cond_full}",
                fontsize=14,
                fontweight='bold',
                y=0.98
            )

            # Plot 1: Primary metric (selection metric)
            axes[0, 0].plot(metrics_df['k'], primary_values,
                        marker='o', linewidth=2.5, markersize=8, color='#2E86AB')
            axes[0, 0].axvline(optimal_k, color='red', linestyle='--',
                            linewidth=2, label=f'Optimal K={optimal_k}')
            axes[0, 0].fill_between(metrics_df['k'], primary_values,
                                alpha=0.3, color='#2E86AB')
            axes[0, 0].set_xlabel('K (Number of Clusters)', fontsize=11)
            axes[0, 0].set_ylabel(ylabel_primary, fontsize=11)
            axes[0, 0].set_title(f'{metric_config["label"]} (PRIMARY SELECTION METRIC)', fontsize=12, fontweight='bold')
            axes[0, 0].legend(fontsize=10)
            axes[0, 0].grid(True, alpha=0.3)

            # Plot 2: Silhouette Score
            axes[0, 1].plot(metrics_df['k'], metrics_df['silhouette'],
                        marker='s', linewidth=2, markersize=6, color='#A23B72')
            axes[0, 1].axvline(optimal_k, color='red', linestyle='--',
                            linewidth=2, label=f'Optimal K={optimal_k}')
            axes[0, 1].set_xlabel('K (Number of Clusters)', fontsize=11)
            axes[0, 1].set_ylabel('Silhouette Score (Higher is Better)', fontsize=11)
            axes[0, 1].set_title('Silhouette Score', fontsize=12)
            axes[0, 1].legend(fontsize=10)
            axes[0, 1].grid(True, alpha=0.3)

            # Plot 3: BIC vs AIC
            axes[1, 0].plot(metrics_df['k'], metrics_df['bic'],
                        marker='o', linewidth=2, label='BIC', color='#F18F01')
            axes[1, 0].plot(metrics_df['k'], metrics_df['aic'],
                        marker='s', linewidth=2, label='AIC', color='#C73E1D')
            axes[1, 0].axvline(optimal_k, color='red', linestyle='--',
                            linewidth=2, alpha=0.7)
            axes[1, 0].set_xlabel('K (Number of Clusters)', fontsize=11)
            axes[1, 0].set_ylabel('Information Criterion (Higher is Better)', fontsize=11)
            axes[1, 0].set_title('BIC & AIC Comparison', fontsize=12)
            axes[1, 0].legend(fontsize=10)
            axes[1, 0].grid(True, alpha=0.3)

            # Plot 4: Bar chart of primary metric
            colors = ['red' if k == optimal_k else '#2E86AB'
                    for k in metrics_df['k']]
            axes[1, 1].bar(metrics_df['k'], primary_values, color=colors, alpha=0.7)
            axes[1, 1].set_xlabel('K (Number of Clusters)', fontsize=11)
            axes[1, 1].set_ylabel(ylabel_primary, fontsize=11)

            optimal_value = results['optimal_metric_value']
            axes[1, 1].set_title(
                f'Optimal K={optimal_k} ({selection_metric.upper()}={optimal_value:.4f})',
                fontsize=12, fontweight='bold'
            )
            axes[1, 1].grid(True, alpha=0.3, axis='y')

            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.savefig(PHASE_1_PLOTS_DIR / f"{cond_name}_k_selection.png",
                    dpi=150, bbox_inches='tight')
            plt.close()

        # Comparison plot across conditions - FIXED VERSION
        if self.k_results:
            fig, ax = plt.subplots(figsize=(14, 8))

            metric_config = self.METRIC_CONFIG[self.k_selection_metric]

            fig.suptitle(
                f"Phase 1: Optimal K Comparison Across All Conditions\n"
                f"Selection Metric: {metric_config['label']} ({metric_config['better']})",
                fontsize=14,
                fontweight='bold',
                y=0.98
            )

            conditions = list(self.k_results.keys())
            optimal_ks = [self.k_results[c]['optimal_k'] for c in conditions]
            metric_values = [self.k_results[c]['optimal_metric_value'] for c in conditions]

            # Use descriptions for x-axis labels
            x_labels = [self._get_condition_description(c, 'short') for c in conditions]

            bars = ax.bar(range(len(conditions)), optimal_ks, alpha=0.7, color='#2E86AB',
                        edgecolor='black', linewidth=1.5)

            # Fixed text placement - place text relative to bar height, not metric value
            for i, (bar, k, score) in enumerate(zip(bars, optimal_ks, metric_values)):
                bar_height = bar.get_height()  # This is the K value (always positive)

                # Format the score to handle large negative numbers
                if abs(score) >= 1000:
                    score_text = f'{score:.0f}'  # No decimals for large numbers
                else:
                    score_text = f'{score:.2f}'

                # Place text ABOVE the bar (which represents K, not the metric)
                # Use bar_height for positioning, not score
                y_position = bar_height + (max(optimal_ks) * 0.02)  # 2% above the bar

                ax.text(bar.get_x() + bar.get_width()/2.,
                    y_position,
                    f'K={int(k)}\n{self.k_selection_metric.upper()}={score_text}',
                    ha='center',
                    va='bottom',
                    fontsize=9,
                    fontweight='bold')

            ax.set_xticks(range(len(conditions)))
            ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=10)
            ax.set_ylabel('Optimal K (Number of Clusters)', fontsize=12)

            # Set y-limits based on K values (which are positive), not metric values
            max_k = max(optimal_ks)
            min_k = min(optimal_ks)
            y_range = max_k - min_k
            ax.set_ylim([max(0, min_k - y_range * 0.1), max_k * 1.4])  # Extra space at top for labels

            ax.grid(True, alpha=0.3, axis='y')

            # Add condition legend with full descriptions
            legend_text = "Conditions:\n"
            for i, cond in enumerate(conditions, 1):
                cond_full = self._get_condition_description(cond, 'full')
                legend_text += f"{i}. {cond_full}\n"

            # Position legend box to avoid overlap with bars
            ax.text(0.02, 0.98, legend_text.strip(), transform=ax.transAxes,
                fontsize=8, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            plt.tight_layout(rect=[0, 0, 1, 0.93])
            plt.savefig(PHASE_1_PLOTS_DIR / "optimal_k_comparison.png", dpi=150, bbox_inches='tight')
            plt.close()

    def _generate_phase2_plots(self):
        """Generate Phase 2: Stability plots."""
        PHASE_2_PLOTS_DIR = PLOTS_DIR / self.plots_subdir / "phase_2"
        PHASE_2_PLOTS_DIR.mkdir(exist_ok=True, parents=True)

        if not self.stability_a_results:
            return

        conditions = list(self.stability_a_results.keys())
        stability_scores = [self.stability_a_results[c]['stability_score'] for c in conditions]

        # Get tiebreaker values
        tiebreaker_values = []
        for cond in conditions:
            optimal_k = self.k_results[cond]['optimal_k']
            metrics_df = self.k_results[cond]['metrics']
            val = metrics_df.loc[metrics_df['k'] == optimal_k, self.tiebreaker_metric].values[0]
            tiebreaker_values.append(val)

        # Use descriptions for labels
        short_labels = [self._get_condition_description(c, 'short') for c in conditions]
        tiebreaker_config = self.METRIC_CONFIG[self.tiebreaker_metric]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Plot 1: Stability scores
        colors = ['green' if c == self.winning_condition else '#2E86AB' for c in conditions]
        bars1 = axes[0].barh(short_labels, stability_scores, color=colors, alpha=0.7)
        axes[0].set_xlabel('Stability Score', fontsize=11)
        axes[0].set_title('Stability Scores by Condition', fontsize=12, fontweight='bold')

        # Add tolerance zone from best
        best_stab = max(stability_scores)
        axes[0].axvline(best_stab - self.stability_tolerance,
                    color='red', linestyle='--',
                    label=f'Tolerance threshold ({self.stability_tolerance})')
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.3, axis='x')

        for bar, score in zip(bars1, stability_scores):
            axes[0].text(score, bar.get_y() + bar.get_height()/2., f' {score:.4f}',
                        ha='left', va='center', fontsize=9)

        # Plot 2: Tiebreaker metric
        colors = ['green' if c == self.winning_condition else '#F18F01' for c in conditions]
        bars2 = axes[1].barh(short_labels, tiebreaker_values, color=colors, alpha=0.7)
        axes[1].set_xlabel(f'{tiebreaker_config["label"]}', fontsize=11)
        axes[1].set_title(f'Tiebreaker Metric: {tiebreaker_config["label"]}', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='x')

        for bar, val in zip(bars2, tiebreaker_values):
            axes[1].text(val, bar.get_y() + bar.get_height()/2., f' {val:.2f}',
                        ha='left', va='center', fontsize=9)

        # Get winning condition description for title
        winning_short = self._get_condition_description(self.winning_condition, 'short')
        winning_full = self._get_condition_description(self.winning_condition, 'full')

        fig.suptitle(
            f"Phase 2: Condition Selection\n"
            f"Winner: {winning_short} — {winning_full}\n"
            f"(Selected by: {self.selection_reason})",
            fontsize=13, fontweight='bold', y=1.05
        )

        plt.tight_layout()
        plt.savefig(PHASE_2_PLOTS_DIR / "condition_selection_summary.png",
                dpi=150, bbox_inches='tight')
        plt.close()

    def _generate_phase3_plots(self):
        """Generate Phase 3: Consistency plots."""
        PHASE_3_PLOTS_DIR = PLOTS_DIR / self.plots_subdir / "phase_3"
        PHASE_3_PLOTS_DIR.mkdir(exist_ok=True, parents=True)

        if not self.stability_b_results:
            return

        consistency_df = self.stability_b_results['consistency_scores']

        fig, ax = plt.subplots(figsize=(10, 6))

        # Histogram with color coding
        scores = consistency_df['consistency_score'].values
        colors = ['red' if s < ML_CONSISTENCY_THRESHOLD_CAUTION
                 else 'orange' if s < ML_CONSISTENCY_THRESHOLD_GOOD
                 else 'green' for s in scores]

        ax.hist(scores, bins=20, alpha=0.7, color='#2E86AB', edgecolor='black')
        ax.axvline(ML_CONSISTENCY_THRESHOLD_GOOD, color='green', linestyle='--',
                  linewidth=2, label=f'Good threshold ({ML_CONSISTENCY_THRESHOLD_GOOD})')
        ax.axvline(ML_CONSISTENCY_THRESHOLD_CAUTION, color='orange', linestyle='--',
                  linewidth=2, label=f'Caution threshold ({ML_CONSISTENCY_THRESHOLD_CAUTION})')
        ax.axvline(self.stability_b_results['mean_consistency'], color='red', linestyle='-',
                  linewidth=2, label=f'Mean ({self.stability_b_results["mean_consistency"]:.3f})')

        ax.set_xlabel('Consistency Score', fontsize=11)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_title(f'Phase 3: Per-{self.entity_name} Assignment Consistency', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(PHASE_3_PLOTS_DIR / "consistency_distribution.png", dpi=150, bbox_inches='tight')
        plt.close()

    def _generate_phase4_plots(self):
        """Generate Phase 4: Feature importance plots."""
        PHASE_4_PLOTS_DIR = PLOTS_DIR / self.plots_subdir / "phase_4"
        PHASE_4_PLOTS_DIR.mkdir(exist_ok=True, parents=True)

        if not self.feature_importance:
            return

        # Feature importance bar chart
        fig, ax = plt.subplots(figsize=(11, 8))
        top_features = self.feature_importance['feature_scores'].head(15)

        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(top_features)))

        bars = ax.barh(range(len(top_features)), top_features['discriminant_score'],
                       color=colors, alpha=0.85, edgecolor='black', linewidth=0.5)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['feature'], fontsize=10)
        ax.set_xlabel('Discriminant Score', fontsize=12, fontweight='bold')
        ax.set_title('Phase 4: Feature Importance (Top 15 Discriminant Features)',
                    fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        ax.invert_yaxis()

        for bar, score in zip(bars, top_features['discriminant_score']):
            ax.text(score, bar.get_y() + bar.get_height()/2., f' {score:.3f}',
                   ha='left', va='center', fontsize=9, fontweight='bold')

        plt.tight_layout()
        plt.savefig(PHASE_4_PLOTS_DIR / "feature_importance.png", dpi=150, bbox_inches='tight')
        plt.close()

        # Block importance pie chart
        if self.feature_importance['block_importance']:
            fig, ax = plt.subplots(figsize=(8, 8))

            blocks = list(self.feature_importance['block_importance'].keys())
            values = list(self.feature_importance['block_importance'].values())

            colors = plt.cm.Set3(np.linspace(0, 1, len(blocks)))

            ax.pie(values, labels=blocks, autopct='%1.1f%%', colors=colors, startangle=90)
            ax.set_title('Block-Level Feature Importance', fontsize=13, fontweight='bold')

            plt.tight_layout()
            plt.savefig(PHASE_4_PLOTS_DIR / "block_importance.png", dpi=150, bbox_inches='tight')
            plt.close()

    def _generate_phase5_plots(self):
        """Generate Phase 5: Downstream validation plots."""
        PHASE_5_PLOTS_DIR = PLOTS_DIR / self.plots_subdir / "phase_5"
        PHASE_5_PLOTS_DIR.mkdir(exist_ok=True, parents=True)

        if not self.downstream_validation:
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        metrics = ['R²', 'RMSE', 'MAE']
        baseline_vals = [
            self.downstream_validation['baseline']['r2_mean'],
            self.downstream_validation['baseline']['rmse_mean'],
            self.downstream_validation['baseline']['mae_mean']
        ]
        baseline_stds = [
            self.downstream_validation['baseline']['r2_std'],
            self.downstream_validation['baseline']['rmse_std'],
            self.downstream_validation['baseline']['mae_std']
        ]
        cluster_vals = [
            self.downstream_validation['cluster_model']['r2_mean'],
            self.downstream_validation['cluster_model']['rmse_mean'],
            self.downstream_validation['cluster_model']['mae_mean']
        ]
        cluster_stds = [
            self.downstream_validation['cluster_model']['r2_std'],
            self.downstream_validation['cluster_model']['rmse_std'],
            self.downstream_validation['cluster_model']['mae_std']
        ]

        x = np.arange(len(metrics))
        width = 0.35

        # Plot 1: Model comparison
        axes[0].bar(x - width/2, baseline_vals, width, label='Baseline',
                   alpha=0.8, color='#A23B72', yerr=baseline_stds, capsize=5)
        axes[0].bar(x + width/2, cluster_vals, width, label='+ Clusters',
                   alpha=0.8, color='#2E86AB', yerr=cluster_stds, capsize=5)
        axes[0].set_ylabel('Score', fontsize=11)
        axes[0].set_title(f'Phase 5: Model Comparison ({ML_CV_FOLDS}-Fold CV)', fontsize=12, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(metrics, fontsize=11)
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3, axis='y')

        # Plot 2: Improvement percentages
        improvements = [
            self.downstream_validation['improvement_r2'] / (self.downstream_validation['baseline']['r2_mean'] + 1e-6) * 100,
            -self.downstream_validation['improvement_rmse_pct'],
            -self.downstream_validation['improvement_mae_pct']
        ]
        colors_imp = ['green' if imp > 0 else 'red' for imp in improvements]

        bars = axes[1].bar(metrics, improvements, color=colors_imp, alpha=0.7, edgecolor='black', linewidth=1.5)
        axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        axes[1].set_ylabel('Improvement (%)', fontsize=11)
        axes[1].set_title('Phase 5: Cluster Model Improvement', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')

        for bar, imp in zip(bars, improvements):
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height,
                       f'{imp:+.1f}%',
                       ha='center', va='bottom' if height > 0 else 'top',
                       fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig(PHASE_5_PLOTS_DIR / "model_comparison.png", dpi=150, bbox_inches='tight')
        plt.close()

    # ==================== SAVE METHODS ====================

    def _save_phase1_results(self):
        """Save Phase 1 results."""
        PROCESSED_DATA_DIR.mkdir(exist_ok=True, parents=True)

        all_metrics = []
        for cond_name, results in self.k_results.items():
            df = results['metrics'].copy()
            df['condition'] = cond_name
            df['optimal_k'] = results['optimal_k']
            df['selection_metric'] = results['selection_metric']
            all_metrics.append(df)

        if all_metrics:
            combined_df = pd.concat(all_metrics, ignore_index=True)
            combined_df.to_parquet(PROCESSED_DATA_DIR / f"phase1_{self.entity_type}_k_selection_metrics.parquet", index=False)

    def _save_phase2_results(self):
        """Save Phase 2 results."""
        PROCESSED_DATA_DIR.mkdir(exist_ok=True, parents=True)

        stability_summary = []
        for cond_name, results in self.stability_a_results.items():
            stability_summary.append({
                'condition': cond_name,
                'stability_score': results['stability_score'],
                'is_winner': cond_name == self.winning_condition
            })

        if stability_summary:
            pd.DataFrame(stability_summary).to_parquet(
                PROCESSED_DATA_DIR / f"phase2_{self.entity_type}_stability_summary.parquet", index=False
            )

    def _save_phase3_results(self):
        """Save Phase 3 results."""
        PROCESSED_DATA_DIR.mkdir(exist_ok=True, parents=True)

        if self.stability_b_results:
            self.stability_b_results['consistency_scores'].to_parquet(
                PROCESSED_DATA_DIR / f"phase3_{self.entity_type}_consistency_scores.parquet", index=False
            )

    def _save_phase4_results(self):
        """Save Phase 4 results."""
        PROCESSED_DATA_DIR.mkdir(exist_ok=True, parents=True)

        if self.feature_importance:
            self.feature_importance['feature_scores'].to_parquet(
                PROCESSED_DATA_DIR / f"phase4_{self.entity_type}_feature_importance.parquet", index=False
            )

            # Save block importance
            block_df = pd.DataFrame([
                {'block': k, 'importance_pct': v}
                for k, v in self.feature_importance['block_importance'].items()
            ])
            block_df.to_parquet(PROCESSED_DATA_DIR / f"phase4_{self.entity_type}_block_importance.parquet", index=False)

    def _save_phase5_results(self, baseline_rmse, baseline_r2, baseline_mae,
                             cluster_rmse, cluster_r2, cluster_mae):
        """Save Phase 5 results."""
        PROCESSED_DATA_DIR.mkdir(exist_ok=True, parents=True)

        phase5_df = pd.DataFrame({
            'fold': list(range(ML_CV_FOLDS)) * 3,
            'metric': ['RMSE'] * ML_CV_FOLDS + ['R2'] * ML_CV_FOLDS + ['MAE'] * ML_CV_FOLDS,
            'baseline': list(baseline_rmse) + list(baseline_r2) + list(baseline_mae),
            'cluster_model': list(cluster_rmse) + list(cluster_r2) + list(cluster_mae)
        })
        phase5_df.to_parquet(PROCESSED_DATA_DIR / f"phase5_{self.entity_type}_validation_results.parquet", index=False)

    def save_final_model(self, filepath: Optional[Path] = None):
        """
        Save the final trained GMM model and metadata.

        Args:
            filepath: Path to save the model (default: PROCESSED_DATA_DIR/final_{entity_type}_gmm_model.pkl)
        """
        if filepath is None:
            filepath = PROCESSED_DATA_DIR / f"final_{self.entity_type}_gmm_model.pkl"

        model_data = {
            'gmm': self.winning_gmm,
            'winning_condition': self.winning_condition,
            'winning_k': self.winning_k,
            'selection_reason': self.selection_reason,
            'k_selection_metric': self.k_selection_metric,
            'tiebreaker_metric': self.tiebreaker_metric,
            'stability_tolerance': self.stability_tolerance,
            'feature_importance': self.feature_importance,
            'entity_type': self.entity_type
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"  Model saved to {filepath}")