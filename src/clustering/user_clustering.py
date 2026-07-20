"""
GMM-based clustering for panel members on behaviour and demographic features.

Depends on:
    - config/settings.py  (feature lists, paths, hyperparameters)
    - src/clustering/cluster_utils.py  (shared utilities)

Referenced by:
    - run_user_clustering_pipeline.py  (via UserPreprocessor)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional

from config.settings import (
    USER_NUMERICAL_FEATURES,
    USER_CATEGORICAL_FEATURES,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    USER_PCA_VARIANCE_THRESHOLD,
    USER_GMM_MAX_K,
    USER_N_CLUSTERS,
    GMM_SAMPLE_SIZE,
    USER_CLUSTERING_METRICS
)
from src.clustering.cluster_utils import (
    handle_missing_values,
    encode_categorical,
    scale_features,
    apply_pca,
    find_optimal_k,
    fit_gmm,
    plot_cluster_metrics,
    analyze_correlations,
    assign_clusters_to_df,
    plot_confidence_analysis,
    plot_clusters_pca_space,
    analyze_membership_confidence,
    validate_clusters,
    save_results
)


def prepare_user_features(
    panel: pd.DataFrame,
    numerical_features: List[str] = USER_NUMERICAL_FEATURES,
    categorical_features: List[str] = USER_CATEGORICAL_FEATURES
) -> Tuple[pd.DataFrame, np.ndarray, Dict]:
    """Prepare user features for clustering."""
    cluster_data = handle_missing_values(panel.copy(), numerical_features, categorical_features)
    cluster_data, encoders, encoded_cols = encode_categorical(cluster_data, categorical_features)
    
    feature_columns = [c for c in numerical_features if c in cluster_data.columns] + encoded_cols
    cluster_data_clean = cluster_data.dropna(subset=feature_columns)
    
    X_scaled, scaler = scale_features(cluster_data_clean[feature_columns].values)
    analyze_correlations(X_scaled, feature_columns)
    X_pca, pca = apply_pca(X_scaled, n_components=USER_PCA_VARIANCE_THRESHOLD)
    
    artifacts = {
        'encoders': encoders, 'encoded_columns': encoded_cols,
        'feature_columns': feature_columns, 'scaler': scaler, 'pca': pca
    }
    return cluster_data_clean, X_pca, artifacts


def separate_active_users(cluster_data: pd.DataFrame, X_pca: np.ndarray) -> Tuple[np.ndarray, pd.Series]:
    """Separate active and inactive users."""
    active_mask = cluster_data['total_participations'] > 0
    return X_pca[active_mask], active_mask


def cluster_active_users(
    X_active_pca: np.ndarray,
    n_clusters: Optional[int] = None,
    k_range: range = range(2, USER_GMM_MAX_K),
    sample_size: int = GMM_SAMPLE_SIZE,
) -> Tuple[int, pd.DataFrame, object, np.ndarray, np.ndarray]:
    """Find optimal k and cluster active users using GMM."""
    metrics_df = None
    try:
        metrics_df = pd.read_parquet(PROCESSED_DATA_DIR/ USER_CLUSTERING_METRICS)
    except Exception as e:
        print(f"Error occured: {e}")
    
    if metrics_df is None:
        optimal_k, metrics_df = find_optimal_k(X_active_pca, k_range=k_range, method='gmm', sample_size=sample_size, n_clusters=n_clusters)
    
    if USER_N_CLUSTERS is not None:
        optimal_k = USER_N_CLUSTERS
    plot_cluster_metrics(metrics_df, optimal_k, title_prefix="User Clustering: ",
                            save_path=PLOTS_DIR / "user_gmm_model_selection.png")
    labels, probabilities, gmm_model = fit_gmm(X_active_pca, optimal_k, n_init=20)
    return optimal_k, metrics_df, gmm_model, labels, probabilities


def merge_clusters_to_panel(panel: pd.DataFrame, cluster_data_clean: pd.DataFrame, optimal_k: int) -> pd.DataFrame:
    """Merge cluster assignments back to original panel."""
    merge_cols = ['sendyid', 'cluster', 'membership_confidence'] + [f'prob_cluster_{i}' for i in range(optimal_k)]
    panel = panel.merge(cluster_data_clean[merge_cols], on='sendyid', how='left')
    panel['cluster'] = panel['cluster'].fillna(-1).astype(int)
    panel['membership_confidence'] = panel['membership_confidence'].fillna(0)
    return panel


def suggest_cluster_name(row: pd.Series) -> str:
    """Auto-suggest cluster name based on profile."""
    rr, tp, dsl, pa = row['avg_response_rate'], row['avg_total_participations'], row['avg_days_since_last'], row['avg_panel_age_days']
    p90 = row.get('avg_participations_90d', 0)
    
    if tp < 3 and pa < 180: 
        return "New Users"
    if tp < 3: 
        return "Low Activity"
    if rr > 0.7 and tp > 15: 
        return "Loyal Responders"
    if rr > 0.6 and p90 > 2: 
        return "Highly Engaged"
    if rr > 0.5 and dsl < 60: 
        return "Regular Responders"
    if dsl > 180: 
        return "At Risk / Dormant"
    if rr > 0.3: 
        return "Occasional Responders"
    if rr > 0.15: 
        return "Selective Responders"
    return "Low Engagement"


def create_cluster_profiles(data: pd.DataFrame, optimal_k: int) -> pd.DataFrame:
    """Create detailed profiles for each cluster."""
    clustered_data = data[data['cluster'] >= 0]
    profiles = {}
    
    for cluster_id in range(optimal_k):
        subset = clustered_data[clustered_data['cluster'] == cluster_id]
        if len(subset) == 0:
            continue
        profiles[cluster_id] = {
            'size': len(subset), 'percentage': len(subset) / len(clustered_data) * 100,
            'avg_confidence': subset['membership_confidence'].mean(),
            'avg_age': subset['age'].mean() if 'age' in subset.columns else None,
            'avg_response_rate': subset['response_rate'].mean(),
            'avg_days_since_last': subset['days_since_last'].mean(),
            'avg_total_participations': subset['total_participations'].mean(),
            'avg_participations_90d': subset['participations_90d'].mean() if 'participations_90d' in subset.columns else 0,
            'avg_panel_age_days': subset['panel_age_days'].mean(),
        }
    
    profiles_df = pd.DataFrame(profiles).T
    profiles_df['suggested_name'] = profiles_df.apply(suggest_cluster_name, axis=1)
    return profiles_df


def plot_cluster_profiles(profiles: pd.DataFrame, save_path: str = None) -> None:
    """Visualize cluster profiles."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    profiles_sorted = profiles.sort_values('avg_response_rate', ascending=True)
    
    axes[0, 0].barh(profiles_sorted['suggested_name'], profiles_sorted['avg_response_rate'], color='steelblue')
    axes[0, 0].set_xlabel('Avg Response Rate')
    axes[0, 0].set_title('Response Rate by Cluster')
    
    axes[0, 1].barh(profiles_sorted['suggested_name'], profiles_sorted['avg_total_participations'], color='coral')
    axes[0, 1].set_xlabel('Avg Total Participations')
    axes[0, 1].set_title('Participations by Cluster')
    
    axes[1, 0].barh(profiles_sorted['suggested_name'], profiles_sorted['avg_days_since_last'], color='green')
    axes[1, 0].set_xlabel('Avg Days Since Last')
    axes[1, 0].set_title('Recency by Cluster')
    
    axes[1, 1].barh(profiles_sorted['suggested_name'], profiles_sorted['size'], color='purple')
    axes[1, 1].set_xlabel('Number of Users') 
    axes[1, 1].set_title('Cluster Sizes')
    
    plt.tight_layout()
    if save_path: 
        plt.savefig(save_path, dpi=150)


def run_user_clustering(panel: pd.DataFrame, k_range: range = None) -> Tuple[pd.DataFrame, Dict]:
    """Complete user clustering pipeline."""
    if k_range is None:
        k_range = range(2, USER_GMM_MAX_K)
    
    cluster_data_clean, X_pca, prep_artifacts = prepare_user_features(panel)
    X_active_pca, active_mask = separate_active_users(cluster_data_clean, X_pca)
    optimal_k, metrics_df, gmm_model, labels, probabilities = cluster_active_users(X_active_pca=X_active_pca, k_range=k_range, n_clusters=USER_N_CLUSTERS)
    
    cluster_data_clean = assign_clusters_to_df(cluster_data_clean, active_mask, labels, probabilities, optimal_k)
    panel_clustered = merge_clusters_to_panel(panel, cluster_data_clean, optimal_k)
    
    validation = validate_clusters(cluster_data_clean, optimal_k, USER_NUMERICAL_FEATURES)
    confidence_stats = analyze_membership_confidence(cluster_data_clean)
    profiles = create_cluster_profiles(panel_clustered, optimal_k)
    
    plot_confidence_analysis(cluster_data_clean, PLOTS_DIR / "user_confidence_analysis.png")
    plot_clusters_pca_space(X_active_pca, labels, probabilities, prep_artifacts['pca'], optimal_k, PLOTS_DIR / "user_clusters_pca.png")
    plot_cluster_profiles(profiles, PLOTS_DIR / "user_cluster_profiles.png")
    save_results(panel_clustered, profiles, metrics_df, 'panel_clustered.parquet', 'user_cluster_profiles.parquet', 'user_gmm_metrics.parquet')
    
    artifacts = {**prep_artifacts, 'gmm_model': gmm_model, 'metrics': metrics_df, 'profiles': profiles,
                 'validation': validation, 'confidence_stats': confidence_stats, 'optimal_k': optimal_k}
    return panel_clustered, artifacts


if __name__ == "__main__":
    from src.preprocessing.user_preprocessing import load_panel_data
    from src.features.user_features import calculate_all_user_features
    
    print("Loading data...")
    panel, filled_history = load_panel_data()
    
    print("Calculating features...")
    panel = calculate_all_user_features(panel, filled_history)
    
    print("Running clustering...")
    panel_clustered, artifacts = run_user_clustering(panel)
    
    print("\nResults:")
    print(f"  Total users: {len(panel_clustered)}")
    print(f"  Active clustered: {(panel_clustered['cluster'] >= 0).sum()}")
    print(f"  Inactive: {(panel_clustered['cluster'] == -1).sum()}")
    print(f"  Optimal k: {artifacts['optimal_k']}")
    print("\nCluster distribution:")
    print(panel_clustered['cluster'].value_counts().sort_index())
    print("\nProfiles:")
    print(artifacts['profiles'][['size', 'avg_response_rate', 'avg_total_participations', 'suggested_name']].round(2))