"""
Shared clustering utilities for person and survey clustering.

Provides common functions for:
    - Data preprocessing (missing values, encoding, scaling)
    - Dimensionality reduction (PCA)
    - Clustering (GMM, K-Means)
    - Evaluation metrics and visualization

Depends on:
    - config/settings.py (hyperparameters, paths)

Referenced by:
    - src/clustering/user_clustering.py
    - src/clustering/survey_clustering.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional, Union
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.stats import f_oneway

from config.settings import (
    GMM_N_INIT,
    GMM_COVARIANCE_TYPE,
    GMM_SAMPLE_SIZE,
    GMM_REG_COVAR,
    PROCESSED_DATA_DIR
)


def handle_missing_values(
    df: pd.DataFrame, numerical_features: List[str], categorical_features: List[str],
    numerical_strategy: str = 'median', categorical_fill: str = 'Unknown'
) -> pd.DataFrame:
    """Handle missing values in numerical and categorical features."""
    df = df.copy()
    for col in numerical_features:
        if col in df.columns:
            fill = df[col].median() if numerical_strategy == 'median' else (df[col].mean() if numerical_strategy == 'mean' else 0)
            df[col] = df[col].fillna(fill)
    for col in categorical_features:
        if col in df.columns:
            df[col] = df[col].fillna(categorical_fill)
    return df


def encode_categorical(
    df: pd.DataFrame, categorical_features: List[str], encoders: Optional[Dict[str, LabelEncoder]] = None
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder], List[str]]:
    """Encode categorical features using LabelEncoder."""
    df = df.copy()
    fit_new = encoders is None
    if fit_new:
        encoders = {}
    encoded_cols = []
    
    for col in categorical_features:
        if col not in df.columns:
            continue
        encoded_col = f'{col}_encoded'
        if fit_new:
            le = LabelEncoder()
            df[encoded_col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders.get(col)
            if le:
                df[encoded_col] = df[col].astype(str).apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        encoded_cols.append(encoded_col)
    return df, encoders, encoded_cols


def scale_features(X: np.ndarray, scaler: Optional[StandardScaler] = None) -> Tuple[np.ndarray, StandardScaler]:
    """Scale features using StandardScaler."""
    if scaler is None:
        scaler = StandardScaler()
        return scaler.fit_transform(X), scaler
    return scaler.transform(X), scaler


def analyze_correlations(X_scaled: np.ndarray, feature_columns: List[str], threshold: float = 0.7) -> Dict:
    """Analyze feature correlations before PCA."""
    correlation_matrix = np.corrcoef(X_scaled.T)
    mask = ~np.eye(len(feature_columns), dtype=bool)
    max_corr = np.max(np.abs(correlation_matrix[mask]))
    
    high_corr_pairs = []
    for i in range(len(feature_columns)):
        for j in range(i + 1, len(feature_columns)):
            if abs(correlation_matrix[i, j]) > threshold:
                high_corr_pairs.append({'feature_1': feature_columns[i], 'feature_2': feature_columns[j], 'correlation': correlation_matrix[i, j]})
    
    return {'correlation_matrix': correlation_matrix, 'max_correlation': max_corr, 'high_corr_pairs': high_corr_pairs}


def apply_pca(
    X: np.ndarray, n_components: Optional[Union[int, float]] = None, pca: Optional[PCA] = None
) -> Tuple[np.ndarray, PCA]:
    """Apply PCA for dimensionality reduction."""
    if pca is None:
        pca = PCA(n_components=n_components)
        return pca.fit_transform(X), pca
    return pca.transform(X), pca


def get_pca_loadings(pca: PCA, feature_columns: List[str]) -> pd.DataFrame:
    """Get PCA loadings as DataFrame for interpretation."""
    return pd.DataFrame(pca.components_.T, columns=[f'PC{i+1}' for i in range(pca.n_components_)], index=feature_columns)


def find_optimal_k(
    X: np.ndarray, k_range: range = range(2, 15), method: str = 'gmm',
    sample_size: int = GMM_SAMPLE_SIZE, n_clusters: Optional[int] = None
) -> Tuple[int, pd.DataFrame]:
    """Find optimal number of clusters using BIC/AIC/Silhouette, or use specified n_clusters."""
    
    # If n_clusters specified, only compute metrics for that k
    k_values = [n_clusters] if n_clusters is not None else list(k_range)
    
    metrics = {'k': [], 'bic': [], 'aic': [], 'silhouette': [], 'davies_bouldin': []}
    actual_sample_size = min(sample_size, len(X))
    print(f"Evaluating clustering with method {method.upper()}")
    for k in k_values:
        if method == 'gmm':
            model = GaussianMixture(n_components=k, random_state=42, n_init=GMM_N_INIT, covariance_type=GMM_COVARIANCE_TYPE, max_iter=200)
            model.fit(X)
            labels = model.predict(X)
            bic, aic = model.bic(X), model.aic(X)
        else:
            model = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=GMM_N_INIT, batch_size=1024)
            labels = model.fit_predict(X)
            bic, aic = np.nan, np.nan
        
        sample_idx = np.random.choice(len(X), actual_sample_size, replace=False)
        metrics['k'].append(k)
        metrics['bic'].append(bic)
        metrics['aic'].append(aic)
        metrics['silhouette'].append(silhouette_score(X[sample_idx], labels[sample_idx]))
        metrics['davies_bouldin'].append(davies_bouldin_score(X, labels))
        print(f"Evaluated k={k}: BIC = {bic:.2f}, AIC = {aic:.2f}, Silhouette = {metrics['silhouette'][-1]:.4f}, Davies Bouldin = {metrics['davies_bouldin'][-1]:.4f}")
    
    metrics_df = pd.DataFrame(metrics)
    
    if n_clusters is not None:
        return n_clusters, metrics_df
    
    # Use Silhouette score as primary metric for both GMM and KMeans
    optimal_k = int(metrics_df.loc[metrics_df['silhouette'].idxmax(), 'k'])
    return optimal_k, metrics_df


def fit_gmm(
    X: np.ndarray, n_clusters: int, n_init: int = GMM_N_INIT,
    covariance_type: str = GMM_COVARIANCE_TYPE, max_iter: int = 300
) -> Tuple[np.ndarray, np.ndarray, GaussianMixture]:
    """Fit Gaussian Mixture Model."""
    X = X.astype(np.float64)
    gmm = GaussianMixture(n_components=n_clusters, 
                            random_state=42, 
                            n_init=n_init, 
                            covariance_type=covariance_type, 
                            max_iter=max_iter, 
                            reg_covar=GMM_REG_COVAR)
    gmm.fit(X)
    return gmm.predict(X), gmm.predict_proba(X), gmm


def fit_kmeans(X: np.ndarray, n_clusters: int, n_init: int = 10) -> Tuple[np.ndarray, MiniBatchKMeans]:
    """Fit K-Means clustering."""
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, n_init=n_init, batch_size=1024)
    return kmeans.fit_predict(X), kmeans


def plot_cluster_metrics(
    metrics_df: pd.DataFrame, optimal_k: int, title_prefix: str = "", save_path: Optional[str] = None
) -> None:
    """Visualize clustering metrics (BIC, AIC, Silhouette)."""
    has_bic = not metrics_df['bic'].isna().all()
    fig, axes = plt.subplots(2 if has_bic else 1, 2, figsize=(14, 10 if has_bic else 5))
    if not has_bic:
        axes = axes.reshape(1, -1)
    
    if has_bic:
        axes[0, 0].plot(metrics_df['k'], metrics_df['bic'], 'bo-')
        axes[0, 0].axvline(x=optimal_k, color='r', linestyle='--')
        axes[0, 0].set_xlabel('k')
        axes[0, 0].set_ylabel('BIC')
        axes[0, 0].set_title(f'{title_prefix}BIC')
        axes[0, 1].plot(metrics_df['k'], metrics_df['aic'], 'go-')
        axes[0, 1].axvline(x=optimal_k, color='r', linestyle='--')
        axes[0, 1].set_xlabel('k')
        axes[0, 1].set_ylabel('AIC')
        axes[0, 1].set_title(f'{title_prefix}AIC')
        sil_ax, comb_ax = axes[1, 0], axes[1, 1]
    else:
        sil_ax, comb_ax = axes[0, 0], axes[0, 1]
    
    sil_ax.plot(metrics_df['k'], metrics_df['silhouette'], 'mo-')
    sil_ax.axvline(x=optimal_k, color='r', linestyle='--')
    sil_ax.set_xlabel('k')
    sil_ax.set_ylabel('Silhouette')
    sil_ax.set_title(f'{title_prefix}Silhouette')
    
    if has_bic:
        bic_norm = (metrics_df['bic'] - metrics_df['bic'].min()) / (metrics_df['bic'].max() - metrics_df['bic'].min())
        comb_ax.plot(metrics_df['k'], bic_norm, 'b-o', label='BIC (norm)')
    sil_norm = 1 - (metrics_df['silhouette'] - metrics_df['silhouette'].min()) / (metrics_df['silhouette'].max() - metrics_df['silhouette'].min())
    comb_ax.plot(metrics_df['k'], sil_norm, 'm-s', label='1-Silhouette')
    comb_ax.axvline(x=optimal_k, color='r', linestyle='--')
    comb_ax.set_xlabel('k')
    comb_ax.legend()
    comb_ax.set_title(f'{title_prefix}Combined')
    
    plt.tight_layout()
    if save_path: 
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_pca_variance(pca: PCA, title_prefix: str = "", save_path: Optional[str] = None) -> None:
    """Plot PCA explained variance."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    variance = pca.explained_variance_ratio_
    cumulative = np.cumsum(variance)
    
    axes[0].bar(range(1, len(variance) + 1), variance, alpha=0.7, color='steelblue')
    axes[0].set_xlabel('Component')
    axes[0].set_ylabel('Variance')
    axes[0].set_title(f'{title_prefix}Variance per Component')
    
    axes[1].plot(range(1, len(variance) + 1), cumulative, 'ro-')
    axes[1].axhline(y=0.95, color='g', linestyle='--', label='95%')
    axes[1].axhline(y=0.90, color='orange', linestyle='--', label='90%')
    axes[1].set_xlabel('Components')
    axes[1].set_ylabel('Cumulative Variance')
    axes[1].legend()
    axes[1].set_title(f'{title_prefix}Cumulative Variance')
    
    plt.tight_layout()
    if save_path: 
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_correlation_matrix(
    correlation_matrix: np.ndarray, feature_columns: List[str], title: str = "Correlation Matrix", save_path: Optional[str] = None
) -> None:
    """Plot correlation matrix heatmap."""
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(feature_columns)))
    ax.set_yticks(range(len(feature_columns)))
    ax.set_xticklabels(feature_columns, rotation=45, ha='right')
    ax.set_yticklabels(feature_columns)
    ax.set_title(title)
    plt.tight_layout()
    if save_path: 
        plt.savefig(save_path, dpi=150)
    plt.close()


def calculate_cluster_quality(X: np.ndarray, labels: np.ndarray, sample_size: int = GMM_SAMPLE_SIZE) -> Dict:
    """Calculate cluster quality metrics."""
    n_samples = min(sample_size, len(X))
    sample_idx = np.random.choice(len(X), n_samples, replace=False)
    return {
        'silhouette': silhouette_score(X[sample_idx], labels[sample_idx]),
        'davies_bouldin': davies_bouldin_score(X, labels),
        'n_clusters': len(np.unique(labels[labels >= 0])),
        'cluster_sizes': dict(zip(*np.unique(labels, return_counts=True)))
    }


def safe_mode(series: pd.Series) -> str:
    """Safely calculate mode of a series."""
    valid = series.dropna()
    if len(valid) == 0:
        return 'N/A'
    counts = valid.value_counts()
    return counts.index[0] if len(counts) > 0 else 'N/A'



def assign_clusters_to_df(
    cluster_data_clean: pd.DataFrame, active_mask: pd.Series,
    labels: np.ndarray, probabilities: np.ndarray, optimal_k: int
) -> pd.DataFrame:
    """Assign cluster labels and probabilities to cleaned data."""
    cluster_data_clean['cluster'] = -1
    cluster_data_clean['membership_confidence'] = 0.0
    cluster_data_clean.loc[active_mask, 'cluster'] = labels
    cluster_data_clean.loc[active_mask, 'membership_confidence'] = probabilities.max(axis=1)
    
    for i in range(optimal_k):
        cluster_data_clean[f'prob_cluster_{i}'] = 0.0
        cluster_data_clean.loc[active_mask, f'prob_cluster_{i}'] = probabilities[:, i]
    return cluster_data_clean



def plot_confidence_analysis(cluster_data: pd.DataFrame, save_path: str = None) -> None:
    """Plot membership confidence distribution."""
    active_data = cluster_data[cluster_data['cluster'] >= 0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].hist(active_data['membership_confidence'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].axvline(x=0.7, color='g', linestyle='--', label='High (70%)')
    axes[0].axvline(x=0.5, color='orange', linestyle='--', label='Medium (50%)')
    axes[0].set_xlabel('Membership Confidence')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Cluster Membership Confidence')
    axes[0].legend()
    
    conf_by_cluster = active_data.groupby('cluster')['membership_confidence'].mean()
    axes[1].bar(conf_by_cluster.index, conf_by_cluster.values, color='coral', edgecolor='black')
    axes[1].axhline(y=0.7, color='g', linestyle='--', label='High threshold')
    axes[1].set_xlabel('Cluster')
    axes[1].set_ylabel('Average Membership Confidence')
    axes[1].set_title('Average Confidence by Cluster')
    axes[1].legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)


def plot_clusters_pca_space(
    X_pca: np.ndarray, labels: np.ndarray, probabilities: np.ndarray,
    pca: object, optimal_k: int, save_path: str = None
) -> None:
    """Visualize clusters in PCA space."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    sc1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', alpha=0.5, s=10)
    axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    axes[0].set_title(f'GMM Clusters (k={optimal_k})')
    plt.colorbar(sc1, ax=axes[0])
    
    sc2 = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=probabilities.max(axis=1), cmap='RdYlGn', alpha=0.5, s=10)
    axes[1].set_xlabel('PC1')
    axes[1].set_ylabel('PC2')
    axes[1].set_title('Membership Confidence')
    plt.colorbar(sc2, ax=axes[1])
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)


def analyze_membership_confidence(cluster_data: pd.DataFrame) -> Dict:
    """Analyze membership confidence distribution."""
    conf = cluster_data[cluster_data['cluster'] >= 0]['membership_confidence']
    return {
        'mean': conf.mean(), 'median': conf.median(), 'min': conf.min(), 'max': conf.max(),
        'high_confidence_count': (conf >= 0.7).sum(),
        'medium_confidence_count': ((conf >= 0.5) & (conf < 0.7)).sum(),
        'low_confidence_count': (conf < 0.5).sum()
    }


def validate_clusters(
    cluster_data: pd.DataFrame, optimal_k: int,
    numerical_features: List[str] = []
) -> Dict:
    """Validate clustering with ANOVA tests."""
    clustered_data = cluster_data[cluster_data['cluster'] >= 0]
    validation_results = {}
    
    for feature in numerical_features:
        if feature not in clustered_data.columns:
            continue
        groups = [clustered_data[clustered_data['cluster'] == c][feature].dropna() for c in range(optimal_k)]
        if any(len(g) == 0 for g in groups):
            continue
        f_stat, p_value = f_oneway(*groups)
        validation_results[feature] = {'f_statistic': f_stat, 'p_value': p_value, 'significant': p_value < 0.001}
    return validation_results


def save_processed_results(data: pd.DataFrame, path:str, index: bool = True) -> str:
    data.to_parquet(path= path, index = index)


def save_results(clustered_data: pd.DataFrame, profiles: pd.DataFrame, metrics: pd.DataFrame, 
                    data_path: str, profiles_path: str, metrics_path: str) -> None:
    """Save clustering results to files."""
    if clustered_data is not None:
        clustered_data.to_parquet(data_path, index=False)
    if profiles is not None:
        profiles.to_parquet(PROCESSED_DATA_DIR / profiles_path)
    if metrics is not None:
        metrics.to_parquet(PROCESSED_DATA_DIR / metrics_path, index=False)


if __name__ == "__main__":
    np.random.seed(42)
    
    # Generate test data
    n_samples = 1000
    X_test = np.vstack([
        np.random.randn(300, 5) + [2, 2, 0, 0, 0],
        np.random.randn(400, 5) + [-2, -2, 0, 0, 0],
        np.random.randn(300, 5) + [0, 0, 3, 3, 3]
    ])
    
    print("Testing cluster utilities...")
    
    # Test scaling
    X_scaled, scaler = scale_features(X_test)
    print(f"Scaled shape: {X_scaled.shape}, mean: {X_scaled.mean():.4f}, std: {X_scaled.std():.4f}")
    
    # Test correlation analysis
    feature_cols = [f'feat_{i}' for i in range(5)]
    corr_results = analyze_correlations(X_scaled, feature_cols)
    print(f"Max correlation: {corr_results['max_correlation']:.3f}")
    
    # Test PCA
    X_pca, pca = apply_pca(X_scaled, n_components=0.95)
    print(f"PCA: {X_scaled.shape[1]} -> {X_pca.shape[1]} components, variance: {pca.explained_variance_ratio_.sum():.3f}")
    
    # Test find_optimal_k
    print("\nFinding optimal k...")
    optimal_k, metrics_df = find_optimal_k(X_pca, k_range=range(2, 26), method='gmm')
    print(f"Optimal k: {optimal_k}")
    print(metrics_df[['k', 'bic', 'silhouette']].round(2))
    
    # Test fit_gmm with specific k
    print("\nFitting GMM with k=3...")
    labels, probs, gmm = fit_gmm(X_pca, n_clusters=3)
    print(f"Labels: {np.unique(labels, return_counts=True)}")
    print(f"Avg confidence: {probs.max(axis=1).mean():.3f}")
    
    # Test quality metrics
    quality = calculate_cluster_quality(X_pca, labels)
    print(f"Silhouette: {quality['silhouette']:.3f}, Davies-Bouldin: {quality['davies_bouldin']:.3f}")
    
    print("\nAll tests passed!")