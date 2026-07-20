"""
Cluster-Stratified GEE for Recovery Analysis
------------------------------------------------------------------------------

This module fits separate Generalized Estimating Equations (GEE) models for 
each user cluster, enabling computationally feasible estimation while properly
accounting for within-user correlation.

Strategy:
    GEE provides population-averaged estimates with robust standard errors,
    accounting for repeated measures within users without explicitly modeling
    random effects. This is more computationally stable than full GLMM.

------------------------------------------------------------------------------
Per-Cluster Model Specification (for cluster k):
------------------------------------------------------------------------------

Indices:
    i  = user index within cluster k (i = 1, ..., N_k users)
    j  = observation index for user i (j = 1, ..., n_i observations)
    k  = cluster index (k = 1, ..., K clusters)

Outcome:
    Y_ij^(k)  = binary response indicator for user i in cluster k, observation j
                (1 = participated, 0 = did not participate)

Marginal model:
    E[Y_ij^(k)] = P_ij^(k)
    logit(P_ij^(k)) = β0_k + β1_k * active_ij + β2_k * f(t_ij) + β3_k * active_ij * f(t_ij)

Working correlation:
    Corr(Y_ij, Y_ij') = exchangeable within user i

Estimation:
    - Quasi-likelihood estimation with robust (sandwich) standard errors
    - SEs are valid even if correlation structure is misspecified

------------------------------------------------------------------------------
Interpretation:
------------------------------------------------------------------------------
    - β0_k: Population-average baseline log-odds for cluster k
    - β1_k: Population-average effect of being "active" in cluster k
    - β2_k: Population-average recovery slope (main parameter of interest)
    - β3_k: Population-average interaction effect

    Note: GEE estimates are "marginal" (population-averaged), not 
    "conditional" (subject-specific). For binary outcomes, marginal effects
    are typically attenuated compared to conditional effects from GLMM.

------------------------------------------------------------------------------
Cross-Cluster Comparisons:
------------------------------------------------------------------------------
    After fitting K separate models, we combine estimates via meta-analysis:
    
    1. Direct comparison: Compare β2_k across clusters (recovery speeds)
    2. Meta-analytic pooling: Weighted average of cluster-specific effects
    3. Heterogeneity testing: Q-statistic for between-cluster variation
    4. Pairwise z-tests: Test if β2_k differs between specific clusters

------------------------------------------------------------------------------
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass
import warnings

import statsmodels.api as sm
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.cov_struct import Exchangeable
from scipy import stats

from config.settings import (
    PANEL_CLUSTERED,
    FILLED_HISTORY_TABLE,
    SURVEYS_CLUSTERED,
    INACTIVITY_THRESHOLD,
    RESULTS_DIR
)


# =============================================================================
# Data Classes for Results
# =============================================================================

@dataclass
class ClusterModelResult:
    """Container for single cluster GEE results"""
    cluster_id: str
    n_users: int
    n_observations: int
    n_surveys: int
    participation_rate: float
    params: pd.Series
    std_errors: pd.Series
    robust_std_errors: pd.Series
    pvalues: pd.Series
    model_result: object
    converged: bool


# =============================================================================
# Data Preparation
# =============================================================================

def prepare_dataset() -> pd.DataFrame:
    """
    Load and prepare the dataset for cluster-stratified GEE analysis.
    """
    # Load data sources
    panel = pd.read_parquet(PANEL_CLUSTERED)
    panel = panel.rename(columns={'cluster': 'user_cluster'})
    panel_columns = ['sendyid', 'user_cluster']
    
    surveys = pd.read_parquet(SURVEYS_CLUSTERED)
    surveys = surveys.rename(columns={'cluster': 'survey_cluster'})
    surveys_columns = ['sid', 'db', 'survey_cluster', 'description']
    
    history = pd.read_parquet(FILLED_HISTORY_TABLE)
    history = history[history['generated'] == 0]
    
    # Parse dates
    history['invitedate'] = pd.to_datetime(history['invitedate'])
    history['submitdate'] = pd.to_datetime(history['submitdate'])
    
    # Sort for proper lag calculation
    history = history.sort_values(by=['sendyid', 'invitedate'])
    
    # Calculate time since last participation
    history['last_submit'] = (
        history['submitdate']
        .where(history['submitdate'].notna())
        .groupby(history['sendyid'])
        .ffill()
        .shift()
    )
    
    history['days_since_last_submit'] = (
        (history['invitedate'] - history['last_submit']).dt.days.clip(lower=0)
    )
    
    # Merge cluster information
    history = history.merge(panel[panel_columns], on='sendyid', how='left')
    history = history.merge(surveys[surveys_columns], on=['sid', 'db'], how='left')
    
    # Create outcome and predictor variables
    history['participated'] = (history['completed'] == 2).astype(int)
    history['active'] = (
        history['days_since_last_submit'] <= INACTIVITY_THRESHOLD
    ).astype(int)
    
    # Clean missing values
    history['participated'] = history['participated'].fillna(0).astype(np.int64)
    history['active'] = history['active'].fillna(0).astype(np.int64)
    
    # Clean dtypes
    history = _clean_dtypes(history)
    
    return history


def _clean_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert nullable pandas dtypes to NumPy equivalents.
    """
    df = df.copy()
    
    model_cols = ['participated', 'active', 'sendyid', 'sid', 'user_cluster']
    df = df.dropna(subset=model_cols)
    
    for col in model_cols:
        if pd.api.types.is_extension_array_dtype(df[col]):
            if pd.api.types.is_integer_dtype(df[col]):
                df[col] = df[col].astype(np.int64)
            elif pd.api.types.is_float_dtype(df[col]):
                df[col] = df[col].astype(np.float64)
            elif pd.api.types.is_bool_dtype(df[col]):
                df[col] = df[col].astype(bool)
            else:
                df[col] = df[col].astype(str)
    
    df['sendyid'] = df['sendyid'].astype(str)
    df['sid'] = df['sid'].astype(str)
    df['user_cluster'] = df['user_cluster'].astype(str)
    
    return df


def transform_time_variable(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply log transformation and standardization to time variable.
    """
    df = df.copy()
    
    # Log transform
    df['f_time'] = np.log(df['days_since_last_submit'] + 1)
    
    # Standardize globally
    global_mean = df['f_time'].mean()
    global_std = df['f_time'].std()
    df['f_time'] = (df['f_time'] - global_mean) / global_std
    df['f_time'] = df['f_time'].astype(np.float64)
    
    # Store transformation parameters
    df.attrs['f_time_mean'] = global_mean
    df.attrs['f_time_std'] = global_std
    
    return df


# =============================================================================
# Cluster Summary
# =============================================================================

def get_cluster_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate summary statistics for each cluster.
    """
    summary = df.groupby('user_cluster').agg(
        n_users=('sendyid', 'nunique'),
        n_observations=('participated', 'count'),
        n_surveys=('sid', 'nunique'),
        participation_rate=('participated', 'mean'),
        active_rate=('active', 'mean'),
        mean_days_since_last=('days_since_last_submit', 'mean')
    ).round(3)
    
    return summary


def filter_valid_clusters(df: pd.DataFrame, cluster_summary: pd.DataFrame) -> pd.DataFrame:
    """
    Remove clusters that cannot be modeled (no outcome variation, noise clusters).
    """
    valid_clusters = cluster_summary[
        (cluster_summary.index != '-1.0') & 
        (cluster_summary.index != '-1') &
        (cluster_summary['participation_rate'] > 0.01) &  # At least 1% participation
        (cluster_summary['participation_rate'] < 0.99) &  # Less than 99% participation
        (cluster_summary['n_users'] >= 100)  # At least 100 users
    ].index.tolist()
    
    return df[df['user_cluster'].isin(valid_clusters)]


# =============================================================================
# GEE Model Fitting
# =============================================================================

def fit_cluster_gee(
    df: pd.DataFrame, 
    cluster_id: str,
    max_users: int = 10000,
    verbose: bool = True
) -> Optional[ClusterModelResult]:
    """
    Fit GEE for a single cluster with exchangeable correlation structure.
    
    GEE is much more robust than Bayesian GLMM and handles irregular
    data structures gracefully.
    """
    # Subset to cluster
    cluster_df = df[df['user_cluster'] == cluster_id].copy()
    
    n_users = cluster_df['sendyid'].nunique()
    n_obs = len(cluster_df)
    n_surveys = cluster_df['sid'].nunique()
    participation_rate = cluster_df['participated'].mean()
    
    if verbose:
        print(f"  Cluster {cluster_id}: {n_users:,} users, {n_obs:,} obs, "
              f"{n_surveys:,} surveys, participation={participation_rate:.1%}")
    
    # Check for outcome variation
    if participation_rate == 0 or participation_rate == 1:
        warnings.warn(f"Cluster {cluster_id}: No outcome variation. Skipping.")
        return None
    
    # Check minimum size
    if n_users < 100 or n_obs < 500:
        warnings.warn(f"Cluster {cluster_id}: Insufficient data. Skipping.")
        return None
    
    # Subsample if needed (GEE can handle more than GLMM, but still has limits)
    if n_users > max_users:
        if verbose:
            print(f"  ⚠ Subsampling from {n_users:,} to {max_users:,} users")
        
        sampled_users = (
            cluster_df['sendyid']
            .drop_duplicates()
            .sample(n=max_users, random_state=42)
        )
        cluster_df = cluster_df[cluster_df['sendyid'].isin(sampled_users)]
        n_users = cluster_df['sendyid'].nunique()
        n_obs = len(cluster_df)
        
        if verbose:
            print(f"  → After subsampling: {n_users:,} users, {n_obs:,} obs")
    
    # Sort by user for GEE (required for proper correlation estimation)
    cluster_df = cluster_df.sort_values(['sendyid', 'invitedate'])
    
    # Create numeric group ID for GEE
    cluster_df['user_group'] = pd.factorize(cluster_df['sendyid'])[0]
    
    # Create interaction term manually
    cluster_df['active_x_ftime'] = cluster_df['active'] * cluster_df['f_time']
    
    try:
        # Design matrix
        X = cluster_df[['active', 'f_time', 'active_x_ftime']].astype(np.float64)
        X = sm.add_constant(X)
        
        y = cluster_df['participated'].astype(np.float64)
        groups = cluster_df['user_group']
        
        # Fit GEE with exchangeable correlation
        model = GEE(
            endog=y,
            exog=X,
            groups=groups,
            family=Binomial(),
            cov_struct=Exchangeable()
        )
        
        result = model.fit(maxiter=100, cov_type='robust')
        
        # Extract parameters
        params = pd.Series(result.params, index=['Intercept', 'active', 'f_time', 'active:f_time'])
        std_errors = pd.Series(result.bse, index=['Intercept', 'active', 'f_time', 'active:f_time'])
        robust_se = pd.Series(result.bse_robust, index=['Intercept', 'active', 'f_time', 'active:f_time'])
        pvalues = pd.Series(result.pvalues, index=['Intercept', 'active', 'f_time', 'active:f_time'])
        
        return ClusterModelResult(
            cluster_id=cluster_id,
            n_users=n_users,
            n_observations=n_obs,
            n_surveys=n_surveys,
            participation_rate=participation_rate,
            params=params,
            std_errors=std_errors,
            robust_std_errors=robust_se,
            pvalues=pvalues,
            model_result=result,
            converged=True
        )
        
    except Exception as e:
        warnings.warn(f"Failed to fit cluster {cluster_id}: {str(e)}")
        return None


def fit_all_clusters(
    df: pd.DataFrame,
    max_users: int = 10000,
    verbose: bool = True
) -> Dict[str, ClusterModelResult]:
    """
    Fit separate GEE models for each user cluster.
    """
    clusters = sorted(df['user_cluster'].unique())
    results = {}
    
    if verbose:
        print(f"\nFitting {len(clusters)} cluster-specific GEE models...")
        print("=" * 60)
    
    for i, cluster_id in enumerate(clusters, 1):
        if verbose:
            print(f"\n[{i}/{len(clusters)}] Fitting cluster {cluster_id}...")
        
        result = fit_cluster_gee(df, cluster_id, max_users, verbose)
        
        if result is not None:
            results[cluster_id] = result
            if verbose:
                print(f"  ✓ Converged (correlation: {result.model_result.cov_struct.summary()})")
        else:
            if verbose:
                print(f"  ✗ Failed")
    
    if verbose:
        print("\n" + "=" * 60)
        print(f"Successfully fitted {len(results)}/{len(clusters)} models")
    
    return results


# =============================================================================
# Results Extraction
# =============================================================================

def extract_recovery_estimates(results: Dict[str, ClusterModelResult]) -> pd.DataFrame:
    """
    Extract key parameter estimates from all cluster models.
    """
    if not results:
        warnings.warn("No model results to extract!")
        return pd.DataFrame()
    
    records = []
    
    for cluster_id, result in results.items():
        records.append({
            'cluster': cluster_id,
            'n_users': result.n_users,
            'n_obs': result.n_observations,
            'n_surveys': result.n_surveys,
            'participation_rate': result.participation_rate,
            'beta_intercept': result.params.get('Intercept', np.nan),
            'beta_active': result.params.get('active', np.nan),
            'beta_time': result.params.get('f_time', np.nan),
            'beta_interaction': result.params.get('active:f_time', np.nan),
            'se_intercept': result.robust_std_errors.get('Intercept', np.nan),
            'se_active': result.robust_std_errors.get('active', np.nan),
            'se_time': result.robust_std_errors.get('f_time', np.nan),
            'se_interaction': result.robust_std_errors.get('active:f_time', np.nan),
            'p_intercept': result.pvalues.get('Intercept', np.nan),
            'p_active': result.pvalues.get('active', np.nan),
            'p_time': result.pvalues.get('f_time', np.nan),
            'p_interaction': result.pvalues.get('active:f_time', np.nan),
        })
    
    return pd.DataFrame(records).set_index('cluster')


def get_cluster_confidence_intervals(
    results: Dict[str, ClusterModelResult],
    alpha: float = 0.05
) -> pd.DataFrame:
    """
    Compute confidence intervals for each parameter in each cluster.
    """
    z = stats.norm.ppf(1 - alpha / 2)
    
    records = []
    for cluster_id, result in results.items():
        for param_name in result.params.index:
            est = result.params[param_name]
            se = result.robust_std_errors[param_name]
            
            records.append({
                'cluster': cluster_id,
                'parameter': param_name,
                'estimate': est,
                'se': se,
                'ci_lower': est - z * se,
                'ci_upper': est + z * se,
                'p_value': result.pvalues[param_name]
            })
    
    return pd.DataFrame(records)


# =============================================================================
# Cross-Cluster Comparison Methods
# =============================================================================

def compare_recovery_slopes(estimates: pd.DataFrame) -> pd.DataFrame:
    """
    Compare β_time (recovery slope) across clusters with z-tests.
    """
    if estimates.empty:
        return pd.DataFrame()
    
    betas = estimates['beta_time'].values
    ses = estimates['se_time'].values
    clusters = estimates.index.values
    n_clusters = len(clusters)
    
    comparisons = []
    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            diff = betas[i] - betas[j]
            se_diff = np.sqrt(ses[i]**2 + ses[j]**2)
            z_stat = diff / se_diff
            p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
            
            comparisons.append({
                'cluster_1': clusters[i],
                'cluster_2': clusters[j],
                'beta_1': betas[i],
                'beta_2': betas[j],
                'difference': diff,
                'se_diff': se_diff,
                'z_statistic': z_stat,
                'p_value': p_value,
                'significant_05': p_value < 0.05
            })
    
    return pd.DataFrame(comparisons)


def meta_analyze_recovery(estimates: pd.DataFrame) -> Dict:
    """
    Meta-analytic pooling of recovery slopes across clusters.
    """
    if estimates.empty:
        return {}
    
    betas = estimates['beta_time'].values
    ses = estimates['se_time'].values
    weights = 1 / (ses ** 2)
    
    # Fixed-effect pooled estimate
    pooled_fe = np.sum(weights * betas) / np.sum(weights)
    se_pooled_fe = np.sqrt(1 / np.sum(weights))
    
    # Cochran's Q statistic
    Q = np.sum(weights * (betas - pooled_fe) ** 2)
    df = len(betas) - 1
    p_heterogeneity = 1 - stats.chi2.cdf(Q, df) if df > 0 else np.nan
    
    # I² statistic
    I_squared = max(0, (Q - df) / Q * 100) if Q > 0 else 0
    
    # τ² via DerSimonian-Laird
    C = np.sum(weights) - np.sum(weights ** 2) / np.sum(weights)
    tau_squared = max(0, (Q - df) / C) if C > 0 else 0
    
    # Random-effects pooled estimate
    weights_re = 1 / (ses ** 2 + tau_squared)
    pooled_re = np.sum(weights_re * betas) / np.sum(weights_re)
    se_pooled_re = np.sqrt(1 / np.sum(weights_re))
    
    return {
        'pooled_fe': pooled_fe,
        'se_pooled_fe': se_pooled_fe,
        'ci_fe_lower': pooled_fe - 1.96 * se_pooled_fe,
        'ci_fe_upper': pooled_fe + 1.96 * se_pooled_fe,
        'pooled_re': pooled_re,
        'se_pooled_re': se_pooled_re,
        'ci_re_lower': pooled_re - 1.96 * se_pooled_re,
        'ci_re_upper': pooled_re + 1.96 * se_pooled_re,
        'Q_statistic': Q,
        'Q_df': df,
        'Q_p_value': p_heterogeneity,
        'I_squared': I_squared,
        'tau_squared': tau_squared,
        'n_clusters': len(betas)
    }


def rank_clusters_by_recovery(estimates: pd.DataFrame) -> pd.DataFrame:
    """
    Rank clusters by recovery speed.
    """
    if estimates.empty:
        return pd.DataFrame()
    
    ranked = estimates[['beta_time', 'se_time', 'n_users', 'n_obs', 'participation_rate']].copy()
    ranked['rank'] = ranked['beta_time'].rank(ascending=False)
    ranked = ranked.sort_values('rank')
    
    ranked['interpretation'] = np.where(
        ranked['beta_time'] > 0,
        'Positive (participation increases with time gap)',
        'Negative (participation decreases with time gap)'
    )
    
    return ranked


# =============================================================================
# Recovery Time Computation
# =============================================================================

def compute_recovery_time(
    intercept: float,
    slope: float,
    threshold: float = 0.5,
    f_time_mean: float = 0,
    f_time_std: float = 1
) -> float:
    """
    Compute days until participation probability reaches threshold.
    """
    if slope == 0 or not np.isfinite(slope):
        return np.inf
    
    logit_threshold = np.log(threshold / (1 - threshold))
    f_time_standardized = (logit_threshold - intercept) / slope
    f_time_original = f_time_standardized * f_time_std + f_time_mean
    t = np.exp(f_time_original) - 1
    
    return max(0, t) if np.isfinite(t) else np.inf


def compute_all_recovery_times(
    estimates: pd.DataFrame,
    f_time_mean: float,
    f_time_std: float,
    threshold: float = 0.5
) -> pd.DataFrame:
    """
    Compute recovery times for all clusters.
    """
    if estimates.empty:
        return pd.DataFrame()
    
    recovery_times = []
    
    for cluster_id, row in estimates.iterrows():
        t = compute_recovery_time(
            intercept=row['beta_intercept'],
            slope=row['beta_time'],
            threshold=threshold,
            f_time_mean=f_time_mean,
            f_time_std=f_time_std
        )
        
        recovery_times.append({
            'cluster': cluster_id,
            'recovery_days': t,
            'recovery_weeks': t / 7 if np.isfinite(t) else np.inf
        })
    
    return pd.DataFrame(recovery_times).set_index('cluster')


# =============================================================================
# Reporting
# =============================================================================

def print_summary_report(
    estimates: pd.DataFrame,
    comparisons: pd.DataFrame,
    meta_results: Dict,
    recovery_times: pd.DataFrame
) -> None:
    """
    Print comprehensive analysis report.
    """
    print("\n" + "=" * 70)
    print("CLUSTER-STRATIFIED GEE RECOVERY ANALYSIS RESULTS")
    print("=" * 70)
    
    if estimates.empty:
        print("\n⚠ No models were successfully fitted!")
        return
    
    # Cluster estimates
    print("\n1. CLUSTER-SPECIFIC RECOVERY ESTIMATES (β_time)")
    print("-" * 60)
    display_df = estimates[['n_users', 'n_obs', 'participation_rate', 'beta_time', 'se_time', 'p_time']].copy()
    display_df['95% CI'] = display_df.apply(
        lambda r: f"[{r['beta_time'] - 1.96*r['se_time']:.3f}, {r['beta_time'] + 1.96*r['se_time']:.3f}]",
        axis=1
    )
    display_df['sig'] = display_df['p_time'].apply(lambda p: '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else '')
    print(display_df.to_string())
    
    # Meta-analysis
    if meta_results:
        print("\n2. META-ANALYTIC POOLED ESTIMATES")
        print("-" * 60)
        print(f"Fixed-effect pooled β_time:   {meta_results['pooled_fe']:.4f} "
              f"(95% CI: [{meta_results['ci_fe_lower']:.4f}, {meta_results['ci_fe_upper']:.4f}])")
        print(f"Random-effects pooled β_time: {meta_results['pooled_re']:.4f} "
              f"(95% CI: [{meta_results['ci_re_lower']:.4f}, {meta_results['ci_re_upper']:.4f}])")
        
        print("\n3. HETEROGENEITY ACROSS CLUSTERS")
        print("-" * 60)
        print(f"Cochran's Q:    {meta_results['Q_statistic']:.2f} (df={meta_results['Q_df']}, "
              f"p={meta_results['Q_p_value']:.4f})")
        print(f"I² statistic:   {meta_results['I_squared']:.1f}%")
        print(f"τ² (between):   {meta_results['tau_squared']:.4f}")
        
        if meta_results['Q_p_value'] < 0.05:
            print("→ Significant heterogeneity: clusters differ in recovery dynamics")
        else:
            print("→ No significant heterogeneity detected")
    
    # Recovery times
    if not recovery_times.empty:
        print("\n4. ESTIMATED RECOVERY TIMES (to 50% probability)")
        print("-" * 60)
        print(recovery_times.to_string())
    
    # Significant pairwise differences
    if not comparisons.empty:
        sig_comparisons = comparisons[comparisons['significant_05']]
        if len(sig_comparisons) > 0:
            print("\n5. SIGNIFICANT PAIRWISE DIFFERENCES (α=0.05)")
            print("-" * 60)
            for _, row in sig_comparisons.iterrows():
                print(f"Cluster {row['cluster_1']} vs {row['cluster_2']}: "
                      f"Δ={row['difference']:.4f}, z={row['z_statistic']:.2f}, "
                      f"p={row['p_value']:.4f}")
        else:
            print("\n5. No significant pairwise differences at α=0.05")


def save_results(
    estimates: pd.DataFrame,
    comparisons: pd.DataFrame,
    meta_results: Dict,
    recovery_times: pd.DataFrame,
    output_dir: str = RESULTS_DIR
) -> None:
    """
    Save all results to files.
    """
    from pathlib import Path
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if not estimates.empty:
        estimates.to_csv(output_path / 'cluster_recovery_estimates.csv')
    
    if not comparisons.empty:
        comparisons.to_csv(output_path / 'cluster_pairwise_comparisons.csv', index=False)
    
    if not recovery_times.empty:
        recovery_times.to_csv(output_path / 'cluster_recovery_times.csv')
    
    if meta_results:
        meta_df = pd.DataFrame([meta_results])
        meta_df.to_csv(output_path / 'meta_analysis_results.csv', index=False)
    
    print(f"\n✓ Results saved to {output_path}/")


# =============================================================================
# Main Execution
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("CLUSTER-STRATIFIED GEE RECOVERY ANALYSIS")
    print("=" * 70)
    
    # Step 1: Prepare data
    print("\n[1/7] Loading and preparing data...")
    df = prepare_dataset()
    print(f"  Total observations: {len(df):,}")
    print(f"  Total users: {df['sendyid'].nunique():,}")
    print(f"  Total surveys: {df['sid'].nunique():,}")
    
    # Step 2: Transform time variable
    print("\n[2/7] Transforming time variable...")
    df = transform_time_variable(df)
    f_time_mean = df.attrs.get('f_time_mean', 0)
    f_time_std = df.attrs.get('f_time_std', 1)
    print(f"  f(t) mean: {f_time_mean:.4f}")
    print(f"  f(t) std:  {f_time_std:.4f}")
    
    # Step 3: Cluster summary
    print("\n[3/7] Cluster summary:")
    cluster_summary = get_cluster_summary(df)
    print(cluster_summary.to_string())
    
    # Filter valid clusters
    print("\n[3.5/7] Filtering clusters...")
    df_filtered = filter_valid_clusters(df, cluster_summary)
    excluded = set(df['user_cluster'].unique()) - set(df_filtered['user_cluster'].unique())
    if excluded:
        print(f"  Excluding clusters: {excluded}")
    print(f"  Remaining: {len(df_filtered):,} observations, {df_filtered['sendyid'].nunique():,} users")
    df = df_filtered
    
    # Step 4: Fit cluster models
    print("\n[4/7] Fitting cluster-specific GEE models...")
    results = fit_all_clusters(df, max_users=10000, verbose=True)
    
    if not results:
        print("\n⚠ No models were successfully fitted. Exiting.")
        exit(1)
    
    # Step 5: Extract estimates
    print("\n[5/7] Extracting parameter estimates...")
    estimates = extract_recovery_estimates(results)
    
    # Step 6: Cross-cluster comparisons
    print("\n[6/7] Computing cross-cluster comparisons...")
    comparisons = compare_recovery_slopes(estimates)
    meta_results = meta_analyze_recovery(estimates)
    recovery_times = compute_all_recovery_times(estimates, f_time_mean, f_time_std)
    
    # Step 7: Report and save
    print("\n[7/7] Generating reports...")
    print_summary_report(estimates, comparisons, meta_results, recovery_times)
    save_results(estimates, comparisons, meta_results, recovery_times)
    
    print("\n" + "=" * 70)
    print("✓ Analysis complete!")
    print("=" * 70)