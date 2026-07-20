"""
Configuration settings for the Bachelor Thesis project.

This module contains all configuration constants including paths, model parameters,
feature definitions, and other settings used throughout the project.
"""

from pathlib import Path
from typing import Dict, List, Tuple

# =====================================
# Project Structure
# =====================================
PROJECT_ROOT: Path = Path(__file__).parent.parent

# Main directories
DATA_DIR: Path = PROJECT_ROOT / "data"
PLOTS_DIR: Path = PROJECT_ROOT / "Plots"
RESULTS_DIR: Path = PROJECT_ROOT / "Results"

# Data subdirectories
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MAPPINGS_DIR: Path = DATA_DIR / "mappings"
METRICS_DATA_DIR: Path = DATA_DIR / "metrics"

# Create output directories if they don't exist
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# Data Paths
# =====================================
# Mapping files
PLZ_MAPPING: Path = MAPPINGS_DIR / "PLZ_Kanton_Mapping.csv"
LOOKUP_VARS: Path = MAPPINGS_DIR / "lookup_vars.parquet"

# Raw data files
PANEL_TABLE: Path = RAW_DATA_DIR / "panel.csv"
FILLED_HISTORY_TABLE: Path = RAW_DATA_DIR / "filled_history.parquet"
SURVEY_TABLE: Path = RAW_DATA_DIR / "lookup_surveys.csv"
SURVEY_LOOKUP_TABLE: Path = RAW_DATA_DIR / "lookup_surveys_complete.parquet"

# Processed data files
PANEL_CLUSTERED: Path = PROCESSED_DATA_DIR / "panel_clustered.parquet"
SURVEYS_CLUSTERED: Path = PROCESSED_DATA_DIR / "surveys_clustered.parquet"

# Metrics files
SURVEY_CLUSTERING_METRICS: Path = METRICS_DATA_DIR / "surveys_metrics.parquet"
USER_CLUSTERING_METRICS: Path = METRICS_DATA_DIR / "user_gmm_metrics.parquet"

# =====================================
# Model Settings
# =====================================
# PCA Settings
USER_PCA_VARIANCE_THRESHOLD: float = 0.95
SURVEY_PCA_VARIANCE_THRESHOLD: int = 30

# GMM Settings
USER_GMM_MAX_K: int = 20  # Maximum number of clusters for users
USER_N_CLUSTERS: int = 9   # Set to None to search for optimal k based on BIC/Silhouette score
GMM_N_INIT: int = 10
GMM_COVARIANCE_TYPE: str = 'full'  # Options: 'tied', 'diag', 'spherical'
GMM_COVARIANCE_TYPE_SURVEYS: str = 'diag'  # Options: 'tied', 'diag', 'spherical'
GMM_SAMPLE_SIZE: int = 10000
GMM_REG_COVAR: float = 1e-3

# Survey Clustering Settings
SURVEY_K_MEANS_MAX: int = 20
SURVEY_N_CLUSTERS: int = 10  # Set to None to rerun testing

# =====================================
# Feature Definitions
# =====================================
# User Clustering Features
USER_NUMERICAL_FEATURES: List[str] = [
    'gebjahr',
    'response_rate',
    'days_since_last',
    'total_participations',
    'participations_90d',
    'completion_rate',
    'panel_age_days',
    'median_response_delay_hours',
]

USER_CATEGORICAL_FEATURES: List[str] = [
    'gender',
    'edu',
    'lang',
]

# Survey Clustering Features
SURVEY_NUMERICAL_FEATURES: List[str] = [
    'dropouts',
    'completions',
    'dropout_rate',
    'subscribed_count',
    'unsubscribed_count',
    'amount_of_invites',
    'amount_of_submits',
    'response_rate',
    'launchdate_year',
    'launchdate_day_of_year'
]

SURVEY_CATEGORICAL_FEATURES: List[str] = ['launchdate_time_of_day']

SURVEY_UNUSED_FEATURES: List[str] = [
    'datecreated',
    'npages',
    'title',
    'description',
    'raw_time_until_completion',
    'formatted_median_completion_time',
    'launchdate',
    'survey_text'
]

SURVEY_EMBEDDED_FEATURES: List[str] = ['text_embedding']

SURVEY_IDENTIFIER_COLS: List[str] = ['sid', 'db', 'token_tbl', 'survey_tbl', 'processed_tbl']

# =====================================
# Constants and Mappings
# =====================================
INACTIVITY_THRESHOLD: int = 547  # 1.5 years in days
APPLY_INACTIVITY_FILTER: bool = True  # Set False to reproduce pre-filter results

LAUNCHDATE_TIME_OF_DAY_MAPPING: Dict[str, Tuple[int, int]] = {
    'morning': (5, 12),
    'lunch': (12, 14),
    'afternoon': (14, 17),
    'evening': (17, 21),
    'night': (21, 5)
}

# =====================================
# AI-Optimized ML Workflow Settings
# =====================================
# Phase 0: Preprocessing
ML_PCA_VARIANCE_THRESHOLD: float = 0.9  # PCA variance for categorical & embeddings
ML_EMBEDDINGS_MODEL: str = "BAAI/bge-m3"  # Sentence transformer model
ML_EMBEDDINGS_BATCH_SIZE: int = 32  # Batch size for embedding generation

# Phase 1: K Selection
ML_K_RANGE: range = range(4, 11)  # K range for optimal selection
ML_GMM_COVARIANCE: str = "diag"  # GMM covariance type for surveys
ML_GMM_MAX_ITER: int = 300  # Maximum iterations for GMM fitting
ML_RESPONSE_RATE_VARIANCE_THRESHOLD: float = 0.01  # Sanity check threshold

# Phase 2 & 3: Stability Analysis
ML_STABILITY_ITERATIONS: int = 300  # Number of bootstrap iterations
ML_HOLDOUT_FRACTION: float = 0.1  # Fraction of data to hold out (10%)
ML_CONSISTENCY_THRESHOLD_GOOD: float = 0.75  # High confidence threshold
ML_CONSISTENCY_THRESHOLD_CAUTION: float = 0.6  # Caution threshold
ML_STABILITY_SCORE_GOOD: float = 0.8  # Good stability threshold

# Phase 4: Feature Importance
ML_DISCRIMINANT_EPSILON: float = 1e-6  # Regularization for variance ratio
ML_REPRESENTATIVE_SURVEYS: int = 5  # Surveys closest to each centroid

# Phase 5: Downstream Validation
ML_CV_FOLDS: int = 5  # Cross-validation folds
ML_PREDICTION_IMPROVEMENT_THRESHOLD: float = 0.05  # R² improvement threshold (%)

# =====================================
# Response Prediction Pipeline
# =====================================
# Data filtering
SURVEY_RESPONSE_RATE_MIN: float = 0.1      # Min survey-level response rate to include
SURVEY_RESPONSE_RATE_MAX: float = 0.8      # Max survey-level response rate to include
SURVEY_MIN_INVITES: int = 100               # Min invitations per survey to include
RAMP_UP_THRESHOLD: int = 3                  # Min prior invitations before including a user in fold

# Sliding window validation
WINDOW_SIZE_MONTHS: int = 6                 # Training window size in months, default: 6
TEST_SIZE_MONTHS: int = 3                   # Test window size in months, default: 3
STRIDE_MONTHS: int = 3                      # Stride between successive windows (months), default: 3

# Feature engineering
IMPUTATION_STRATEGY: str = 'median'        # Strategy for missing value imputation ('median'/'mean'/'zero')

# Random Forest hyperparameters
RF_N_ESTIMATORS: int = 500
RF_MAX_DEPTH: int = 10                     # Default at 10
RF_MIN_SAMPLES_LEAF: int = 20
RF_MAX_FEATURES: str = 'log2'              # Number of features to consider when looking for the best split ( 'sqrt' | 'log2' | None | int - exact value of features)
RF_CLASS_WEIGHT: str = 'balanced'
RF_IMPORTANCE_METHOD: str = 'impurity'     # 'impurity' (MDI) or 'permutation'

# Symbolic Regression (PySR) — set USE_SYMBOLIC_REGRESSION=True to enable
USE_SYMBOLIC_REGRESSION: bool = False
SR_MAX_FEATURES: int = 15                   # Top-N RF-important features fed to SR
SR_POPULATION_SIZE: int = 1000
SR_NITERATIONS: int = 40
SR_MAX_COMPLEXITY: int = 20

# Performance score feature (weighted rolling participation rate)
INCLUDE_PERFORMANCE_FEATURE: bool = False    # Set False to drop pit_performance_score from the feature matrix entirely
PERFORMANCE_FEATURE_ONLY: bool = False      # Set True to train with pit_performance_score as the sole feature (baseline)
PERFORMANCE_WINDOW_SIZE: int = 6           # Number of prior invitations to look back
PERFORMANCE_DECAY: str = 'log'             # Decay function: 'log' | 'exp' | 'linear' | 'uniform' | 'harmonic'
PERFORMANCE_EXP_ALPHA: float = 0.7         # Exponential decay factor (only used when PERFORMANCE_DECAY='exp')

# Pre-computed performance score from filled_history (computed by the Dagster pipeline)
# When True, the stored 'performance' column is shifted by 1 per user (sorted by invitedate)
# to make it point-in-time safe, instead of recomputing from scratch.
# Ignored when INCLUDE_PERFORMANCE_FEATURE=False.
USE_PRECOMPUTED_PERFORMANCE: bool = False
PERFORMANCE_SCORE_COL: str = 'performance'  # Column name in filled_history

# Evaluation
EVALUATION_THRESHOLD: float = 0.5          # Decision threshold for binary classification
FALLBACK_SCORE: float = 0.5                # Score returned when prediction is not possible
BOOTSTRAP_N_SAMPLES: int = 500             # Bootstrap resamples for AUC CI and comparison delta CI
PERMUTATION_N_SAMPLES: int = 1000          # Label permutations for the randomisation significance test

# Hyperparameter tuning
TUNING_STRATEGY: str = 'random'            # 'grid', 'random', or 'bayesian'
TUNING_BUDGET: int = 20                    # Number of parameter combinations to try, default: 20

# Results directory for prediction pipeline
PREDICTION_RESULTS_DIR: Path = RESULTS_DIR / "response_prediction"
PREDICTION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Raw data paths needed by the prediction pipeline
CATEGORIZED_SURVEYS_TABLE: Path = RAW_DATA_DIR / "categorized_surveys.csv"
