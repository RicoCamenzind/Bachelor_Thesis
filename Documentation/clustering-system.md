# Clustering System Documentation

## Overview

The clustering system implements a comprehensive 5-phase AI-optimized clustering workflow for both survey and user data. It uses Gaussian Mixture Models (GMM) with configurable feature engineering conditions to find optimal cluster structures.

## Architecture

### Core Components

1. **ClusteringPipeline** (`src/clustering/pipeline.py`)
   - Main orchestrator implementing the 5-phase workflow
   - Supports both survey and user clustering via entity_type parameter

2. **Preprocessors**
   - **SurveyPreprocessor** (`src/preprocessing/survey_preprocessing_ml.py`)
   - **UserPreprocessor** (`src/preprocessing/user_preprocessing_ml.py`)
   - Handle feature engineering and condition matrix assembly

3. **Utilities** (`src/clustering/cluster_utils.py`)
   - Shared functions for preprocessing, PCA, evaluation, and visualization

## 5-Phase Workflow

### Phase 0: Preprocessing (Feature Engineering)
**Purpose**: Create multiple feature condition matrices for comparative clustering

**Survey Conditions (5)**:
1. **condition_1**: Numerical features only (baseline)
   - 10 standardized numerical features
2. **condition_2**: Numerical + Title PCA
   - Numerical + PCA-reduced title embeddings (~88 features)
3. **condition_3**: Numerical + Description PCA
   - Numerical + PCA-reduced description embeddings (~88 features)
4. **condition_4**: Numerical + Title + Description PCA
   - All features combined (~169 features)
5. **condition_5**: All features with noise reduction
   - PCA applied to condition_4 (~18 components explaining 95% variance)

**User Conditions (3)**:
1. **condition_1**: Numerical features only
   - 10 standardized numerical features
2. **condition_2**: Numerical + Categorical PCA
   - Numerical + PCA-reduced categorical features (465 features total)
3. **condition_3**: All features with noise reduction
   - PCA applied to condition_2 (~35 components explaining 95% variance)

### Phase 1: K Selection
**Purpose**: Find optimal number of clusters (K) for each condition

**Process**:
- Test K values in configured range (default: 4–10, i.e., `range(4, 11)`)
- Fit GMM for each K on each condition
- Evaluate using configured metric (default: BIC)

**Metrics**:
- **BIC** (Bayesian Information Criterion): Penalizes model complexity, lower is better
- **AIC** (Akaike Information Criterion): Similar to BIC but less penalty
- **Silhouette Score**: Measures cluster separation/cohesion (higher better)
- **Davies-Bouldin Index**: Measures cluster similarity (lower better)

### Phase 2: Stability Analysis A (Co-clustering)
**Purpose**: Assess clustering stability via bootstrap resampling

**Process**:
- 300 bootstrap iterations (configurable)
- For each iteration: sample 90% of data, fit GMM, predict on full dataset
- Build co-clustering matrix tracking how often pairs are clustered together
- Calculate stability score: mean of max(p, 1-p) where p is co-clustering probability

**Stability Score**: 0.0-1.0 (higher = more stable)

### Phase 3: Stability Analysis B (Held-out Consistency)
**Purpose**: Assess clustering consistency on unseen data

**Process**:
- Train GMM on 90% of data
- Predict clusters for held-out 10%
- Measure consistency between training and held-out predictions
- Calculate adjusted rand index and other consistency metrics

### Phase 4: Feature Importance (Discriminant Analysis)
**Purpose**: Identify which features drive cluster differences

**Process**:
- For each condition, fit GMM at optimal K
- Calculate discriminant ratios: between-cluster variance / within-cluster variance
- Rank features by their ability to discriminate between clusters
- Visualize feature importance heatmaps

### Phase 5: Downstream Validation
**Purpose**: Test clustering utility for prediction tasks

**Process**:
- Use cluster assignments as features in regression model
- Predict target variable (e.g., response_rate for surveys)
- Measure R² improvement over baseline (no clustering)
- Perform 5-fold cross-validation

## Models and Algorithms

### Gaussian Mixture Model (GMM)
**Library**: `sklearn.mixture.GaussianMixture`

**Parameters**:
- `n_components`: Number of clusters (K)
- `covariance_type`: 'diag' (diagonal covariance matrix)
- `max_iter`: 300 (maximum EM iterations)
- `n_init`: 10 (random initializations)
- `reg_covar`: 1e-3 (covariance regularization)
- `random_state`: Fixed for reproducibility

**Assumptions**:
- Data follows mixture of Gaussian distributions
- Clusters have elliptical shapes (diagonal covariance)
- Suitable for soft clustering (membership probabilities)

### Principal Component Analysis (PCA)
**Library**: `sklearn.decomposition.PCA`

**Parameters**:
- `n_components`: None (explained variance threshold) or 0.95
- `random_state`: Fixed for reproducibility

**Usage**:
- **Categorical Features**: One-hot encoded → PCA → reduced dimensions
- **Text Embeddings**: 1024D embeddings → PCA → ~81 components (90% variance)
- **Noise Reduction**: Full feature matrix → PCA → components explaining 95% variance

**Scaling**: All features standardized with `StandardScaler` before PCA

### StandardScaler
**Library**: `sklearn.preprocessing.StandardScaler`

**Process**: (X - mean) / std for each feature

**Applied to**: All numerical features before clustering

### OneHotEncoder
**Library**: `sklearn.preprocessing.OneHotEncoder`

**Process**: Convert categorical variables to binary vectors

**Applied to**: Categorical features before PCA reduction

## Key Functions

### ClusteringPipeline Class

#### `__init__(entity_type, **kwargs)`
Initialize pipeline for survey or user clustering.

**Parameters**:
- `entity_type`: 'survey' or 'user'
- `k_range`: Range of K values to test (default: `range(4, 11)`, i.e., 4–10)
- `stability_iterations`: Bootstrap iterations (default: 300)
- `holdout_fraction`: Fraction held out (default: 0.1)
- `k_selection_metric`: Metric for K selection ('bic', 'aic', 'silhouette', 'davies_bouldin')
- `stability_tolerance`: Tolerance for condition selection (default: 0.02)
- `tiebreaker_metric`: Metric for breaking ties ('bic', 'aic', 'silhouette', 'davies_bouldin')
- `sample_size`: Optional subsampling for large datasets
- `downstream_target`: Target for validation (default: 'response_rate')

#### `run_full_pipeline(conditions, data, visualize=True)`
Execute complete 5-phase workflow.

**Parameters**:
- `conditions`: Dict of condition matrices from preprocessor
- `data`: DataFrame with raw features
- `visualize`: Generate plots (default: True)

#### `phase_1_k_selection(conditions)`
Find optimal K for each condition using configured metric.

#### `phase_2_stability_coclustering(conditions)`
Assess clustering stability via co-clustering analysis.

#### `phase_3_stability_heldout(conditions)`
Assess clustering consistency on held-out data.

#### `phase_4_feature_importance(conditions, data)`
Analyze which features drive cluster differences.

#### `phase_5_downstream_validation(data, conditions)`
Test clustering utility for prediction tasks.

### Preprocessor Classes

#### SurveyPreprocessor
**Methods**:
- `preprocess_numerical(df)`: Standardize numerical features
- `preprocess_embeddings(df, column, prefix)`: Generate and reduce embeddings
- `assemble_condition_matrices(df)`: Create 5 condition matrices

#### UserPreprocessor
**Methods**:
- `preprocess_numerical(df)`: Standardize numerical features
- `preprocess_categorical(df)`: Encode and reduce categorical features
- `assemble_condition_matrices(df)`: Create 3 condition matrices

### Utility Functions (cluster_utils.py)

#### `handle_missing_values(df, numerical_features, categorical_features, **kwargs)`
Handle missing values in features.

**Parameters**:
- `numerical_strategy`: 'median' or 'mean' (default: 'median')
- `categorical_fill`: Fill value for categorical (default: 'Unknown')

#### `encode_categorical(df, categorical_features, encoders=None)`
Encode categorical features with LabelEncoder.

#### `scale_features(X, scaler=None)`
Standardize features with StandardScaler.

#### `analyze_correlations(X_scaled, feature_columns, threshold=0.7)`
Analyze feature correlations before PCA.

#### `apply_pca(X, n_components=None, variance_threshold=0.95)`
Apply PCA with variance threshold.

## Configuration

### Settings (config/settings.py)

**Feature Lists**:
- `SURVEY_NUMERICAL_FEATURES`: 10 numerical survey features
- `SURVEY_CATEGORICAL_FEATURES`: Categorical survey features
- `USER_NUMERICAL_FEATURES`: 10 numerical user features
- `USER_CATEGORICAL_FEATURES`: Categorical user features

**ML Parameters**:
- `ML_K_RANGE`: range(4, 11)
- `ML_STABILITY_ITERATIONS`: 300
- `ML_HOLDOUT_FRACTION`: 0.1
- `ML_PCA_VARIANCE_THRESHOLD`: 0.9 (for embeddings/categorical)
- `USER_PCA_VARIANCE_THRESHOLD`: 0.95 (for noise reduction)

**GMM Settings**:
- `GMM_COVARIANCE_TYPE`: 'diag'
- `GMM_MAX_ITER`: 300
- `GMM_N_INIT`: 10
- `GMM_REG_COVAR`: 1e-3

## Assumptions and Limitations

### Data Assumptions
- **Numerical Features**: Continuous, can be standardized
- **Categorical Features**: Can be one-hot encoded
- **Text Features**: Pre-computed embeddings available
- **Missing Values**: Can be imputed (median for numerical, 'Unknown' for categorical)

### Model Assumptions
- **GMM**: Data follows Gaussian mixture distribution
- **PCA**: Linear dimensionality reduction appropriate
- **Stability**: Bootstrap resampling provides reliable stability estimates

### Performance Considerations
- **Large Datasets**: Automatic subsampling for stability analysis (>10K samples)
- **Memory**: PCA reduces dimensionality for computational efficiency
- **Time**: 300 bootstrap iterations can be time-intensive

### Limitations
- **GMM Covariance**: Fixed to 'diag' (diagonal covariance, not spherical)
- **K Range**: Configured as `range(4, 11)` — searches K = 4–10
- **Metrics**: Selection limited to BIC/AIC/Silhouette/Davies-Bouldin
- **Validation**: Requires suitable downstream target variable

## Output Artifacts

### Files Generated
- **Clustered Data**: `{entity}_clustered.parquet` with cluster assignments
- **Metrics**: `{entity}_metrics.parquet` with evaluation metrics
- **Preprocessors**: Pickled scaler/encoder/PCA objects
- **Plots**: Phase-specific visualizations in `Plots/{entity}_clustering/`

### Result Attributes
- `winning_condition`: Best performing condition matrix
- `winning_k`: Optimal number of clusters
- `winning_gmm`: Trained GMM model
- `selection_reason`: Why this condition was selected

## Usage Examples

### Survey Clustering
```python
from src.preprocessing.survey_preprocessing_ml import SurveyPreprocessor
from src.clustering.pipeline import ClusteringPipeline

# Preprocess data
preprocessor = SurveyPreprocessor()
conditions = preprocessor.preprocess_and_save(df_surveys)

# Run clustering
pipeline = ClusteringPipeline('survey')
pipeline.run_full_pipeline(conditions, df_surveys)
```

### User Clustering
```python
from src.preprocessing.user_preprocessing_ml import UserPreprocessor
from src.clustering.pipeline import ClusteringPipeline

# Preprocess data
preprocessor = UserPreprocessor()
conditions = preprocessor.preprocess_and_save(df_users)

# Run clustering
pipeline = ClusteringPipeline('user')
pipeline.run_full_pipeline(conditions, df_users)
```

## Dependencies

### Core Libraries
- `scikit-learn`: GMM, PCA, preprocessing, metrics
- `pandas`, `numpy`: Data manipulation
- `matplotlib`, `seaborn`: Visualization
- `sentence-transformers`: Text embeddings (surveys only)

### Configuration Files
- `config/settings.py`: All hyperparameters and feature lists
- Environment variables for paths and thresholds

## Troubleshooting

### Common Issues
1. **Memory Errors**: Reduce `ML_STABILITY_ITERATIONS` or increase subsampling
2. **Poor Clustering**: Check feature quality and consider different conditions
3. **Low Stability**: May indicate no clear cluster structure in data
4. **Validation Failures**: Ensure downstream target exists and is suitable

### Performance Tuning
- **Speed**: Reduce stability iterations or use larger subsampling
- **Memory**: Increase PCA variance thresholds for more aggressive reduction
- **Accuracy**: Adjust K range or try different selection metrics