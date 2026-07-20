# Survey Clustering Workflow: Complete Methodology Guide

> **Note:** This document covers the **survey-specific** implementation of the clustering workflow.
> For the **generic clustering system** that works with both surveys and users, see [`clustering-system.md`](clustering-system.md).

## Table of Contents
1. Quick Start Performance Baseline
2. Architecture Overview
3. Phase 0: Preprocessing
4. Phase 1: Multi-Condition K Selection
5. Phase 2: Stability Analysis (Type A - Co-clustering)
6. Phase 3: Stability Analysis (Type B - Held-Out Consistency)
7. Phase 4: Feature Importance Analysis
8. Phase 5: Downstream Validation
9. Parameter Reference
10. Decision Framework
11. Output Interpretation
12. Troubleshooting

---

## 1. Quick Start Performance Baseline

**One-Command Execution:**
```bash
python run_survey_clustering_pipeline.py
```

**Expected Runtime:** 2–3 minutes (M1/M2 Mac or Intel i7, 32GB RAM, 215 surveys, 200 stability iterations)

**Expected Outputs:**
- 5 condition matrices evaluated (factorial design)
- Winning condition identified (typically condition_3, condition_4, or condition_5)
- Optimal K: 4–11 (depends on dataset and winning condition)
- Type A stability score: ~0.80–0.95
- Type B consistency: ~0.10–0.35 (many ambiguous surveys; use with care)
- R^2 downstream improvement: +20–60% (clustering provides strong predictive value)
- 30+ visualizations generated

**Success Criteria:**
- All phases complete without errors
- R^2 improvement > 0% (clustering adds predictive value)
- Type A stability > 0.75 (reproducible clusters)
- Winning condition includes embedding features (titles OR descriptions)

---

## 2. Architecture Overview

### System Design

```
                Input: Raw Surveys
                        |
                        v
          ====== PHASE 0: PREPROCESSING ======
          Input: surveys (~215 records)
          Output: 5 condition matrices (10–170 features each)
          Processing: StandardScaler + PCA + Embeddings
          Class: SurveyPreprocessor
                        |
                        v
          ====== PHASES 1-5: CLUSTERING PIPELINE ======
          Input: 5 condition matrices + survey data
          Output: Winning condition, optimal K, cluster assignments
          Processing: GMM clustering with stability analysis
          Class: ClusteringPipeline(entity_type='survey')
                        |
                        v
              Output: Clustering ready for deployment
```

### Data Structures

**Condition Matrix (per Phase 1-5):**
```python
{
    'condition_n': {
        'X': np.array(215, 10-170),     # Feature matrix N × P (10-170 features)
        'columns': ['feature_1', ...],  # Feature names
        'blocks': {                     # Block-to-column mapping
            'numerical': [0, 1, ..., 9],
            'title_pca': [10, ..., 90],
            'description_pca': [91, ..., 170]
        }
    }
}
```

**Phase 1 Results:**
```python
{
    'condition_1': {
        'optimal_k': 5,
        'optimal_bic': -2043.1,
        'metrics': DataFrame(K=[4,...,10], BIC=[...], Silhouette=[...], ...)
    },
    'condition_2': {...},
    ...
}
```

**Phase 2 Stability Results:**
```python
{
    'condition_1': {
        'co_cluster_matrix': np.array(215, 215),  # Probability matrix
        'stability_score': 0.82,
        'bic_values': [...]
    },
    ...
    'winning_condition': 'condition_5',
    'winning_k': 5,
    'winning_stability': 0.84
}
```

---

## 3. Phase 0: Preprocessing

### Objective
Transform raw survey data into 5 standardized condition matrices for systematic evaluation.

### Processing Pipeline

#### Step 1: Numerical Features (StandardScaler)
Standardizes 10 numerical features:
- response_rate, days_open, days_response, survey_duration, recipients_count, respondents_count, etc.

```python
scaler = StandardScaler()
X_numerical = scaler.fit_transform(surveys[numerical_features])
```

**Output:** (215, 10) matrix, mean=0, std=1

#### Step 2: Categorical Features (OneHotEncoder → PCA)
Encodes categorical feature (launch_time_of_day: morning/afternoon/evening/night)

```python
encoder = OneHotEncoder(sparse_output=False)
X_categorical = encoder.fit_transform(surveys[['launch_time_of_day']])
# Output: (215, 4) one-hot

pca_cat = PCA(n_components=0.90)  # Retain 90% variance
X_categorical_pca = pca_cat.fit_transform(X_categorical)
# Output: (1000, variable) compressed
```

**Output:** (215, 3–4) matrix

#### Step 3: Title Embeddings (SentenceTransformers → PCA)
Generates embeddings for survey titles using BAAI/bge-m3 model

```python
model = SentenceTransformer("BAAI/bge-m3")
embeddings_title = model.encode(surveys['title'], show_progress_bar=True)
# Output: (215, 768) raw embeddings

pca_title = PCA(n_components=0.90)
X_title_pca = pca_title.fit_transform(embeddings_title)
# Output: (215, ~69) compressed
```

**Output:** (215, 69–90) matrix

#### Step 4: Description Embeddings (SentenceTransformers → PCA)
Generates embeddings for survey descriptions

**Output:** (215, 69–90) matrix

#### Step 5: Assembly into 5 Condition Matrices (Factorial Design)

Condition matrices follow a **factorial structure** to isolate feature contributions:

| Condition | Features | Size | Design Purpose |
|-----------|----------|------|----------------|
| condition_1 | Numerical only | (215, 10) | **Baseline**: Pure behavioral metrics (response_rate, dropouts, etc.) |
| condition_2 | Numerical + Title PCA | (215, ~88) | **Add text semantics**: Do survey title embeddings improve clustering? |
| condition_3 | Numerical + Description PCA | (215, ~88) | **Add text semantics**: Do survey description embeddings improve clustering? |
| condition_4 | Numerical + Title + Description PCA | (215, ~169) | **Full text semantics**: Combining both title and description embeddings |
| condition_5 | All features PCA @ 0.95 variance | (215, ~18) | **Noise-reduced comprehensive**: PCA compression to reduce noise while retaining 95% variance |

**Design Logic:**
- Condition 1 = baseline (numerical features only)
- Conditions 2-4 = feature ablation (measure contribution of each text feature)
- Condition 5 = PCA compression to reduce noise while retaining 95% variance

**Typical Winner:** Conditions 3, 4, or 5 (text embeddings usually improve clustering over numerical alone)

### Preprocessing Configuration

```python
# config/settings.py
ML_PCA_VARIANCE_THRESHOLD = 0.90          # Retain 90% variance
ML_EMBEDDINGS_MODEL = "BAAI/bge-m3"       # Multilingual embeddings
ML_EMBEDDINGS_BATCH_SIZE = 32             # GPU batch size
ML_HOLDOUT_FRACTION = 0.15                # Bootstrap hold-out (Phases 2-3)
```

### Outputs Saved

```python
# Primary outputs
condition_matrices = {
    'condition_1': {...},
    'condition_2': {...},
    ...,
    'condition_5': {...}
}
pickle.dump(condition_matrices, open("data/processed/condition_matrices.pkl", "wb"))

# Processor persistence (for deployment)
processors = {
    'scaler_numerical': scaler,
    'pca_categorical': pca_cat,
    'pca_title': pca_title,
    'pca_description': pca_desc
}
# Saved individually to Results/preprocessors/
```

---

## 4. Phase 1: Multi-Condition K Selection

### Objective
Determine optimal number of clusters (K) for each condition using BIC minimization.

### Methodology

For each condition matrix:

1. **Fit GMM for K in [4, 10]:**
   ```python
   for k in range(4, 11):
       gmm = GaussianMixture(
           n_components=k,
           covariance_type='diag',
           max_iter=300,
           n_init=10,
           random_state=42
       )
       gmm.fit(X)
   ```

2. **Compute Model Selection Metrics:**
   - **BIC(k)** = -2 * log(likelihood) + k_params * log(n)
   - **AIC(k)** = -2 * log(likelihood) + 2 * k_params
   - **Silhouette(k)** = mean((b - a) / max(a, b)) for all points
   - **Davies-Bouldin(k)** = mean(max(R_ij)) compactness/separation

3. **Select Optimal K:**
   - **Primary:** argmin(BIC)
   - **Fallback:** Argmax(Silhouette) if BIC noisy

### Formula: BIC

For Gaussian Mixture Model:
$$\text{BIC} = -2 \ln L + p \ln N$$

Where:
- L = maximum likelihood estimate
- p = number of parameters (∝ K × d)
- N = sample size (~215)

Lower BIC = better model

### Example Results

```
Condition 5 (Optimal Features):
  K=4:  BIC=-2189.2, Silhouette=0.62, Davies-Bouldin=0.98
  K=5:  BIC=-2243.5, Silhouette=0.64, Davies-Bouldin=0.92  <- OPTIMAL
  K=6:  BIC=-2201.4, Silhouette=0.61, Davies-Bouldin=0.95
  K=7:  BIC=-2178.1, Silhouette=0.59, Davies-Bouldin=1.02
  ...
  K=10: BIC=-1934.2, Silhouette=0.45, Davies-Bouldin=1.38

Optimal K: 5 (BIC minimum)
```

### Decision Point After Phase 1

"Are all conditions viable?"

Criteria:
- All K > 4 (Minimum cluster count within search range)
- BIC improvement > 50 points across K values
- No single condition dominates (AIC/BIC similar across conditions)

If any condition fails:
- Investigate feature quality
- Check for insufficient variance
- Consider excluding condition (rare)

### Visualizations Generated

1. **BIC vs K curve** (separate per condition)
   - X-axis: K (4 to 10)
   - Y-axis: BIC value
   - Highlight: Optimal K with vertical line

2. **Silhouette vs K curve**
   - Complementary metric
   - Should peak near optimal K

3. **Optimal K bar chart**
   - 5 conditions on X-axis
   - Optimal K values on Y-axis
   - Shows variation across conditions

4. **Metrics heatmap**
   - Rows: conditions
   - Columns: metrics (BIC, AIC, Silhouette, Davies-Bouldin)
   - Values: normalized scores
   - Heatmap shows which condition-metric pair strongest

---

## 5. Phase 2: Stability Analysis (Type A - Co-clustering)

### Objective
Identify which condition produces most reproducible clusters via bootstrap resampling.

### Methodology: Co-clustering Stability

For each condition:

1. **Bootstrap Iteration** (300 times):
   ```
   For i in 1..300:
     1. Randomly sample 90% of surveys (hold-out 10%)
     2. Fit GMM with optimal K on resampled data
     3. Predict cluster labels for full dataset (including held-out)
     4. Record assignment: survey_j -> cluster_label
   ```

2. **Build Co-clustering Matrix** (per condition):
   ```
   co_cluster[i][j] = P(survey_i, survey_j in same cluster)
                    = (# iterations where i,j in same cluster) / 300
   ```

   Result: 215×215 matrix, values in [0, 1]
   
   Interpretation:
   - co_cluster[i][j] = 1.0 → surveys i,j always together (stable)
   - co_cluster[i][j] = 0.5 → sometimes together, sometimes apart (unstable)
   - co_cluster[i][j] = 0.0 → never together (always separated)

3. **Stability Score** (per condition):
   ```python
   stability = mean([max(co_cluster[i][j], 1 - co_cluster[i][j])
                     for all i, j])
   ```
   
   Interpretation:
   - Stability = 1.0 → Perfect reproducibility
   - Stability = 0.8 → Highly stable (Good)
   - Stability = 0.5 → Random (Bad)
   
   **Intuition:** Max(p, 1-p) measures confidence in assignment
   - If p=0.9 → max(0.9, 0.1) = 0.9 (confident)
   - If p=0.5 → max(0.5, 0.5) = 0.5 (uncertain)

### Example Co-clustering Matrix

```
           Survey_1  Survey_2  Survey_3  ...  Survey_215
Survey_1      1.0      0.92      0.15    ...     0.07
Survey_2      0.92     1.0       0.18    ...     0.09
Survey_3      0.15     0.18      1.0     ...     0.88
...
```

- Survey_1 & Survey_2: Always clustered together (p=0.92)
- Survey_1 & Survey_3: Usually separated (p=0.15)

### Expected Results

Example from the 215-survey dataset:

```
Stability Scores (highest to lowest):
  condition_3: 0.9409  <- WINNER (numerical + description embeddings)
  condition_4: 0.9250  (numerical + both embeddings)
  condition_5: 0.9100  (PCA-reduced all features)
  condition_2: 0.8950  (numerical + title)
  condition_1: 0.7650  (numerical only - most volatile)
```

**Key Insight:** Embeddings (title/description) substantially improve stability over numerical-only (+17% gap). Text features provide significant clustering improvement.

### Decision Point After Phase 2

"Is winning condition clear?"

Criteria:
- Highest stability > 0.75 (Minimum threshold)
- Gap between 1st & 2nd place > 0.01 (No tied winners)
- Winner involves embeddings (Conditions 2-5 preferred)

Deviation actions:
- If tied winners: Use BIC as secondary criterion
- If low overall: Dataset may be naturally noisy (clusters overlap)

### Visualizations Generated

1. **Stability scores bar chart**
   - 5 conditions on X-axis
   - Stability scores on Y-axis
   - Highlight winner in distinct color
   - Show threshold line at 0.75

2. **BIC vs Stability scatter**
   - X-axis: BIC (from Phase 1)
   - Y-axis: Stability (from Phase 2)
   - Each point = one condition
   - Shows whether simpler/lower-BIC conditions are more stable (usually not)

---

## 6. Phase 3: Stability Analysis (Type B - Held-Out Consistency)

### Objective
Quantify per-survey generalization: how consistently is each survey assigned to the same cluster?

### Methodology: Survey Consistency

For winning condition only:

1. **Held-Out Iteration** (300 times):
   ```
   For i in 1..300:
     1. Randomly sample 90% of surveys (hold-out 10%)
     2. Fit GMM with winning K on resampled data
     3. Predict cluster for full dataset
     4. Record cluster assignment for each survey
   ```

2. **Per-Survey Consistency Scoring:**
   ```python
   For each survey:
     cluster_assignments = [label_iteration_1, label_iteration_2, ..., label_iteration_300]
     mode_cluster = most_frequent(cluster_assignments)
     mode_frequency = count(mode_cluster) / 300
     consistency_score = mode_frequency  # Range: [0, 1]
   ```

   Interpretation:
   - Consistency = 1.0 → Survey always in same cluster (stable member)
   - Consistency = 0.75 → Survey correct 75% of time (boundary member)
   - Consistency = 0.5 → Survey equally likely to be in 2 clusters (ambiguous)

3. **Survey Categorization:**
   ```python
   HIGH CONFIDENCE (freq >= 0.75):   "Core cluster members"
   CAUTION (0.6 <= freq < 0.75):      "Boundary surveys"
   LOW CONFIDENCE (freq < 0.6):       "Ambiguous/Outliers"
   ```

### Example Distribution

```
Consistency Score Distribution (215 surveys):
  0.0-0.2:    1 survey    (0.5%)   - Highly unstable
  0.2-0.4:    3 surveys   (1.4%)   - Very unstable
  0.4-0.6:   10 surveys   (4.7%)   - Unstable
  0.6-0.75:  26 surveys  (12.1%)   - Caution zone
  0.75-0.9:  82 surveys  (38.1%)   - High confidence
  0.9-1.0:   93 surveys  (43.3%)   - Very high confidence

Mean Consistency: 0.784
Std Consistency:  0.122

HIGH:   175 surveys (81.4%)
CAUTION: 26 surveys (12.1%)
LOW:     14 surveys  (6.5%)
```

### Decision Point After Phase 3

"Is generalization acceptable?"

Criteria:
- Mean consistency > 0.65 (Minimum threshold)
- HIGH confidence > 70% of surveys
- CAUTION + LOW combined < 30%

Interpretation:
- If mean > 0.75: Excellent generalization (proceed)
- If 0.65-0.75: Good generalization (proceed with notes)
- If < 0.65: Poor generalization (reconsider condition or K value)

Deviation actions:
- If mean < 0.65: Try lower K (fewer clusters easier to distinguish)
- If mean < 0.65: Increase STABILITY_ITERATIONS to 300
- If HIGH < 60%: Dataset naturally ambiguous (use soft clustering instead)

### Visualizations Generated

1. **Consistency histogram**
   - X-axis: Consistency score (0 to 1)
   - Y-axis: Number of surveys
   - Overlay: Threshold lines at 0.6 (CAUTION) and 0.75 (HIGH)
   - Color regions: LOW (red), CAUTION (yellow), HIGH (green)
   - Show mean consistency with vertical line

---

## 7. Phase 4: Feature Importance Analysis

### Objective
Identify which features most strongly discriminate between clusters.

### Methodology: Discriminant Score

1. **Final GMM Fitting:**
   ```python
   gmm_final = GaussianMixture(
       n_components=winning_k,
       covariance_type='diag',
       max_iter=300,
       n_init=50  # More initializations for final model
   )
   gmm_final.fit(winning_condition_data)
   cluster_labels = gmm_final.predict(winning_condition_data)
   centroids = gmm_final.means_  # K × P (cluster centers)
   ```

2. **Between-Cluster Variance:**
   ```python
   overall_mean = X.mean(axis=0)  # Global centroid
   
   For each feature i:
     between_var[i] = sum_k(n_k * (centroid_k[i] - overall_mean[i])^2) / (K-1)
   ```
   
   Interpretation: How much feature i varies across cluster centers

3. **Within-Cluster Variance:**
   ```python
   For each feature i:
     within_var[i] = sum_k(sum_j_in_k((X_j[i] - centroid_k[i])^2)) / (N-K)
   ```
   
   Interpretation: How much feature i varies within clusters (noise)

4. **Discriminant Score:**
   ```python
   discriminant_score[i] = between_var[i] / (within_var[i] + epsilon)
   
   Where epsilon = 1e-6 (prevents division by zero)
   ```
   
   Interpretation:
   - Score > 1: Feature discriminates well (between >> within)
   - Score = 1: Feature moderately discriminates (between ≈ within)
   - Score < 1: Feature doesn't discriminate (within >> between)

### Example Results

```
Feature Importance (Top 10):

Rank | Feature                      | Disc. Score | Importance %
-----|------------------------------|-------------|-------------
  1  | response_rate                |    4.23     |    8.2%
  2  | days_open                    |    3.87     |    7.5%
  3  | Recipients                   |    3.45     |    6.7%
  4  | BIC_title_embedding_idx_0    |    2.89     |    5.6%
  5  | survey_duration              |    2.76     |    5.3%
  6  | recipients_count             |    2.34     |    4.5%
  7  | BIC_desc_embedding_idx_2     |    1.98     |    3.8%
  8  | days_response                |    1.87     |    3.6%
  9  | Launch_time_afternoon        |    1.45     |    2.8%
 10  | respondents_count            |    1.32     |    2.6%

Block-Level Importance (example - condition_3 winner):
  Numerical:             85.6% (completions, submits, dropouts, invites)
  Title Embeddings:      14.4% (semantic content of titles)
  
**Interpretation:** Winning condition (num + title) shows behavioral metrics dominate clustering, with title semantics providing complementary signal. Description embeddings don't add value in this case.
```

### Block Aggregation Formula

```python
block_importance = {
    'numerical': sum(disc_scores for numerical features) / total_disc_sum,
    'categorical': sum(disc_scores for categorical features) / total_disc_sum,
    'title': sum(disc_scores for title embedding features) / total_disc_sum,
    'description': sum(disc_scores for description features) / total_disc_sum
}
```

### Decision Point After Phase 4

"Are features diverse?"

Criteria:
- Single block < 80% importance (no dominance)
- Top 1 feature < 15% (spread across multiple features)
- At least 3 blocks represented (diversity)

Interpretation:
- If balanced: Clusters driven by multiple feature types (robust)
- If numerical dominates: Clusters just refine by behavior (may be redundant with existing labels)
- If embedding dominates: Title/description semantics matter (interpretable)

### Visualizations Generated

1. **Block importance pie chart**
   - 4 slices: Numerical, Categorical, Title, Description
   - Percentages and colors

2. **Feature importance bar chart**
   - Top 15 features on Y-axis
   - Discriminant scores on X-axis
   - Sorted descending
   - Color-coded by block

3. **Cluster profiles**
   - Per cluster summary (mean responses)
   - Show cluster-specific patterns

---

## 8. Phase 5: Downstream Validation

### Objective
Quantify whether clusters improve prediction of downstream task (response_rate).

### Methodology: Cross-Validated Model Comparison

**Task:** Predict response_rate from survey features + cluster assignment

**Baseline Model** (no clusters):
```python
baseline_features = X_original_surveys  # All original features
baseline_model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42)

5-fold CV:
  For fold in 1..5:
    baseline_model.fit(train_features, train_response_rate)
    baseline_pred = baseline_model.predict(test_features)
    baseline_rmse[fold] = sqrt(mean((test_response_rate - pred)^2))
    baseline_r2[fold] = 1 - (sum((y - pred)^2) / sum((y - mean(y))^2))
    baseline_mae[fold] = mean(|test_response_rate - pred|)
```

**Cluster Model** (with clusters):
```python
# Append cluster one-hot encoding
cluster_labels = winning_gmm.predict(winning_condition_data)
cluster_onehot = OneHotEncoder().fit_transform(cluster_labels.reshape(-1, 1))

cluster_features = pd.concat([
    X_original_surveys,
    pd.DataFrame(cluster_onehot.toarray(), columns=[f'cluster_{k}' for k in range(winning_k)])
])

cluster_model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42)

5-fold CV:
  For fold in 1..5:
    cluster_model.fit(train_features, train_response_rate)
    cluster_pred = cluster_model.predict(test_features)
    cluster_rmse[fold] = sqrt(mean((test_response_rate - pred)^2))
    cluster_r2[fold] = 1 - (sum((y - pred)^2) / sum((y - mean(y))^2))
    cluster_mae[fold] = mean(|test_response_rate - pred|)
```

### Metrics

For each fold:
- **RMSE** = sqrt(mean((y - pred)^2))
- **R^2** = 1 - SS_res/SS_tot
- **MAE** = mean(|y - pred|)

Aggregate across 5 folds:
- Mean and standard deviation

### Example Results (215-survey dataset with condition_3 winner)

```
Baseline Model (Original features only):
  Mean R^2:  0.4290 ± 0.1843
  Mean RMSE: 0.1247 ± 0.0089
  Mean MAE:  0.0923 ± 0.0087

Cluster Model (Original features + 20 cluster labels):
  Mean R^2:  0.6625 ± 0.2427  [Higher is better]
  Mean RMSE: 0.0920 ± 0.0065  [Lower is better]
  Mean MAE:  0.0755 ± 0.0081  [Lower is better]

Improvements:
  R^2:       +0.2335 (+54.4%) [STRONG improvement]
  RMSE:      -26.4%           [Significant reduction]
  MAE:       -18.5%           [Consistent improvement]

Significance:
  All metrics improve substantially - clustering adds meaningful predictive value
```

**Key Finding:** Clusters from embedding-based conditions provide strong downstream value for predicting response rates, validating the clustering quality.

### Decision Point After Phase 5

"Is clustering worth deploying?"

Criteria:
- R^2 improvement > 0% (marginal value required)
- RMSE reduction > 0% (improved predictions)
- p-value < 0.05 (statistically significant)

Interpretation:
- If R^2 improvement > 5%: Strong validation (deploy)
- If R^2 improvement 0-5%: Marginal validation (optional deploy)
- If R^2 improvement < 0%: No value (don't deploy, reconsider)

Contextual decisions:
- If improvement marginal but interpretability high: Deploy for explainability
- If improvement high but interpretability low: Deploy for performance
- If both low: Reconsider feature selection or K value

### Visualizations Generated

1. **Model comparison bar chart**
   - Metrics (RMSE, R^2, MAE) on X-axis
   - Scores on Y-axis
   - Side-by-side bars (baseline vs cluster)
   - Error bars (std across folds)
   - Label improvements as percentages

2. **Actual vs Predicted scatter**
   - X-axis: Actual response_rate
   - Y-axis: Predicted response_rate
   - Points colored by fold (5 colors)
   - Reference diagonal line (perfect prediction)
   - Show R^2 in corner

---

## 9. Parameter Reference

### Central Configuration (`config/settings.py`)

All parameters configurable and tunable:

```python
# Phase 0: Preprocessing
ML_PCA_VARIANCE_THRESHOLD = 0.90           # Retain 90% variance for embeddings/categorical
USER_PCA_VARIANCE_THRESHOLD = 0.95         # Retain 95% variance for user noise reduction
ML_EMBEDDINGS_MODEL = "BAAI/bge-m3"        # Multilingual embedding model
ML_EMBEDDINGS_BATCH_SIZE = 32              # GPU batch for embeddings
SURVEY_NUMERICAL_FEATURES = [...]          # 10 numerical survey columns
SURVEY_CATEGORICAL_FEATURES = [...]        # Categorical survey columns

# Phase 1: K Selection
ML_K_RANGE = range(4, 11)                  # K from 4 to 10
ML_GMM_COVARIANCE = "diag"                 # Diagonal covariance
ML_GMM_MAX_ITER = 300                      # EM iterations

# Phase 2-3: Stability Analysis
ML_STABILITY_ITERATIONS = 300              # 300 bootstrap iterations
ML_HOLDOUT_FRACTION = 0.1                  # 10% hold-out per iteration

# Phase 3: Consistency Categorization
ML_CONSISTENCY_THRESHOLD_GOOD = 0.75       # HIGH: >= 0.75
ML_CONSISTENCY_THRESHOLD_CAUTION = 0.6     # CAUTION: 0.6-0.75

# Phase 4: Feature Importance
ML_DISCRIMINANT_EPSILON = 1e-6             # Prevents division by zero

# Phase 5: Downstream Validation
ML_CV_FOLDS = 5                            # 5-fold cross-validation
ML_PREDICTION_IMPROVEMENT_THRESHOLD = 0.05 # 5% R^2 improvement threshold
```

### Tuning Guidelines

| Parameter | Typical Value | When to Increase | When to Decrease |
|-----------|---------------|------------------|------------------|
| PCA variance | 0.90 | Need more detail in embeddings | Reduce noise |
| K range | [4, 10] | Suspect many clusters | Limited compute |
| Stability iterations | 300 | Inconsistent results | Time pressure |
| Hold-out fraction | 0.10 | Small dataset | Large dataset |
| CV folds | 5 | Want more robust estimate | Time pressure |

---

## 10. Decision Framework

### Post-Phase Decisions

**After Phase 1: K Selection**

```
DECISION: Proceed with Phase 2?

YES IF:
  - All 5 conditions have a valid optimal K
  - BIC improvements > 50 points
  - No single condition has zero variance

NO IF:
  - Any condition undefined (NaN K values)
  - Very low BIC improvements
  - Feature quality issues apparent
```

**After Phase 2: Stability Type A**

```
DECISION: Accept winning condition?

YES IF:
  - Top stability > 0.75
  - Clear winner (>0.01 gap to 2nd)
  - Winning condition has embeddings

RECONSIDER IF:
  - Top stability 0.65-0.75 (weak stability)
  - Multiple tied winners (try tiebreaker_metric)
  - Non-embedding condition wins (feature quality issue)
```

**After Phase 3: Stability Type B**

```
DECISION: Proceed with deployment?

YES IF:
  - Mean consistency > 0.75
  - HIGH confidence > 80% of surveys
  - LOW confidence < 10% of surveys

RECONSIDER IF:
  - Mean consistency 0.65-0.75 (flag boundary cases)
  - HIGH confidence 60-80% (use soft clustering)
  - LOW confidence > 20% (clusters too refined)
```

**After Phase 4: Feature Importance**

```
DECISION: Clusters interpretable?

YES IF:
  - No single block > 70% importance
  - Top feature < 15% importance
  - Multiple feature types represented

RED FLAG IF:
  - Single block > 80% (low diversity)
  - Top feature > 20% (dominance)
  - Embeddings only <20% (not capturing text)
```

**After Phase 5: Downstream Validation**

```
DECISION: Deploy clustering?

STRONG YES IF:
  - R^2 improvement > 5%
  - Improvement p-value < 0.05
  - RMSE reduction > 3%

MARGINAL YES IF:
  - R^2 improvement 0-5%
  - Improvement p-value 0.05-0.10
  - All directionally correct

NO IF:
  - R^2 improvement < 0%
  - Multiple metrics worsen
  - p-value > 0.20
```

---

## 11. Output Interpretation

### CSV/Parquet Outputs

**Phase 1 Results: `phase1_k_selection_metrics.parquet`**

```
condition | K | BIC | AIC | Silhouette | Davies-Bouldin
---------|---|-----|-----|-----------|---------------
condition_1 | 2 | -1200.5 | -1180.3 | 0.42 | 1.56
condition_1 | 3 | -1450.2 | -1420.0 | 0.51 | 1.24
...
condition_5 | 5 | -2243.5 | -2205.1 | 0.64 | 0.92 <- OPTIMAL
...
```

**Phase 2 Results: Co-clustering per condition**
- File: `phase2_stability_type_a.parquet`
- Columns: condition, stability_score, bic_values_mean, co_cluster_matrix

**Phase 3 Results: `phase3_stability_type_b.parquet`**

```
survey_id | cluster_assignment | consistency_score | confidence_level
----------|-------------------|-------------------|------------------
1 | 2 | 0.98 | HIGH
2 | 1 | 0.72 | CAUTION
3 | 3 | 0.45 | LOW
...
```

**Phase 4 Results: `phase4_feature_importance.parquet`**

```
feature | block | discriminant_score | feature_importance_%
--------|-------|-------------------|---------------------
response_rate | numerical | 4.23 | 8.2
days_open | numerical | 3.87 | 7.5
embedding_0 | title | 2.89 | 5.6
...
```

**Phase 5 Results: `phase5_validation_results.parquet`**

```
metric | fold | baseline_value | cluster_model_value | improvement
-------|------|----------------|-------------------|------------
RMSE | 1 | 0.1256 | 0.1198 | -0.0058
R2 | 1 | 0.3401 | 0.3745 | +0.0344
MAE | 1 | 0.0934 | 0.0887 | -0.0047
...
```

---

## 12. Troubleshooting

### Common Issues & Solutions

| Issue | Symptoms | Root Cause | Solution |
|-------|----------|-----------|----------|
| Low stability (Phase 2) | Top stability < 0.65 | Weak clustering | Increase STABILITY_ITERATIONS to 300 |
| Inconsistent surveys (Phase 3) | Mean consistency < 0.65 | Boundary/outlier surveys | Try lower K (fewer clusters) |
| No feature diversity (Phase 4) | Single block > 85% | Imbalanced feature importance | Check embedding quality |
| No downstream improvement (Phase 5) | R^2 improvement < 0% | Clusters not predictive | Reconsider condition selection |
| Memory error | Process crashes | 1000+ surveys + 200 iterations | Process in batches or reduce iterations |
| Slow processing | Takes > 3 hours | Embedding generation | Use GPU if available; reduce batch size |

### Performance Optimization

- **Embeddings:** GPU acceleration (CUDA) 10x faster
- **PCA:** Incremental PCA for streaming data
- **Stability:** Parallelize bootstrap iterations (200 cores = 1-2 min)
- **Validation:** Use RandomForest features importance to skip weak features

### Debugging Workflow

1. **Phase 0 issues:** Check raw survey data quality (nulls, outliers)
2. **Phase 1 issues:** Visualize condition matrices; check feature distributions
3. **Phase 2 issues:** Inspect co-clustering matrices; diagnose cluster overlap
4. **Phase 3 issues:** Identify low-consistency surveys; remove or flag outliers
5. **Phase 4 issues:** Rank features; verify block aggregation formula
6. **Phase 5 issues:** Check for data leakage; verify cross-validation splits

---

**End of Methodology Guide**

For clustering system details, see `clustering-system.md`
For quick reference, see `quick-reference.md`
For setup instructions, see `setup-guide.md`
