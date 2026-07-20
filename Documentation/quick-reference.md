# Quick Reference: File Index & Function Map

## Navigation Guide

**"I want to..."** → **File/Section to check**

| Goal | File | Location |
|------|------|----------|
| Run survey clustering | `run_survey_clustering_pipeline.py` | Root |
| Run user clustering | `run_user_clustering_pipeline.py` | Root |
| Understand the generic 5-phase methodology | `Documentation/clustering-system.md` | Complete system guide |
| Understand survey-specific workflow | `Documentation/clustering-workflow.md` | Survey-focused guide |
| Install dependencies | `Documentation/setup-guide.md` | Setup instructions |
| Configure parameters | `config/settings.py` | All ML_* constants |
| Write custom preprocessing | `src/preprocessing/survey_preprocessing_ml.py` or `user_preprocessing_ml.py` | Preprocessing logic |
| Access generic clustering logic | `src/clustering/pipeline.py` | Generic ClusteringPipeline class |
| Access survey clustering logic | `src/clustering/survey_clustering_ml.py` | Survey-specific implementations |
| Access user clustering logic | `src/clustering/user_clustering.py` | User-specific implementations |
| Visualize Phase X results | `src/clustering/pipeline.py` | _generate_all_visualizations() |
| Check Phase X output structure | `src/clustering/pipeline.py` | Result dictionaries |

---

## File Structure Summary

```
Bachelor_Thesis/
├── run_survey_clustering_pipeline.py     Survey clustering entry point
├── run_user_clustering_pipeline.py       User clustering entry point
├── config/
│   └── settings.py                       Configuration constants
├── src/
│   ├── preprocessing/
│   │   ├── survey_preprocessing_ml.py    Survey preprocessing (Phase 0)
│   │   └── user_preprocessing_ml.py      User preprocessing (Phase 0)
│   ├── clustering/
│   │   ├── pipeline.py                   Generic ClusteringPipeline class
│   │   ├── survey_clustering_ml.py       Survey-specific clustering
│   │   └── user_clustering.py            User-specific clustering
│   ├── analysis/
│   ├── features/
│   └── utils/
├── tests/
│   └── test_survey_clustering_ml.py      Unit & integration tests
├── data/
│   ├── raw/                              Input data
│   ├── processed/                        Condition matrices (output)
│   └── metrics/                          Phase metrics (output)
├── Results/
│   └── preprocessors/                    Saved scalers/encoders/PCAs
├── Plots/                                Generated visualizations
├── Documentation/
│   ├── clustering-system.md              Generic clustering system guide
│   ├── clustering-workflow.md            Survey-specific workflow guide
│   ├── setup-guide.md                    Installation guide
│   ├── quick-reference.md                This file
│   ├── response-prediction/              Response prediction pipeline docs
│   └── (other documentation)
└── (other project files)
```

---

## Core Classes & Functions

### Class: ClusteringPipeline (Generic)
**File:** `src/clustering/pipeline.py`

```python
# Initialize for surveys or users
pipeline = ClusteringPipeline(
    entity_type='survey',  # or 'user'
    k_range=range(4, 11),
    stability_iterations=300,
    k_selection_metric='bic'
)

# Run all phases
pipeline.run_full_pipeline(
    conditions=condition_matrices,
    data=data_dataframe,
    visualize=True
)
```

**Output:** Complete clustering results with winning condition, optimal K, and all metrics

---

### Class: SurveyPreprocessor
**File:** `src/preprocessing/survey_preprocessing_ml.py`

```python
# Initialize
preprocessor = SurveyPreprocessor(pca_variance_threshold=0.9)

# Preprocess features
preprocessor.preprocess_numerical(surveys)        # StandardScaler
preprocessor.preprocess_categorical(surveys)     # OneHotEncoder + PCA
preprocessor.preprocess_embeddings(surveys)      # SentenceTransformer + PCA

# Assembly
conditions = preprocessor.assemble_condition_matrices(surveys, fit=True)

# Save/Load
preprocessor.save_processors()                   # Pickle to Results/preprocessors/
preprocessor.load_processors()                   # Load saved processors
```

**Output:** Dictionary with 5 survey condition matrices

---

### Class: UserPreprocessor
**File:** `src/preprocessing/user_preprocessing_ml.py`

```python
# Initialize
preprocessor = UserPreprocessor(pca_variance_threshold=0.95)

# Preprocess features
preprocessor.preprocess_numerical(users)         # StandardScaler
preprocessor.preprocess_categorical(users)      # OneHotEncoder + PCA

# Assembly
conditions = preprocessor.assemble_condition_matrices(users, fit=True)

# Save/Load
preprocessor.save_processors()
preprocessor.load_processors()
```

**Output:** Dictionary with 3 user condition matrices

---

### Running Phases Individually

```python
# Or run phases individually after initialising a ClusteringPipeline
pipeline.phase_1_k_selection(conditions)
pipeline.phase_2_stability_coclustering(conditions)
pipeline.phase_3_stability_heldout(conditions)
pipeline.phase_4_feature_importance(conditions, surveys)
pipeline.phase_5_downstream_validation(surveys, conditions)
```

**Attributes after run:**
- `self.k_results` → Phase 1 metrics
- `self.stability_a_results` → Phase 2 co-clustering
- `self.winning_condition` → Best condition name
- `self.winning_k` → Best K value
- `self.stability_b_results` → Phase 3 consistency
- `self.feature_importance` → Phase 4 rankings
- `self.downstream_validation` → Phase 5 improvement metrics
- `self.winning_gmm` → Final fitted model

---

### Function: load_and_preprocess_surveys()
**File:** `src/preprocessing/survey_preprocessing_ml.py`

```python
# Loads raw surveys & runs Phase 0 preprocessing
conditions, surveys = load_and_preprocess_surveys(fit=True)

# Returns:
# - conditions: Dict[condition_name, {X, columns, blocks}]
# - surveys: DataFrame with original + processed columns
```

---

### Function: run_pipeline()
**File:** `run_survey_clustering_pipeline.py`

```python
# Runs full Phases 0-5 end-to-end
results = run_pipeline()

# Returns comprehensive results dictionary
```

---

## Output Files Quick Lookup

### Data Outputs
| Phase | File | Format | Contents |
|-------|------|--------|----------|
| 0 | `data/processed/condition_matrices.pkl` | Pickle | 5 survey / 3 user condition matrices |
| 1 | `data/metrics/phase1_k_selection_metrics.parquet` | Parquet | K, BIC, AIC, Silhouette, DB |
| 2 | `data/processed/phase2_stability_type_a.parquet` | Parquet | Stability scores, BIC values |
| 3 | `data/processed/phase3_stability_type_b.parquet` | Parquet | Per-survey consistency scores |
| 4 | `data/processed/phase4_feature_importance.parquet` | Parquet | Feature ranks, block importance |
| 5 | `data/metrics/phase5_validation_results.parquet` | Parquet | RMSE, R^2, MAE per fold |

### Plot Outputs
| Phase | Files | Content |
|-------|-------|---------|
| 1 | `Plots/phase1/1_1_bic_vs_k.png` ... `1_4_metrics_heatmap.png` | K selection metrics (4 plots) |
| 2 | `Plots/phase2/2_2_stability_scores.png` ... `2_3_bic_vs_stability.png` | Stability analysis (2 plots) |
| 3 | `Plots/phase3/3_1_consistency_histogram.png` | Consistency distribution (1 plot) |
| 4 | `Plots/phase4/4_1_block_importance_pie.png` ... `4_2_feature_importance_bar.png` | Feature importance (2 plots) |
| 5 | `Plots/phase5/5_1_model_comparison.png` | Model performance (1 plot) |

### Processor Outputs
| Processor | File | Purpose |
|-----------|------|---------|
| Numerical scaler | `Results/preprocessors/survey_scaler_numerical.pkl` | StandardScaler for numerical features |
| Categorical encoder | `Results/preprocessors/survey_encoder_categorical.pkl` | OneHotEncoder for launch_time |
| Categorical PCA | `Results/preprocessors/survey_pca_categorical.pkl` | PCA on encoded categorical |
| Title PCA | `Results/preprocessors/survey_pca_title.pkl` | PCA on title embeddings |
| Description PCA | `Results/preprocessors/survey_pca_description.pkl` | PCA on description embeddings |

---

## Configuration Constants

All in `config/settings.py`, grouped by phase:

### Phase 0: Preprocessing
- `ML_PCA_VARIANCE_THRESHOLD` = 0.90
- `ML_EMBEDDINGS_MODEL` = "BAAI/bge-m3"
- `ML_EMBEDDINGS_BATCH_SIZE` = 32

### Phase 1: K Selection
- `ML_K_RANGE` = range(4, 11)
- `ML_GMM_COVARIANCE` = "diag"
- `ML_GMM_MAX_ITER` = 300

### Phase 2-3: Stability
- `ML_STABILITY_ITERATIONS` = 300
- `ML_HOLDOUT_FRACTION` = 0.1
- `ML_CONSISTENCY_THRESHOLD_GOOD` = 0.75
- `ML_CONSISTENCY_THRESHOLD_CAUTION` = 0.6

### Phase 4: Feature Importance
- `ML_DISCRIMINANT_EPSILON` = 1e-6

### Phase 5: Validation
- `ML_CV_FOLDS` = 5
- `ML_PREDICTION_IMPROVEMENT_THRESHOLD` = 0.05

---

## Common Code Snippets

### Execute Full Pipeline
```python
from run_survey_clustering_pipeline import run_pipeline

results = run_pipeline()
print(f"Winner: {results['winning_condition']}")
print(f"Optimal K: {results['winning_k']}")
print(f"R^2 improvement: {results['r2_improvement']:.1%}")
```

### Load Preprocessed Data
```python
from src.preprocessing.survey_preprocessing_ml import load_and_preprocess_surveys

conditions, surveys = load_and_preprocess_surveys(fit=False)
winning_condition_data = conditions['condition_5']['X']  # or pipeline.winning_condition
```

### Use Pre-trained Clustering
```python
from src.clustering.pipeline import ClusteringPipeline
import pickle

# Load pipeline with winning model
pipeline = ClusteringPipeline(entity_type='survey')
pipeline.load_final_model()  # Loads winning GMM

# Predict on new surveys (must preprocess first)
new_clusters = pipeline.winning_gmm.predict(new_condition_data)
```

### Visualize Phase Results
```python
from src.clustering.pipeline import ClusteringPipeline

pipeline = ClusteringPipeline(entity_type='survey')
# After running pipeline, visualizations are auto-generated
# Or call specific visualization methods on SurveyClusteringPipeline:
from src.clustering.survey_clustering_ml import SurveyClusteringPipeline
pipeline = SurveyClusteringPipeline()
pipeline._visualize_phase_1(phase1_metrics_df)  # Shows K selection plots
pipeline._visualize_phase_4(feature_importance_df, block_importance)  # Shows feature rankings
```

### Run Tests
```bash
pytest tests/test_survey_clustering_ml.py -v

# Run specific test
pytest tests/test_survey_clustering_ml.py::TestPhase1KSelection -v

# With coverage
pytest tests/test_survey_clustering_ml.py --cov=src --cov-report=html
```

---

## Data Flow Diagram

```
Raw Surveys (CSV)
    |
    v
[PHASE 0: Preprocessing]
    - StandardScaler (numerical)
    - OneHotEncoder + PCA (categorical)
    - SentenceTransformer + PCA (embeddings x2)
    - Assemble 5 survey / 3 user condition matrices
    |
    v
5 Condition Matrices (215 x 10-170 features)
    |
    v
[PHASE 1: K Selection]
    - Fit GMM(K=4..10) per condition
    - Compute BIC/AIC/Silhouette
    - Identify optimal K per condition
    |
    v
K values per condition: {condition_1: 5, condition_2: 6, ..., condition_5: 5}
    |
    v
[PHASE 2: Stability Type A]
    - 300 bootstrap iterations
    - Compute co-clustering matrix per condition
    - Calculate stability score
    |
    v
Winning Condition + Stability Metrics
    |
    v
[PHASE 3: Stability Type B]
    - 300 held-out iterations
    - Compute per-survey consistency
    |
    v
Per-survey consistency scores: {survey_1: 0.98, survey_2: 0.72, ...}
    |
    v
[PHASE 4: Feature Importance]
    - Fit final GMM on winning condition
    - Compute discriminant scores
    - Aggregate by block
    |
    v
Feature Importance Rankings + Block Breakdown
    |
    v
[PHASE 5: Downstream Validation]
    - Baseline RF(original features)
    - Cluster RF(original + cluster assignment)
    - 5-fold CV comparison
    |
    v
R^2 Improvement Quantification
    |
    v
FINAL: Deployable Clustering Model
```

---

## Typical Execution Timeline

| Phase | Duration (~215 surveys) | Parallelizable |
|-------|------------------------|-----------------|
| Phase 0: Preprocessing | 2-5 min | Partially (embeddings) |
| Phase 1: K Selection | 1-2 min | Yes (per condition) |
| Phase 2: Stability A | 1-2 min | Yes (per iteration) |
| Phase 3: Stability B | 1-2 min | Yes (per iteration) |
| Phase 4: Feature Importance | < 1 min | No |
| Phase 5: Downstream Validation | 1-2 min | Yes (per fold) |
| **Total** | **~10 min (excluding first-time embedding generation)** | Partial |

---

## Troubleshooting Index

| Problem | See File |
|---------|----------|
| Installation issues | `Documentation/setup-guide.md` |
| Parameter tuning | `Documentation/clustering-workflow.md` |
| Understanding the system | `Documentation/clustering-system.md` |
| Low stability (Phase 2) | `Documentation/clustering-workflow.md` Section 5 |
| Low consistency (Phase 3) | `Documentation/clustering-workflow.md` Section 6 |
| Feature interpretation (Phase 4) | `Documentation/clustering-workflow.md` Section 7 |
| No improvement (Phase 5) | `Documentation/clustering-workflow.md` Section 8 |

---

## API Reference Summary

### Key Functions

**SurveyPreprocessor Class**
- `__init__(pca_variance_threshold=0.9)`
- `assemble_condition_matrices(surveys, fit=True)` → dict
- `save_processors()` → None
- `load_processors()` → None

**SurveyClusteringPipeline Class**
- `__init__(k_range, stability_iterations, holdout_fraction)`
- `run_full_pipeline(conditions, surveys, visualize=True)` → dict
- `phase_1_k_selection(conditions)` → None
- `phase_2_stability_coclustering(conditions)` → None
- `phase_3_stability_heldout(conditions)` → None
- `phase_4_feature_importance(conditions, surveys)` → None
- `phase_5_downstream_validation(surveys, conditions)` → None

**Module Functions**
- `load_and_preprocess_surveys(fit=True)` → (conditions dict, surveys DataFrame)
- `run_pipeline()` → results dict

---

## Environment Check

```bash
# Verify installation
python -c "import sklearn, pandas, numpy, torch, sentence_transformers; print('OK')"

# Check GPU availability
python -c "import torch; print(f'GPU: {torch.cuda.is_available()}')"

# Verify config loaded
python -c "from config.settings import ML_K_RANGE; print(ML_K_RANGE)"
```

---

## Performance Tuning Tips

- **Slow embeddings?** Use GPU (CUDA): `torch.cuda.is_available()`
- **Memory error?** Reduce `ML_STABILITY_ITERATIONS` from 300 to 100
- **Inconsistent results?** Increase `ML_STABILITY_ITERATIONS` to 300
- **Want faster development?** Use `condition_1` (numerical only) for testing
- **Want stronger results?** Use `condition_5` (PCA-reduced comprehensive) for production

---

## Key Decision Thresholds

| Threshold | Meaning | Location |
|-----------|---------|----------|
| K > 2 | Minimum clusters required | Phase 1 criterion |
| Stability > 0.75 | Acceptable reproducibility | Phase 2 criterion |
| Consistency > 0.65 | Minimal generalization | Phase 3 criterion |
| Block importance < 80% | Diverse features (no dominance) | Phase 4 criterion |
| R^2 improvement > 0% | Marginal downstream value | Phase 5 criterion |

---

**For detailed methodology:** See `Documentation/clustering-workflow.md`
**For system architecture:** See `Documentation/clustering-system.md`
**For setup help:** See `Documentation/setup-guide.md`
