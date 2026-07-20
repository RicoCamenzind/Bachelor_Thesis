# Setup Guide: Installation & Configuration

## System Requirements

- **OS:** macOS 12+, Linux (Ubuntu 20.04+), Windows 10+
- **Python:** 3.9 – 3.13
- **RAM:** Minimum 16GB (32GB recommended for stability iterations)
- **Storage:** 5GB for dependencies + output artifacts
- **GPU:** Optional but strongly recommended (NVIDIA CUDA 11.8+) for embeddings

---

## Quick Start (5 minutes)

### 1. Create Conda Environment
```bash
conda env create -f ba_env.yml
conda activate ba_thesis
```

### 2. Run Pipeline
```bash
python run_survey_clustering_pipeline.py
```

Expected output:
```
================================================================================
                    AI-OPTIMIZED SURVEY CLUSTERING PIPELINE
                       Started: 2026-03-12 10:30:45
================================================================================
...
Completed: 2026-03-12 12:05:30 (duration: 95 minutes)
```

Done! Results saved to `data/processed/`, `Results/preprocessors/`, `Plots/`.

---

## Detailed Installation

### Option A: From Environment File (Recommended)

```bash
# Create environment with all dependencies pre-specified
conda env create -f ba_env.yml

# Activate
conda activate ba_thesis

# Verify installation
python -c "import sklearn, pandas, torch; print('Installation OK')"
```

**What's included:**
- scikit-learn 1.3.0+
- pandas 2.0+
- numpy 1.24+
- torch 2.0+ (CPU/GPU)
- sentence-transformers 2.2+
- matplotlib, seaborn
- pytest, jupyter (optional)
- All supporting libraries

---

### Option B: Manual Installation (Advanced)

```bash
# Create environment
conda create -n ba_thesis python=3.11

# Activate
conda activate ba_thesis

# Install core data science stack
pip install scikit-learn==1.3.0 pandas==2.0.0 numpy==1.24.0 matplotlib seaborn

# Install PyTorch (choose appropriate variant)
# CPU only:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# GPU (CUDA 11.8):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install transformers + embeddings
pip install sentence-transformers==2.2.0 transformers==4.30.0

# Install testing
pip install pytest==7.3.0 pytest-cov

# Optional: Jupyter
pip install jupyter jupyterlab ipywidgets
```

---

## Configuration

### 1. Verify Environment Variables
```bash
# Check Python version
python --version  # Should be >= 3.9

# Check installed packages
pip list | grep -E "scikit-learn|pandas|torch|sentence-transformer"
```

### 2. Configure ML Parameters (Optional)

Edit `config/settings.py` to customize:

```python
# Phase 0: Preprocessing
ML_PCA_VARIANCE_THRESHOLD = 0.90           # Default: retain 90% variance
ML_EMBEDDINGS_MODEL = "BAAI/bge-m3"        # Models: BAAI/bge-m3, all-MiniLM-L6-v2
ML_EMBEDDINGS_BATCH_SIZE = 32              # Adjust per GPU VRAM

# Phase 1: K Selection
ML_K_RANGE = range(4, 11)                  # Default: test K from 4 to 10

# Phase 2-3: Stability Analysis
ML_STABILITY_ITERATIONS = 300              # Default: 300 bootstrap iterations
ML_HOLDOUT_FRACTION = 0.1                  # Default: 10% hold-out per iteration

# Tune for speed:
ML_STABILITY_ITERATIONS = 100              # Faster (±3% accuracy loss)
ML_EMBEDDINGS_BATCH_SIZE = 64              # Larger batches (requires more VRAM)
ML_K_RANGE = range(4, 8)                   # Fewer K values to test

# Tune for accuracy:
ML_STABILITY_ITERATIONS = 500              # Increase if results fluctuate
ML_K_RANGE = range(4, 15)                  # Broader K search
ML_PCA_VARIANCE_THRESHOLD = 0.95           # Retain more variance (more features)
```

### 3. Set GPU for Embeddings (Optional)

```bash
# Auto-detect GPU
export CUDA_VISIBLE_DEVICES=0  # Use 1st GPU

# Or disable GPU (force CPU)
export CUDA_VISIBLE_DEVICES=-1
```

Python will automatically use GPU if available.

---

## Running the Pipeline

### Standard Execution
```bash
python run_survey_clustering_pipeline.py
```

### With Logging
```bash
python run_survey_clustering_pipeline.py 2>&1 | tee pipeline_output.log
```

### With Verbose Output
```python
# Modify run_survey_clustering_pipeline.py, set verbose=True in pipeline.run_full_pipeline()
pipeline.run_full_pipeline(conditions, surveys, visualize=True, verbose=True)
```

### Run Individual Phases (Advanced)
```python
from src.preprocessing.survey_preprocessing_ml import load_and_preprocess_surveys
from src.clustering.survey_clustering_ml import SurveyClusteringPipeline
from config.settings import ML_K_RANGE, ML_STABILITY_ITERATIONS

# Load data
conditions, surveys = load_and_preprocess_surveys(fit=True)

# Create pipeline
pipeline = SurveyClusteringPipeline(
    k_range=ML_K_RANGE,
    stability_iterations=ML_STABILITY_ITERATIONS,
    holdout_fraction=0.15
)

# Run individual phases
pipeline.phase_1_k_selection(conditions)
pipeline.phase_2_stability_coclustering(conditions)
# ... etc
```

---

## Testing

### Run All Tests
```bash
pytest tests/test_survey_clustering_ml.py -v
```

### Run Specific Test
```bash
pytest tests/test_survey_clustering_ml.py::TestPhase1KSelection::test_k_selection -v
```

### Generate Coverage Report
```bash
pytest tests/test_survey_clustering_ml.py --cov=src --cov-report=html
# Open: htmlcov/index.html
```

### Expected Test Results
```
test_phase0_preprocessing.py::TestPhase0Preprocessing::test_numerical_preprocessing PASSED
test_phase0_preprocessing.py::TestPhase0Preprocessing::test_categorical_preprocessing PASSED
test_phase1_k_selection.py::TestPhase1KSelection::test_k_selection PASSED
...
================== 8 passed in 42.3s ==================
```

---

## Troubleshooting

### Issue 1: Import Error (ModuleNotFoundError)
```
ModuleNotFoundError: No module named 'sentence_transformers'
```

**Solution:**
```bash
conda activate ba_thesis
pip install sentence-transformers
```

### Issue 2: Out of Memory
```
RuntimeError: CUDA out of memory. Tried to allocate 2.45 GiB on CUDA:0
```

**Solutions:**
```bash
# Reduce batch size
export ML_EMBEDDINGS_BATCH_SIZE=8  # Reduce from 32

# Or reduce stability iterations
# Edit config/settings.py: ML_STABILITY_ITERATIONS = 100
```

### Issue 3: Slow Embeddings (30+ minutes)
```
Processing embeddings... (this may take 20 minutes)
```

**Check if GPU is available:**
```python
import torch
print(torch.cuda.is_available())  # Should be True if GPU present
print(torch.cuda.get_device_name(0))  # If True, shows GPU model
```

**If False, install GPU support:**
```bash
# For NVIDIA GPU (CUDA 11.8)
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For GPU to work, also verify PyTorch can see it:
python -c "import torch; print(torch.cuda.is_available())"
```

### Issue 4: Inconsistent Results Between Runs
```
Phase 2 stability fluctuates: 0.82, 0.79, 0.81 (different each time)
```

**Solution:** Increase stability iterations
```python
# config/settings.py
ML_STABILITY_ITERATIONS = 500  # Increase from 300
```

### Issue 5: Invalid Data Path
```
FileNotFoundError: [Errno 2] No such file or directory: 'data/raw/history.csv'
```

**Solution:** Start from correct directory
```bash
# Make sure you're in the project root
cd /Users/ricocamenmzind/Documents/Bachelor_Thesis

# Verify data files exist
ls data/raw/

# Then run
python run_survey_clustering_pipeline.py
```

### Issue 6: Bad Downstream Validation Results (R^2 < 0)
```
Phase 5: R^2 improvement = -0.02 (clustering provides no value)
```

**Analysis:**
- Could indicate weak clustering or insufficient feature contribution
- Check Phase 3 consistency (if < 0.65, clusters are unreliable)
- Verify survey data quality (nulls, duplicates, outliers)
- Try condition_1 (numerical only) to isolate issue

**Remediation:**
1. Clean survey data (remove duplicates, handle nulls)
2. Increase ML_STABILITY_ITERATIONS to 300+
3. Try lower K value (fewer clusters easier to distinguish)
4. Verify response_rate target is well-distributed

---

## Performance Optimization

### Embeddings (Usually Slowest)

**Problem:** 20+ minutes for 1000 surveys

**Solution 1: Use GPU**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
python -c "import torch; print(torch.cuda.is_available())"  # Verify True
```
Expected speedup: 10x

**Solution 2: Reduce Batch Size**
```python
# In config/settings.py
ML_EMBEDDINGS_BATCH_SIZE = 64  # Increase from 32
# Requires 32GB+ RAM, but processes faster
```
Expected speedup: 2x

**Solution 3: Skip Embeddings (Development Only)**
```python
# In survey_preprocessing_ml.py, comment out embedding preprocessing
# Use condition_1 (numerical only) for rapid testing
```
Expected speedup: 50x

### Stability Analysis (100+ minutes for 200 iterations)

**Problem:** 90+ minutes for Phases 2-3

**Solution 1: Parallelize**
Use multi-processing (implemented in survey_clustering_ml.py):
```python
from multiprocessing import Pool

# Automatically parallelizes across all cores
# No code change needed; system automatically uses available CPUs
```
Expected speedup: 4-8x (scales with core count)

**Solution 2: Reduce Iterations**
```python
# In config/settings.py
ML_STABILITY_ITERATIONS = 100  # Reduce from 200
```
Expected speedup: 2x (±5% accuracy loss)

**Solution 3: Process in Batches**
```python
# For datasets > 5000 surveys, process in 1000-survey batches
# Implement in load_and_preprocess_surveys()
```

### Memory Optimization
```python
# Use float32 instead of float64
np.float32  # Half memory vs float64

# Delete intermediate matrices
del condition_matrices  # After Phase 1
```

---

## Deployment Checklist

Before running on production data:

- [ ] Python version >= 3.9 (`python --version`)
- [ ] All dependencies installed (`pip list` shows all required packages)
- [ ] Survey data in `data/raw/` (check with `ls data/raw/`)
- [ ] Config parameters reviewed (`check config/settings.py`)
- [ ] Tests pass (`pytest tests/` shows all green)
- [ ] Disk space available (`df -h` shows >5GB free)
- [ ] RAM available (`free -h` or Activity Monitor shows >16GB)
- [ ] GPU available if using embeddings (`python -c "import torch; print(torch.cuda.is_available())"`)
- [ ] Output directories exist (`data/processed/`, `Results/`, `Plots/`)
- [ ] Backup survey data before running (process modifies data/)

---

## Docker Setup (Optional)

For reproducible environments across machines:

```dockerfile
# Dockerfile
FROM python:3.11

WORKDIR /app
COPY ba_env.yml .
COPY . .

RUN pip install conda-pack && \
    conda env create -f ba_env.yml

ENV PATH /opt/conda/envs/ba_thesis/bin:$PATH

ENTRYPOINT ["python", "run_survey_clustering_pipeline.py"]
```

Build and run:
```bash
docker build -t survey-clustering:1.0 .
docker run -v $(pwd)/data:/app/data survey-clustering:1.0
```

---

## Updating Dependencies

To update packages:

```bash
# Update single package
conda update scikit-learn

# Update environment from file
conda env update -f ba_env.yml --prune

# Export current environment
conda env export > ba_env_current.yml
```

---

## Documentation Index

| Topic | File |
|-------|------|
| Full methodology | `Documentation/clustering-workflow.md` |
| Architecture overview | `Documentation/clustering-system.md` |
| Quick reference | `Documentation/quick-reference.md` |
| Advanced customization | See source files (`src/*/`) |

---

## Support & Debugging

### Enable Debug Logging
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Inspect Intermediate Outputs
```python
# In run_survey_clustering_pipeline.py, add:
import pickle
with open('data/processed/condition_matrices.pkl', 'rb') as f:
    conditions = pickle.load(f)

print("Condition 5 shape:", conditions['condition_5']['X'].shape)
print("Columns:", conditions['condition_5']['columns'][:10])
```

### Profile Runtime
```bash
python -m cProfile -s cumtime run_survey_clustering_pipeline.py | head -30
```

### Get System Info
```python
import platform
import psutil

print(f"Python: {platform.python_version()}")
print(f"OS: {platform.system()}")
print(f"RAM: {psutil.virtual_memory().total / 1e9:.1f} GB")
import torch
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
```

---

## Minimal Installation (for Development)

If you only need to modify code (not run full pipeline):

```bash
conda create -n ba_dev python=3.11
conda activate ba_dev

# Minimal deps for code editing + simple tests
pip install scikit-learn pandas numpy pytest

# Then run tests:
pytest tests/ -k "not downstream" -v  # Skip slow Phase 5 tests
```

---

## Complete Success Indicator

After running pipeline, you should have:

```
data/
├── processed/
│   ├── condition_matrices.pkl
│   ├── phase2_stability_type_a.parquet
│   └── phase3_stability_type_b.parquet
└── metrics/
    ├── phase1_k_selection_metrics.parquet
    └── phase5_validation_results.parquet

Results/
└── preprocessors/
    ├── survey_scaler_numerical.pkl
    ├── survey_encoder_categorical.pkl
    ├── survey_pca_categorical.pkl
    ├── survey_pca_title.pkl
    └── survey_pca_description.pkl

Plots/
├── phase1/
│   ├── 1_1_bic_vs_k.png
│   ├── 1_2_silhouette_vs_k.png
│   ├── 1_3_optimal_k_bar.png
│   └── 1_4_metrics_heatmap.png
├── phase2/
│   ├── 2_2_stability_scores.png
│   └── 2_3_bic_vs_stability.png
├── phase3/
│   └── 3_1_consistency_histogram.png
├── phase4/
│   ├── 4_1_block_importance_pie.png
│   └── 4_2_feature_importance_bar.png
└── phase5/
    └── 5_1_model_comparison.png

Console output showing:
  - All 5 phases completed successfully
  - Winning condition identified
  - R^2 improvement quantified
  - Runtime logged
```

---

## Next Steps

1. Review results: Check plots in `Plots/` directory
2. Interpret findings: Read `Documentation/clustering-system.md`
3. Customize: Edit `config/settings.py` for your needs
4. Deploy: Use processors in `Results/preprocessors/` for prediction

For detailed methodology, see `Documentation/clustering-workflow.md`.
