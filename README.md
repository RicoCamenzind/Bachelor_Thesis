# Bachelor Thesis — Predicting Individual Participation Probabilities in Online Panels using Machine Learning

Predicting individual participation probabilities in online surveys using a Random Forest model
trained on point-in-time behavioural and demographic features.

## Project Structure

```
Bachelor_Thesis/
├── config/                  # Project settings (settings.py)
├── data/                    # Raw and processed data (gitignored)
├── Documentation/           # Reference docs, methodology guides
│   ├── clustering-system.md
│   ├── clustering-workflow.md
│   ├── quick-reference.md
│   ├── reference-guide.md
│   ├── setup-guide.md
│   ├── survey-categories.md
│   ├── survey-features.md
│   ├── user-features.md
│   └── response-prediction/
│       ├── pipeline-overview.md
│       ├── workflow.md
│       ├── feature-reference.md
│       ├── settings-reference.md
│       └── quick-reference.md
├── Plots/                   # Generated plots (EDA, seasonality, clustering)
│   ├── eda/
│   ├── final_plots/         # Thesis-ready plots (written by src/plots/ scripts)
│   ├── seasonality/
│   ├── survey_clustering/
│   └── user_clustering/
├── Results/                 # Model outputs and metrics (JSON, pkl, CSV)
├── scraped_data/            # Scraped Sotomo project data
├── src/
│   ├── analysis/            # EDA and analysis scripts
│   ├── clustering/          # GMM clustering pipelines (survey + user)
│   ├── features/            # Feature engineering
│   ├── models/              # Model training, evaluation, and scoring
│   ├── plots/               # Plot generation scripts
│   │   ├── generate_curve_plots.py    # ROC / PR / Lift curves (needs model pickles)
│   │   ├── generate_data_plots.py     # Data distribution plots (~1-2 min)
│   │   └── generate_metrics_plots.py  # Metrics and feature importance (seconds)
│   ├── preprocessing/       # Data preprocessing
│   └── utils/               # Shared utilities
├── tests/                   # Test suite
├── ba_env.yml               # Conda environment specification
├── run_response_prediction_pipeline.py
├── run_survey_clustering_pipeline.py
└── run_user_clustering_pipeline.py
```

## Running the Pipelines

```bash
# Full response-prediction run (writes to Results/response_prediction/)
python run_response_prediction_pipeline.py

# Quick validation on a subset of years
python run_response_prediction_pipeline.py --subset-years 2022 2023

# With hyperparameter search
python run_response_prediction_pipeline.py --tune

# Baseline (Sotomo performance score only, no RF training)
python run_response_prediction_pipeline.py --performance-only \
    --results-dir Results/response_prediction_baseline

# Survey / user clustering
python run_survey_clustering_pipeline.py
python run_user_clustering_pipeline.py
```

## Generating Plots

All plot scripts must be run from the repository root:

```bash
python src/plots/generate_metrics_plots.py   # seconds — reads JSON/CSV results
python src/plots/generate_data_plots.py      # ~1-2 min — loads raw parquet files
python src/plots/generate_curve_plots.py     # ~5-10 min — loads models + 1.8 M rows
```

Output goes to `Plots/final_plots/`. Copy to `cl_thesis_Rico_Camenzind/images/` for LaTeX.

## Running Tests

```bash
python3 tests/test_performance_score.py
python3 tests/test_survey_clustering_ml.py
```

## Conda Environment

```bash
# Recreate the environment
conda env create -f ba_env.yml

# Update an existing environment
conda env update -n BA --file ba_env.yml --prune

# Export current state
conda env export > ba_env.yml
```

## Documentation

| Guide | Content |
|---|---|
| `Documentation/setup-guide.md` | Installation and configuration |
| `Documentation/quick-reference.md` | File index and function map |
| `Documentation/clustering-system.md` | Generic 5-phase clustering system |
| `Documentation/clustering-workflow.md` | Survey-specific clustering workflow |
| `Documentation/response-prediction/pipeline-overview.md` | What the prediction model does |
| `Documentation/response-prediction/workflow.md` | Full pipeline walkthrough |
| `Documentation/response-prediction/feature-reference.md` | Every feature with formula |
| `Documentation/response-prediction/settings-reference.md` | All `config/settings.py` parameters |
