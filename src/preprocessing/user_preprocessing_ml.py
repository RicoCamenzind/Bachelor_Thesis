"""Phase 0: Preprocessing for AI-Optimized User Clustering.

Handles:
  - Numerical feature standardization (StandardScaler)
  - Categorical feature encoding + PCA reduction
  - Assembles condition matrices for Phase 1 clustering

The pipeline is intentionally similar to the survey preprocessing pipeline
so that the generic `ClusteringPipeline` can be used for both entity types.
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA

from config.settings import (
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    USER_NUMERICAL_FEATURES,
    USER_CATEGORICAL_FEATURES,
    USER_PCA_VARIANCE_THRESHOLD,
)


class UserPreprocessor:
    """Preprocesses users for multi-condition clustering."""

    def __init__(
        self,
        pca_variance_threshold: float = USER_PCA_VARIANCE_THRESHOLD,
        numerical_features: List[str] = None,
        categorical_features: List[str] = None,
    ):
        """Initialize preprocessor."""
        self.pca_variance_threshold = pca_variance_threshold
        self.numerical_features = numerical_features or USER_NUMERICAL_FEATURES
        self.categorical_features = categorical_features or USER_CATEGORICAL_FEATURES

        # Storage for fitted processors
        self.scaler_numerical = None
        self.encoder_categorical = None
        self.pca_categorical = None

        # Create results directory
        self._preprocessor_dir = RESULTS_DIR / "preprocessors"
        self._preprocessor_dir.mkdir(parents=True, exist_ok=True)

    def preprocess_numerical(
        self, panel: pd.DataFrame, fit: bool = True
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Standardize numerical features."""
        num_cols = [c for c in self.numerical_features if c in panel.columns]

        # Fill missing numerical values with 0 (or consider mean imputation)
        df_numeric = panel[num_cols].fillna(0)

        if fit:
            self.scaler_numerical = StandardScaler()
            X_scaled = self.scaler_numerical.fit_transform(df_numeric)
            self._save_processor("user_scaler_numerical.pkl", self.scaler_numerical)
        else:
            if self.scaler_numerical is None:
                raise ValueError("Scaler not fitted. Call with fit=True first or load preprocessor.")
            X_scaled = self.scaler_numerical.transform(df_numeric)

        return pd.DataFrame(X_scaled, columns=num_cols, index=panel.index), num_cols

    def preprocess_categorical(
        self, panel: pd.DataFrame, fit: bool = True
    ) -> Tuple[pd.DataFrame, List[str]]:
        """One-hot encode categorical features and apply PCA."""
        cat_cols = [c for c in self.categorical_features if c in panel.columns]

        # Replace missing categories with a placeholder so OneHotEncoder can handle them
        df_categorical = panel[cat_cols].fillna("missing")

        if fit:
            self.encoder_categorical = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            X_encoded = self.encoder_categorical.fit_transform(df_categorical)
            self._save_processor("user_encoder_categorical.pkl", self.encoder_categorical)

            self.pca_categorical = PCA(n_components=self.pca_variance_threshold)
            X_pca = self.pca_categorical.fit_transform(X_encoded)
            self._save_processor("user_pca_categorical.pkl", self.pca_categorical)

            print(
                f"Categorical: {X_encoded.shape[1]} features -> "
                f"{self.pca_categorical.n_components_} PCA components "
                f"(variance: {self.pca_categorical.explained_variance_ratio_.sum():.3f})"
            )
        else:
            if self.encoder_categorical is None or self.pca_categorical is None:
                raise ValueError(
                    "Encoder/PCA not fitted. Call with fit=True first or load preprocessor."
                )
            X_encoded = self.encoder_categorical.transform(panel[cat_cols])
            X_pca = self.pca_categorical.transform(X_encoded)

        col_names = [f"cat_pca_{i}" for i in range(X_pca.shape[1])]
        return pd.DataFrame(X_pca, columns=col_names, index=panel.index), col_names

    def assemble_condition_matrices(
        self, panel: pd.DataFrame, fit: bool = True
    ) -> Dict[str, Dict]:
        """Assemble condition matrices for clustering."""
        print("\n=== Phase 0: Preprocessing User Data ===\n")

        # Step 1: Standardize numerical features
        print("Step 1: Standardizing numerical features...")
        df_numerical, cols_numerical = self.preprocess_numerical(panel, fit=fit)

        # Step 2: Encode and reduce categoricals
        print("Step 2: Encoding and reducing categorical features...")
        df_cat_pca, cols_cat_pca = self.preprocess_categorical(panel, fit=fit)

        # Step 3: Assemble condition matrices
        print("\nStep 3: Assembling condition matrices...")

        # The 3 conditions represent different feature engineering strategies:
        # 1. Numerical only: Baseline using just standardized numerical features
        # 2. Numerical + Categorical PCA: Numerical features + PCA-reduced categorical features
        # 3. All features with noise reduction: PCA applied to (numerical + categorical PCA) for dimensionality reduction

        conditions = {}

        # Condition 1: Numerical features only (baseline)
        # Uses only the 10 standardized numerical features from USER_NUMERICAL_FEATURES
        # This is the simplest condition for comparison
        conditions["condition_1"] = {
            "X": df_numerical.values,
            "columns": cols_numerical,
            "blocks": {"numerical": cols_numerical},
        }

        # Condition 2: Numerical + Categorical PCA
        # Combines standardized numerical features with PCA-reduced categorical features
        # Categorical features (gender, education, canton, etc.) are one-hot encoded then PCA-reduced to ~455 components
        # Total: 10 numerical + 455 categorical PCA = 465 features
        X2 = pd.concat([df_numerical, df_cat_pca], axis=1)
        conditions["condition_2"] = {
            "X": X2.values,
            "columns": list(X2.columns),
            "blocks": {"numerical": cols_numerical, "cat_pca": cols_cat_pca},
        }

        # Condition 3: All features with noise reduction (PCA @ 0.95 variance)
        # Applies PCA to the combination of numerical + categorical PCA features
        # Reduces to components explaining 95% of variance (typically ~35 components)
        # This condition tests if noise reduction improves clustering quality
        pca_full = PCA(n_components=0.95)
        X3 = pca_full.fit_transform(X2.values)
        conditions["condition_3"] = {
            "X": X3,
            "columns": [f"pca_{i}" for i in range(X3.shape[1])],
            "blocks": {"all_features_pca": list(range(X3.shape[1]))},
            "pca_full": pca_full,
        }

        # Print summary
        print("\nCondition matrix shapes:")
        for cond_name, cond_data in conditions.items():
            print(
                f"  {cond_name}: {cond_data['X'].shape} "
                f"(blocks: {list(cond_data['blocks'].keys())})"
            )

        self._save_conditions(conditions, panel.index)

        print("\n✓ Phase 0 preprocessing complete\n")
        return conditions

    def _save_processor(self, filename: str, processor: object) -> None:
        """Save fitted processor (scaler, encoder, PCA) to disk."""
        filepath = self._preprocessor_dir / filename
        with open(filepath, "wb") as f:
            pickle.dump(processor, f)
        print(f"  Saved: {filepath}")

    def _save_conditions(self, conditions: Dict, panel_index: pd.Index) -> None:
        """Save condition matrices to disk."""
        filepath = PROCESSED_DATA_DIR / "user_condition_matrices.pkl"
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "wb") as f:
            pickle.dump(conditions, f)
        print(f"  Saved: {filepath}")

    def load_processors(self) -> None:
        """Load all fitted processors from disk."""
        try:
            with open(self._preprocessor_dir / "user_scaler_numerical.pkl", "rb") as f:
                self.scaler_numerical = pickle.load(f)
            with open(self._preprocessor_dir / "user_encoder_categorical.pkl", "rb") as f:
                self.encoder_categorical = pickle.load(f)
            with open(self._preprocessor_dir / "user_pca_categorical.pkl", "rb") as f:
                self.pca_categorical = pickle.load(f)

            print("✓ Loaded all processors from disk")
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Could not load processors. Ensure fit=True was called first. Error: {e}"
            )


def load_and_preprocess_users(
    fit: bool = True,
    numerical_features: List[str] = None,
    categorical_features: List[str] = None,
):
    """Load user panel + history data, compute features, and assemble condition matrices."""
    # Import here to avoid circular imports
    from src.preprocessing.user_preprocessing import load_panel_data
    from src.features.user_features import calculate_all_user_features

    print("Loading panel + history data...")
    panel, filled_history = load_panel_data()

    print("Calculating user features...")
    panel = calculate_all_user_features(panel, filled_history)

    preprocessor = UserPreprocessor(
        numerical_features=numerical_features,
        categorical_features=categorical_features,
    )

    if not fit:
        preprocessor.load_processors()

    conditions = preprocessor.assemble_condition_matrices(panel, fit=fit)
    return conditions, panel


if __name__ == "__main__":
    print("Testing user preprocessing pipeline...\n")
    conditions, panel = load_and_preprocess_users(fit=True)

    print(f"\nTotal users: {len(panel)}")
    print(f"Conditions generated: {list(conditions.keys())}")
