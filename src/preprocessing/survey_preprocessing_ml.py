"""
Phase 0: Preprocessing for AI-Optimized Survey Clustering.

Handles:
  - Numerical feature standardization (StandardScaler)
  - Title embeddings PCA reduction (0.9 variance)
  - Description embeddings PCA reduction (0.9 variance)
  - Assembles 5 condition matrices for Phase 1 clustering

The 5 conditions follow a factorial design:
  1. numerical only (baseline)
  2. numerical + title_pca
  3. numerical + description_pca
  4. numerical + title_pca + description_pca
  5. all features with noise reduction (PCA @ 0.95 variance)

Stores preprocessed components (scalers, PCAs) for later use.
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer

from config.settings import (
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    SURVEY_NUMERICAL_FEATURES,
    SURVEY_CATEGORICAL_FEATURES,
)


class SurveyPreprocessor:
    """Preprocesses surveys for multi-condition clustering."""

    def __init__(
        self,
        pca_variance_threshold: float = 0.9,
        embeddings_model: str = "BAAI/bge-m3",
        numerical_features: List[str] = None,
    ):
        """
        Initialize preprocessor.

        Args:
            pca_variance_threshold: Variance explained threshold for PCA (0.0-1.0)
            embeddings_model: Sentence transformer model name
            numerical_features: List of numerical features to use. If None, uses SURVEY_NUMERICAL_FEATURES from config
        """
        self.pca_variance_threshold = pca_variance_threshold
        self.embeddings_model_name = embeddings_model
        self.numerical_features = numerical_features if numerical_features is not None else SURVEY_NUMERICAL_FEATURES
        self.model = None

        # Storage for fitted processors
        self.scaler_numerical = None
        self.encoder_categorical = None
        self.pca_categorical = None
        self.pca_title = None
        self.pca_description = None

        # Track actual PCA components
        self.n_components_categorical = None
        self.n_components_title = None
        self.n_components_description = None

        # Create results directory
        self._preprocessor_dir = RESULTS_DIR / "preprocessors"
        self._preprocessor_dir.mkdir(parents=True, exist_ok=True)

    def _load_sentence_transformer(self) -> SentenceTransformer:
        """Load sentence transformer model (lazy load)."""
        if self.model is None:
            print(
                f"Loading SentenceTransformer model: {self.embeddings_model_name}"
            )
            self.model = SentenceTransformer(self.embeddings_model_name)
        return self.model

    def preprocess_numerical(
        self, surveys: pd.DataFrame, fit: bool = True
    ) -> pd.DataFrame:
        """
        Standardize numerical features.

        Args:
            surveys: DataFrame with numerical features
            fit: If True, fit scaler; else use stored scaler

        Returns:
            DataFrame with scaled numerical features
        """
        num_cols = [c for c in self.numerical_features if c in surveys.columns]

        if fit:
            self.scaler_numerical = StandardScaler()
            X_scaled = self.scaler_numerical.fit_transform(surveys[num_cols])
            self._save_processor("survey_scaler_numerical.pkl", self.scaler_numerical)
        else:
            if self.scaler_numerical is None:
                raise ValueError(
                    "Scaler not fitted. Call with fit=True first or load preprocessor."
                )
            X_scaled = self.scaler_numerical.transform(surveys[num_cols])

        return pd.DataFrame(
            X_scaled, columns=num_cols, index=surveys.index
        ), num_cols

    def preprocess_categorical(
        self, surveys: pd.DataFrame, fit: bool = True
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        One-hot encode categorical features and apply PCA.

        Args:
            surveys: DataFrame with categorical features
            fit: If True, fit encoder and PCA; else use stored

        Returns:
            DataFrame with PCA-reduced categorical features, list of column names
        """
        cat_cols = [c for c in SURVEY_CATEGORICAL_FEATURES if c in surveys.columns]

        if fit:
            # One-hot encode
            self.encoder_categorical = OneHotEncoder(
                sparse_output=False, handle_unknown="ignore"
            )
            X_encoded = self.encoder_categorical.fit_transform(surveys[cat_cols])
            self._save_processor(
                "survey_encoder_categorical.pkl", self.encoder_categorical
            )

            # Apply PCA
            self.pca_categorical = PCA(n_components=self.pca_variance_threshold)
            X_pca = self.pca_categorical.fit_transform(X_encoded)
            self.n_components_categorical = self.pca_categorical.n_components_
            self._save_processor("survey_pca_categorical.pkl", self.pca_categorical)

            print(
                f"Categorical: {X_encoded.shape[1]} features -> "
                f"{self.n_components_categorical} PCA components "
                f"(variance: {self.pca_categorical.explained_variance_ratio_.sum():.3f})"
            )
        else:
            if (
                self.encoder_categorical is None
                or self.pca_categorical is None
            ):
                raise ValueError(
                    "Encoder/PCA not fitted. Call with fit=True first or load preprocessor."
                )
            X_encoded = self.encoder_categorical.transform(surveys[cat_cols])
            X_pca = self.pca_categorical.transform(X_encoded)

        col_names = [f"cat_pca_{i}" for i in range(X_pca.shape[1])]
        return pd.DataFrame(X_pca, columns=col_names, index=surveys.index), col_names

    def preprocess_embeddings(
        self,
        surveys: pd.DataFrame,
        embedding_type: str,
        fit: bool = True,
        embedding_column: str = "text_embedding",
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Apply PCA to text embeddings.

        Args:
            surveys: DataFrame with embedding column
            embedding_type: 'title', 'description', or 'composite'
            fit: If True, fit PCA; else use stored
            embedding_column: Column name containing embeddings

        Returns:
            DataFrame with PCA-reduced embeddings, list of column names
        """
        if embedding_column not in surveys.columns:
            raise ValueError(f"Column '{embedding_column}' not found in surveys")

        # Convert embeddings list to matrix
        try:
            X_embeddings = np.vstack(surveys[embedding_column].values)
        except (ValueError, TypeError):
            raise ValueError(
                f"Could not convert {embedding_column} to numpy array. "
                "Check that column contains numeric vectors."
            )

        # Determine which PCA to use/fit
        if embedding_type == "title":
            pca_obj = self.pca_title
            attr_name = "pca_title"
            attr_components = "n_components_title"
            processor_name = "survey_pca_title.pkl"
        elif embedding_type == "description":
            pca_obj = self.pca_description
            attr_name = "pca_description"
            attr_components = "n_components_description"
            processor_name = "survey_pca_description.pkl"
        elif embedding_type == "composite":
            # For composite, we don't PCA reduce (keep full embedding)
            col_names = [f"emb_composite_{i}" for i in range(X_embeddings.shape[1])]
            return pd.DataFrame(
                X_embeddings, columns=col_names, index=surveys.index
            ), col_names
        else:
            raise ValueError(
                f"Unknown embedding_type: {embedding_type}. "
                "Choose 'title', 'description', or 'composite'."
            )

        if fit:
            pca_obj = PCA(n_components=self.pca_variance_threshold)
            X_pca = pca_obj.fit_transform(X_embeddings)
            setattr(self, attr_name, pca_obj)
            setattr(self, attr_components, pca_obj.n_components_)
            self._save_processor(processor_name, pca_obj)

            print(
                f"{embedding_type.capitalize()}: {X_embeddings.shape[1]} embedding dims -> "
                f"{pca_obj.n_components_} PCA components "
                f"(variance: {pca_obj.explained_variance_ratio_.sum():.3f})"
            )
        else:
            if pca_obj is None:
                raise ValueError(
                    f"{embedding_type} PCA not fitted. Call with fit=True first or load preprocessor."
                )
            X_pca = pca_obj.transform(X_embeddings)

        col_names = [f"emb_{embedding_type}_{i}" for i in range(X_pca.shape[1])]
        return pd.DataFrame(X_pca, columns=col_names, index=surveys.index), col_names

    def assemble_condition_matrices(
        self,
        surveys: pd.DataFrame,
        fit: bool = True,
    ) -> Dict[str, Dict]:
        """
        Assemble 7 condition matrices from preprocessed features.

        Args:
            surveys: Original survey DataFrame
            fit: If True, fit all preprocessors; else use stored

        Returns:
            Dictionary with condition matrices, column mappings, and metadata
        """
        print("\n=== Phase 0: Preprocessing Survey Data ===\n")

        # Step 1: Preprocess numerical
        print("Step 1: Standardizing numerical features...")
        df_numerical, cols_numerical = self.preprocess_numerical(surveys, fit=fit)

        # Step 2: Preprocess title embeddings
        print("Step 2: Reducing title embeddings...")
        df_title, cols_title = self.preprocess_embeddings(
            surveys, embedding_type="title", fit=fit, embedding_column="text_embedding"
        )

        # Step 3: Preprocess description embeddings
        # (For now, we reuse composite embedding since we have only one)
        print("Step 3: Reducing description embeddings...")
        df_description, cols_description = self.preprocess_embeddings(
            surveys,
            embedding_type="description",
            fit=fit,
            embedding_column="text_embedding",
        )

        # Step 4: Assemble condition matrices
        print("\nStep 4: Assembling condition matrices...")

        # The 5 conditions represent different feature engineering strategies for survey clustering:
        # 1. Numerical only: Baseline using just standardized numerical features
        # 2. Numerical + Title PCA: Numerical features + PCA-reduced title embeddings
        # 3. Numerical + Description PCA: Numerical features + PCA-reduced description embeddings
        # 4. Numerical + Title + Description PCA: All features combined
        # 5. All features with noise reduction: PCA applied to condition_4 for dimensionality reduction

        conditions = {}

        # Condition 1: Numerical features only (baseline)
        # Uses only the standardized numerical features from SURVEY_NUMERICAL_FEATURES
        # This is the simplest condition for comparison
        conditions["condition_1"] = {
            "X": df_numerical.values,
            "columns": cols_numerical,
            "blocks": {"numerical": cols_numerical},
        }

        # Condition 2: Numerical + Title PCA
        # Combines standardized numerical features with PCA-reduced title embeddings
        # Title embeddings (1024D) are reduced to ~81 components explaining 90% variance
        # Total: ~7 numerical + 81 title PCA = ~88 features
        X2 = pd.concat([df_numerical, df_title], axis=1)
        conditions["condition_2"] = {
            "X": X2.values,
            "columns": list(X2.columns),
            "blocks": {
                "numerical": cols_numerical,
                "title_pca": cols_title,
            },
        }

        # Condition 3: Numerical + Description PCA
        # Combines standardized numerical features with PCA-reduced description embeddings
        # Description embeddings (1024D) are reduced to ~81 components explaining 90% variance
        # Total: ~7 numerical + 81 description PCA = ~88 features
        X3 = pd.concat([df_numerical, df_description], axis=1)
        conditions["condition_3"] = {
            "X": X3.values,
            "columns": list(X3.columns),
            "blocks": {
                "numerical": cols_numerical,
                "description_pca": cols_description,
            },
        }

        # Condition 4: Numerical + Title PCA + Description PCA
        # Combines all features: numerical + title embeddings + description embeddings
        # Total: ~7 numerical + 81 title PCA + 81 description PCA = ~169 features
        X4 = pd.concat([df_numerical, df_title, df_description], axis=1)
        conditions["condition_4"] = {
            "X": X4.values,
            "columns": list(X4.columns),
            "blocks": {
                "numerical": cols_numerical,
                "title_pca": cols_title,
                "description_pca": cols_description,
            },
        }

        # Condition 5: All features with noise reduction (PCA @ 0.95 variance)
        # Applies PCA to condition_4 (all features combined) for dimensionality reduction
        # Reduces to components explaining 95% of variance (typically ~18 components)
        # This condition tests if noise reduction improves clustering quality
        pca_full = PCA(n_components=0.95)
        X5 = pca_full.fit_transform(X4.values)
        conditions["condition_5"] = {
            "X": X5,
            "columns": [f"pca_{i}" for i in range(X5.shape[1])],
            "blocks": {
                "all_features_pca": list(range(X5.shape[1])),
            },
            "pca_full": pca_full,  # Store for potential deployment use
        }

        # Print summary
        print("\nCondition matrix shapes:")
        for cond_name, cond_data in conditions.items():
            print(
                f"  {cond_name}: {cond_data['X'].shape} "
                f"(blocks: {list(cond_data['blocks'].keys())})"
            )

        # Save condition matrices
        self._save_conditions(conditions, surveys.index)

        print("\n✓ Phase 0 preprocessing complete\n")

        return conditions

    def _save_processor(self, filename: str, processor: object) -> None:
        """Save fitted processor (scaler, encoder, PCA) to disk."""
        filepath = self._preprocessor_dir / filename
        with open(filepath, "wb") as f:
            pickle.dump(processor, f)
        print(f"  Saved: {filepath}")

    def _save_conditions(
        self, conditions: Dict, survey_index: pd.Index
    ) -> None:
        """Save condition matrices to parquet."""
        filepath = PROCESSED_DATA_DIR / "condition_matrices.pkl"
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "wb") as f:
            pickle.dump(conditions, f)
        print(f"  Saved: {filepath}")

    def load_processors(self) -> None:
        """Load all fitted processors from disk."""
        try:
            with open(self._preprocessor_dir / "survey_scaler_numerical.pkl", "rb") as f:
                self.scaler_numerical = pickle.load(f)
            with open(self._preprocessor_dir / "survey_pca_title.pkl", "rb") as f:
                self.pca_title = pickle.load(f)
            with open(self._preprocessor_dir / "survey_pca_description.pkl", "rb") as f:
                self.pca_description = pickle.load(f)

            self.n_components_title = self.pca_title.n_components_
            self.n_components_description = self.pca_description.n_components_

            print("✓ Loaded all processors from disk")
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Could not load processors. Ensure fit=True was called first. Error: {e}"
            )


def load_and_preprocess_surveys(fit: bool = True, numerical_features: List[str] = None) -> Dict[str, Dict]:
    """
    Load survey features and assemble condition matrices.

    Args:
        fit: If True, fit all preprocessors; else use stored
        numerical_features: List of numerical features to use. If None, uses SURVEY_NUMERICAL_FEATURES from config

    Returns:
        Dictionary with 7 condition matrices and metadata
    """
    # Import here to avoid circular imports
    from src.features.survey_features import create_survey_features

    print("Loading survey features...")
    surveys = create_survey_features()

    preprocessor = SurveyPreprocessor(numerical_features=numerical_features)
    if not fit:
        preprocessor.load_processors()

    conditions = preprocessor.assemble_condition_matrices(surveys, fit=fit)

    return conditions, surveys


if __name__ == "__main__":
    # Test: Load and preprocess
    print("Testing survey preprocessing pipeline...\n")
    conditions, surveys = load_and_preprocess_surveys(fit=True)

    print("\nDataset info:")
    print(f"  Total surveys: {len(surveys)}")
    print(f"\nConditions generated: {list(conditions.keys())}")

    # Verify condition 5 (most complete)
    X5 = conditions["condition_5"]["X"]
    print(f"\nCondition 5 shape: {X5.shape}")
    print(f"  Blocks: {conditions['condition_5']['blocks']}")
