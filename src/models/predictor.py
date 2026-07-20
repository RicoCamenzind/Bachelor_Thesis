"""
Response prediction scoring for new data.

The ResponsePredictor class loads a trained fold model and applies it to
unseen data — handling feature encoding, imputation, and edge-case fallbacks.

Typical usage
-------------
    predictor = ResponsePredictor.from_fold(results_dir, fold_idx=0)
    scores = predictor.predict(new_invitations_df)

Depends on:
    - src/features/user_features.py     (compute_pit_user_features)
    - src/features/features_combined.py (assemble_feature_matrix, impute_features)
    - config/settings.py
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config.settings as settings
from src.features.features_combined import (
    TARGET_COL,
    build_survey_features,
    impute_features,
    _encode_user_categoricals,
    get_feature_columns,
)
from src.features.user_features import compute_pit_user_features

logger = logging.getLogger(__name__)


class ResponsePredictor:
    """
    Wraps a trained RandomForestClassifier and all preprocessing artefacts
    needed to score new invitation data.

    Parameters
    ----------
    model        : fitted sklearn classifier with predict_proba
    feature_cols : ordered list of feature column names the model expects
    fill_values  : imputation fill values fitted on the training set
    fallback_score : probability returned when prediction cannot be made
    """

    def __init__(
        self,
        model,
        feature_cols: List[str],
        fill_values:  Dict[str, float],
        fallback_score: float = settings.FALLBACK_SCORE,
    ):
        self.model          = model
        self.feature_cols   = feature_cols
        self.fill_values    = fill_values
        self.fallback_score = fallback_score

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_fold(
        cls,
        results_dir: Path,
        fold_idx: int = 0,
        fallback_score: float = settings.FALLBACK_SCORE,
    ) -> 'ResponsePredictor':
        """
        Load a trained model and its preprocessing metadata for one fold.

        Parameters
        ----------
        results_dir : directory produced by run_sliding_window_pipeline
        fold_idx    : which fold to load (0-indexed)
        """
        results_dir = Path(results_dir)

        model_path = results_dir / f'rf_fold_{fold_idx}.pkl'
        meta_path  = results_dir / f'fold_{fold_idx}_meta.json'

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Fold meta not found: {meta_path}")

        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        with open(meta_path) as f:
            meta = json.load(f)

        return cls(
            model=model,
            feature_cols=meta['feature_cols'],
            fill_values=meta['fill_values'],
            fallback_score=fallback_score,
        )

    @classmethod
    def from_best_fold(
        cls,
        results_dir: Path,
        metric: str = 'auc_roc',
    ) -> 'ResponsePredictor':
        """
        Load the fold model with the highest value of `metric`.

        Parameters
        ----------
        results_dir : directory produced by run_sliding_window_pipeline
        metric      : metric key to rank folds by (from fold_results.json)
        """
        results_dir = Path(results_dir)
        summary_path = results_dir / 'fold_results.json'
        if not summary_path.exists():
            raise FileNotFoundError(f"fold_results.json not found in {results_dir}")

        with open(summary_path) as f:
            summary = json.load(f)

        best_fold = max(
            summary['folds'],
            key=lambda r: r['metrics'].get(metric, -np.inf),
        )
        logger.info(
            f"Loading best fold {best_fold['fold']} "
            f"({metric}={best_fold['metrics'][metric]:.4f})"
        )
        return cls.from_fold(results_dir, fold_idx=best_fold['fold'])

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        invitations: pd.DataFrame,
        survey_feats: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Score new invitation rows.

        Parameters
        ----------
        invitations  : DataFrame with at minimum sendyid, sid, db, invitedate,
                       completed (historical), first_subscribed_date, gebjahr,
                       gender, edu, lang.  The full filled_history for the
                       relevant users should be included so PIT features can be
                       computed correctly.
        survey_feats : pre-built survey feature table (from build_survey_features).
                       If None, a fallback with NaN survey features is used.

        Returns
        -------
        DataFrame with columns: sendyid, sid, db, invitedate, response_prob
        """
        if invitations.empty:
            return invitations.reindex(
                columns=['sendyid', 'sid', 'db', 'invitedate']
            ).assign(response_prob=self.fallback_score)

        # Compute PIT user features
        try:
            fh_pit = compute_pit_user_features(invitations.copy())
        except Exception as e:
            logger.error(f"PIT feature computation failed: {e}")
            return self._fallback_scores(invitations)

        # Join survey features
        if survey_feats is not None:
            fh_pit = fh_pit.merge(survey_feats, on=['sid', 'db'], how='left')
        else:
            for col in ['launchdate_year', 'launchdate_month', 'launchdate_weekday',
                        'cat1_enc', 'cat2_enc', 'cat3_enc']:
                fh_pit[col] = np.nan

        # Encode user categoricals
        fh_pit = _encode_user_categoricals(fh_pit)

        # Assemble feature matrix
        X = fh_pit.reindex(columns=self.feature_cols)

        # Impute using training fill values
        X, _ = impute_features(X, fill_values=self.fill_values)

        # Predict
        try:
            probs = self.model.predict_proba(X.values)[:, 1]
        except Exception as e:
            logger.error(f"Model prediction failed: {e}")
            probs = np.full(len(X), self.fallback_score)

        result = fh_pit[['sendyid', 'sid', 'db', 'invitedate']].copy()
        result['response_prob'] = probs
        return result

    def _fallback_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df[['sendyid', 'sid', 'db', 'invitedate']].copy()
        result['response_prob'] = self.fallback_score
        return result
