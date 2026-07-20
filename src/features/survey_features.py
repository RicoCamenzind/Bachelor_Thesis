"""
Survey feature engineering for the text-embedding clustering pipeline.

Builds survey features combining:
  - Temporal launch-date attributes (year, month, weekday, time-of-day)
  - Sentence-BERT embeddings from survey title + description text

This module supports the old survey clustering approach that uses BAAI/bge-m3
embeddings. The active clustering pipeline uses survey_preprocessing_ml.py
instead. The SentenceTransformer model is loaded lazily inside
``create_embeddings()`` so importing this module does not trigger a ~1.7 GB
model download.

Run as a script to build and inspect survey features:
    python -m src.features.survey_features
"""

import pandas as pd

import config.settings as settings
from src.preprocessing.survey_preprocessing import preprocess_surveys


def map_time_of_day(hour: float) -> str:
    """Map an hour (0–23) to a named time-of-day bucket from settings."""
    if pd.isna(hour):
        return 'unknown'
    for label, (start, end) in settings.LAUNCHDATE_TIME_OF_DAY_MAPPING.items():
        if start <= end:
            if start <= hour < end:
                return label
        else:
            if hour >= start or hour < end:
                return label
    return 'unknown'


def add_launchdate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive temporal columns from the launchdate field."""
    launchdate = pd.to_datetime(df['launchdate'], errors='coerce')
    df['launchdate_year']        = launchdate.dt.year
    df['launchdate_month']       = launchdate.dt.month
    df['launchdate_week']        = launchdate.dt.isocalendar().week
    df['launchdate_weekday']     = launchdate.dt.weekday
    df['launchdate_day']         = launchdate.dt.dayofyear
    df['launchdate_hour']        = launchdate.dt.hour
    df['launchdate_time_of_day'] = df['launchdate_hour'].apply(map_time_of_day)
    return df


def create_embeddings(surveys: pd.DataFrame) -> pd.DataFrame:
    """
    Encode survey title + description with BAAI/bge-m3 Sentence-BERT.

    The model is loaded on first call (lazy) to avoid the ~1.7 GB download
    at import time.
    """
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(settings.ML_EMBEDDINGS_MODEL)

    surveys['survey_text']    = ("Title: " + surveys['title'].astype(str)
                                 + ", Description: " + surveys['description'].astype(str))
    surveys['text_embedding'] = list(
        model.encode(surveys['survey_text'].tolist(), show_progress_bar=True)
    )
    return surveys


def create_survey_features() -> pd.DataFrame:
    """
    Full pipeline: preprocess surveys → add temporal features → add embeddings.

    Returns a DataFrame with one row per survey, including text_embedding.
    """
    surveys = preprocess_surveys()
    surveys = add_launchdate_features(surveys)
    surveys = create_embeddings(surveys)
    return surveys


if __name__ == "__main__":
    surveys = create_survey_features()
    print(surveys[['sid', 'title', 'launchdate_year', 'launchdate_week',
                   'launchdate_month', 'launchdate_day',
                   'launchdate_weekday', 'launchdate_time_of_day']].sample(10))
