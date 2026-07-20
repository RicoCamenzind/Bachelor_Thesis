"""Survey table loaders used across preprocessing and feature modules."""

from typing import Tuple

import pandas as pd

from config.settings import (
    SURVEY_TABLE,
    SURVEY_LOOKUP_TABLE,
)


def load_surveys_table() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the survey metadata CSV and the lookup parquet table."""
    survey_table = pd.read_csv(SURVEY_TABLE)
    survey_lookup_table = pd.read_parquet(SURVEY_LOOKUP_TABLE)
    return survey_table, survey_lookup_table
