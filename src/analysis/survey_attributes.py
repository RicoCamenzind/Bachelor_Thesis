"""
Survey attribute EDA.

Generates a pairplot of key survey attributes from the clustered survey
dataset to explore relationships between response rate, dropout rate,
subscriber counts, and launch timing.

Run as a script:
    python -m src.analysis.survey_attributes
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from config.settings import PLOTS_DIR, SURVEYS_CLUSTERED

OUTPUT_DIR = PLOTS_DIR / "eda" / "survey_attributes"

RELEVANT_ATTRIBUTES = [
    'dropout_rate',
    'subscribed_count',
    'unsubscribed_count',
    'amount_of_invites',
    'response_rate',
    'launchdate_year',
    'launchdate_month',
]


def main() -> None:
    surveys = pd.read_parquet(SURVEYS_CLUSTERED)
    sns.pairplot(surveys[RELEVANT_ATTRIBUTES])
    plt.savefig(OUTPUT_DIR / "survey_attribute_pairplot.png")


if __name__ == "__main__":
    main()
