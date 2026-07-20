"""Shared text-cleaning utilities used across preprocessing and feature modules."""

import re

import pandas as pd
from bs4 import BeautifulSoup


def clean_survey_texts(text: str, keep_titles: bool = True) -> str:
    """Strip HTML tags and normalise whitespace from raw survey text."""
    if pd.isna(text) or text == "":
        return ""

    text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.DOTALL | re.IGNORECASE)

    soup = BeautifulSoup(text, 'html.parser')

    if keep_titles:
        for tag in soup.find_all(title=True):
            tag.string = f"{tag.get_text()} ({tag['title']})"

    text = soup.get_text(separator=' ')
    text = re.sub(r'\s+', ' ', text).strip()

    return text
