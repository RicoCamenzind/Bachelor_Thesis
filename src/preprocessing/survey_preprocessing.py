"""
Survey preprocessing for the legacy (non-ML) clustering path.

Loads raw survey and lookup tables, matches them against scraped project
metadata, filters out edge-case surveys (zero invites / extreme response
rates), and cleans text fields.

Referenced by:
    - src/features/survey_features.py (create_survey_features)
"""

import difflib
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from config.settings import RAW_DATA_DIR
from src.preprocessing.user_preprocessing import load_panel_data
from src.utils.data_loader import load_surveys_table
from src.utils.helpers import clean_survey_texts


def load_scraped_data() -> pd.DataFrame:
    """Load scraped project data from CSV and JSON sources."""
    # Load from CSV
    scraped_path = Path(__file__).parent.parent.parent / "scraped_data" / "sotomo_projects.csv"
    scraped = pd.read_csv(scraped_path)
    
    # Load from filled_projects.json
    filled_path = Path(__file__).parent.parent.parent / "scraped_data" / "filled_projects.json"
    if filled_path.exists():
        import json
        with open(filled_path, 'r') as f:
            filled_data = json.load(f)
        filled_df = pd.DataFrame(filled_data)
        # Only include if they have content
        filled_df = filled_df[filled_df['content'].notna() & (filled_df['content'] != '')]
        # Combine with existing
        scraped = pd.concat([scraped, filled_df], ignore_index=True)
    
    # Map German month names to English abbreviations
    month_map = {
        'Jan': 'Jan', 'Feb': 'Feb', 'Mär': 'Mar', 'März': 'Mar', 'Apr': 'Apr', 'Mai': 'May',
        'Jun': 'Jun', 'Juni': 'Jun', 'Jul': 'Jul', 'Juli': 'Jul', 'Aug': 'Aug', 'Sep': 'Sep',
        'Okt': 'Oct', 'Nov': 'Nov', 'Dez': 'Dec'
    }
    def parse_date(date_str):
        if pd.isna(date_str):
            return None
        parts = date_str.split()
        if len(parts) == 2:
            month, year = parts
            eng_month = month_map.get(month, month)
            try:
                return datetime.strptime(f'{eng_month} {year}', '%b %Y')
            except ValueError:
                return None
        return None
    
    scraped['parsed_date'] = scraped['date'].apply(parse_date)
    return scraped


def match_scraped_content(
    surveys: pd.DataFrame,
    scraped: pd.DataFrame,
    similarity_threshold: float = 0.8,
) -> Tuple[pd.DataFrame, List]:
    """
    Match surveys with scraped content based on title similarity and date proximity.
    Returns surveys with updated descriptions and a source flag.
    Also returns unmatched surveys for manual review.
    """
    matched_indices = set()
    unmatched = []
    
    # Initialize description_source column
    surveys['description_source'] = pd.NA
    
    # Manual matches: map (survey_title, survey_date) -> (scraped_title, scraped_date)
    # date can be a string in YYYY-MM or a datetime/date object
    # If the date part is None it will ignore it.
    manual_matches = {
    }

    # Apply manual matches first
    def normalize_date(dt):
        if pd.isna(dt) or dt is None:
            return None
        if isinstance(dt, str):
            try:
                return pd.to_datetime(dt, format='%Y-%m')
            except ValueError:
                return pd.to_datetime(dt)
        return pd.to_datetime(dt)

    for idx, survey in surveys.iterrows():
        survey_title = survey['title']
        survey_date = normalize_date(survey['launchdate'])
        key = (survey_title, survey_date.strftime('%Y-%m') if survey_date is not None else None)
        if key in manual_matches:
            scraped_title, scraped_date = manual_matches[key]
            # filter by title first
            candidates = scraped[scraped['title'] == scraped_title]
            if scraped_date is not None:
                scraped_date = normalize_date(scraped_date)
                # further filter by year-month
                candidates = candidates[candidates['parsed_date'].dt.to_period('M') == scraped_date.to_period('M')]
            if not candidates.empty:
                scrap = candidates.iloc[0]
                surveys.at[idx, 'description'] = scrap['content']
                surveys.at[idx, 'description_source'] = 'scraped'
                matched_indices.add(scrap.name)
    
    # Then automatic matching for remaining
    for idx, survey in surveys.iterrows():
        if pd.notna(surveys.at[idx, 'description_source']):  # Skip already matched
            continue
        survey_title = survey['title']
        survey_year = survey['launchdate'].year
        survey_month = survey['launchdate'].month
        
        best_match = None
        best_ratio = 0
        
        for s_idx, scrap in scraped.iterrows():
            if s_idx in matched_indices:
                continue
            scrap_title = scrap['title']
            ratio = difflib.SequenceMatcher(None, survey_title.lower(), scrap_title.lower()).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = scrap
        
        if best_match is not None and best_ratio >= similarity_threshold:
            # Check date match: exact month/year
            if best_match['parsed_date'] and best_match['parsed_date'].year == survey_year and best_match['parsed_date'].month == survey_month:
                # Match found
                surveys.at[idx, 'description'] = best_match['content']
                surveys.at[idx, 'description_source'] = 'scraped'
                matched_indices.add(scraped.index.get_loc(best_match.name))
            else:
                # Collect top matches for manual review
                top_matches = []
                for s_idx, scrap in scraped.iterrows():
                    if s_idx in matched_indices:
                        continue
                    scrap_title = scrap['title']
                    ratio = difflib.SequenceMatcher(None, survey_title.lower(), scrap_title.lower()).ratio()
                    if ratio >= 0.5:  # Lower threshold for suggestions
                        date_diff = None
                        if scrap['parsed_date'] and survey['launchdate']:
                            date_diff = abs((scrap['parsed_date'] - survey['launchdate']).days)
                        top_matches.append({
                            'scraped_title': scrap_title,
                            'similarity': ratio,
                            'scraped_date': scrap['parsed_date'],
                            'date_diff_days': date_diff
                        })
                top_matches = sorted(top_matches, key=lambda x: (-x['similarity'], x['date_diff_days'] or 999999))[:3]  # Top 3
                unmatched.append((survey_title, best_match['title'], best_ratio, 'date_mismatch', survey['launchdate'], best_match['parsed_date'], top_matches))
        else:
            # Collect top matches for manual review
            top_matches = []
            for s_idx, scrap in scraped.iterrows():
                if s_idx in matched_indices:
                    continue
                scrap_title = scrap['title']
                ratio = difflib.SequenceMatcher(None, survey_title.lower(), scrap_title.lower()).ratio()
                if ratio >= 0.5:  # Lower threshold for suggestions
                    date_diff = None
                    if scrap['parsed_date'] and survey['launchdate']:
                        date_diff = abs((scrap['parsed_date'] - survey['launchdate']).days)
                    top_matches.append({
                        'scraped_title': scrap_title,
                        'similarity': ratio,
                        'scraped_date': scrap['parsed_date'],
                        'date_diff_days': date_diff
                    })
            top_matches = sorted(top_matches, key=lambda x: (-x['similarity'], x['date_diff_days'] or 999999))[:3]  # Top 3
            unmatched.append((survey_title, best_match['title'] if best_match is not None else None, best_ratio, 'low_similarity', survey['launchdate'], best_match['parsed_date'] if best_match is not None else None, top_matches))
    
    # For unmatched, set source to original
    surveys['description_source'] = surveys['description_source'].fillna('original')
    
    return surveys, unmatched


def filter_surveys(surveys: pd.DataFrame) -> pd.DataFrame:
    """Drop surveys with zero invites/submits or extreme response rates (< 5% or > 95%)."""
    invites_mask = surveys['amount_of_invites'] > 0
    submission_mask = surveys['amount_of_submits'] > 0
    
    rr_mask = (surveys['response_rate'] <= 0.95) & (surveys['response_rate'] >= 0.05)
    
    surveys = surveys[invites_mask & submission_mask & rr_mask]
    
    return surveys


def preprocess_surveys():
    survey_table, survey_lookup_table = load_surveys_table()
    survey_lookup_table.drop(columns = ['token_tbl', 'survey_tbl', 'processed_tbl', 'description', 'identifier', 'npages', 'datecreated', 'title'], inplace = True)
    
    surveys = pd.merge(left = survey_table, right = survey_lookup_table, on = ['sid', 'db'])
    surveys = filter_surveys(surveys)
    surveys['description'] = surveys['description'].apply(clean_survey_texts)
    surveys['title'] = surveys['title'].apply(clean_survey_texts)
    
    # Load and match scraped data
    scraped = load_scraped_data()
    surveys, unmatched = match_scraped_content(surveys, scraped)
    
    # Save unmatched for manual review
    if unmatched:
        # Flatten the unmatched list to include top matches as columns
        flattened = []
        for item in unmatched:
            survey_title, best_title, best_ratio, reason, launch_date, scraped_date, top_matches = item
            row = {
                'survey_title': survey_title,
                'best_scraped_match': best_title,
                'similarity': best_ratio,
                'reason': reason,
                'survey_launch_date': launch_date,
                'scraped_date': scraped_date
            }
            for i, match in enumerate(top_matches[:3]):
                row[f'top{i+1}_title'] = match['scraped_title']
                row[f'top{i+1}_similarity'] = match['similarity']
                row[f'top{i+1}_date'] = match['scraped_date']
                row[f'top{i+1}_diff_days'] = match['date_diff_days']
            flattened.append(row)
        unmatched_df = pd.DataFrame(flattened)
        unmatched_path = RAW_DATA_DIR / "unmatched_surveys_for_manual_review.csv"
        unmatched_df.to_csv(unmatched_path, index=False)
        print(f"Unmatched surveys saved to {unmatched_path}")
    
    return surveys


if __name__ == "__main__":
    surveys = preprocess_surveys()
    surveys.to_parquet(f"{RAW_DATA_DIR}/surveys.parquet", index=False)