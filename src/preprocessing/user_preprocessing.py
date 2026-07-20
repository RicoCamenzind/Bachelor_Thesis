"""
Preprocessing for user/panel data.

Loads and cleans panel and history data.
Applies categorical mappings from lookup tables.

Depends on:
    - config/settings.py (for paths)

Referenced by:
    - src/features/user_features.py
"""

import pandas as pd
from typing import Tuple, Dict, Optional, List

from config.settings import (
    PANEL_TABLE,
    FILLED_HISTORY_TABLE,
    PLZ_MAPPING,
    LOOKUP_VARS
)


def clean_numeric_code(value) -> Optional[str]:
    """Convert float-like strings to clean integers (e.g., '8.0' -> '8')."""
    if pd.isna(value):
        return None
    
    str_val = str(value)
    try:
        float_val = float(str_val)
        if float_val == int(float_val):
            return str(int(float_val))
    except (ValueError, TypeError):
        pass
    
    return str_val


def clean_column_codes(panel: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Clean numeric codes in specified columns."""
    panel = panel.copy()
    for col in columns:
        if col in panel.columns:
            panel[col] = panel[col].apply(clean_numeric_code)
    return panel


def load_lookup_mapping(
    lookup_path: str,
    var_name: str,
    label_column: str = 'label_de'
) -> Dict[str, str]:
    """Load code-to-label mapping for a specific variable from lookup file."""
    lookup = pd.read_parquet(lookup_path)
    var_lookup = lookup[lookup['var'] == var_name].copy()
    
    if var_lookup.empty:
        return {}
    
    mapping = {}
    for _, row in var_lookup.iterrows():
        code = clean_numeric_code(row['code'])
        if code is not None:
            mapping[code] = row[label_column]
    
    return mapping


def apply_single_mapping(
    panel: pd.DataFrame,
    col: str,
    lookup_path: str,
    var_name: str,
    label_column: str = 'label_de'
) -> pd.DataFrame:
    """Apply mapping to a single column."""
    if col not in panel.columns:
        return panel
    
    mapping = load_lookup_mapping(lookup_path, var_name, label_column)
    if not mapping:
        return panel
    
    panel[col] = panel[col].apply(
        lambda v: mapping.get(clean_numeric_code(v), 'Unknown') if not pd.isna(v) else 'Unknown'
    )
    return panel


def apply_lookup_mappings(
    panel: pd.DataFrame,
    lookup_path: str,
    column_var_mapping: Optional[Dict[str, str]] = None,
    label_column: str = 'label_de'
) -> pd.DataFrame:
    """Apply lookup mappings to specified columns."""
    if column_var_mapping is None:
        column_var_mapping = {'kanton': 'kanton', 'edu': 'edu', 'gender': 'gender'}
    
    panel = panel.copy()
    for col, var_name in column_var_mapping.items():
        panel = apply_single_mapping(panel, col, lookup_path, var_name, label_column)
    
    return panel


def apply_plz_mapping(panel: pd.DataFrame, plz_mapping_path: str) -> pd.DataFrame:
    """Add Gemeindename based on PLZ code."""
    plz_mapping = pd.read_csv(plz_mapping_path, sep=';', usecols=['PLZ4', 'Gemeindename', 'Kantonskürzel'])
    plz_mapping = plz_mapping.drop_duplicates(subset=['PLZ4'])
    
    panel = panel.merge(
        plz_mapping,
        left_on='plz',
        right_on='PLZ4',
        how='left'
    ).drop(columns=['PLZ4'])
    panel.rename(columns = {'Kantonskürzel': 'kanton_from_plz'}, inplace = True)
    
    return panel


def load_panel_data(
    apply_mappings: bool = True,
    label_column: str = 'label_de',
    column_var_mapping: Optional[Dict[str, str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load panel and filled history data with optional mappings."""
    panel = pd.read_csv(PANEL_TABLE)
    filled_history = pd.read_parquet(FILLED_HISTORY_TABLE, filters=[('generated', '==', False)])
    
    if apply_mappings:
        panel = clean_column_codes(panel, ['kanton', 'edu', 'gender'])
        panel = apply_lookup_mappings(panel, LOOKUP_VARS, column_var_mapping, label_column)
        panel = apply_plz_mapping(panel, PLZ_MAPPING)
    
    return panel, filled_history


if __name__ == "__main__":
    panel, filled_history = load_panel_data(apply_mappings=True)
    
    print(f"Panel shape: {panel.shape}")
    print(f"History shape: {filled_history.shape}")
    print(f"\nPanel columns: {list(panel.columns)}")
    print("\nSample mapped values:")
    for col in ['kanton', 'edu', 'gender', 'Gemeindename', 'kanton_from_plz']:
        if col in panel.columns:
            print(f"  {col}: {panel[col].value_counts().head(3).to_dict()}")