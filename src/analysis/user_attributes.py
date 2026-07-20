"""
User attribute EDA.

Generates plots for feature analysis and redundancy detection of the user
clustering features: distributions, correlations, categorical breakdowns,
and feature-block summaries.

Run as a script to regenerate all plots:
    python -m src.analysis.user_attributes
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
from config.settings import PLOTS_DIR, PANEL_CLUSTERED, USER_NUMERICAL_FEATURES, USER_CATEGORICAL_FEATURES


NUMERIC_COLS: list = USER_NUMERICAL_FEATURES
CATEGORICAL_COLS: list = USER_CATEGORICAL_FEATURES

CLUSTER_COL = 'cluster'

# Output directory
PLOTS_OUTPUT_DIR = PLOTS_DIR / "eda" / "user_attributes"


def load_panel_data() -> pd.DataFrame:
    """Load the panel data."""
    return pd.read_parquet(PANEL_CLUSTERED)


def create_correlation_analysis(
    df: pd.DataFrame,
    numeric_cols: list[str],
    figsize: tuple[int, int] = (14, 12),
    threshold_high: float = 0.8,
    threshold_moderate: float = 0.5
) -> None:
    """
    Create a comprehensive correlation analysis plot.
    
    Includes:
    - Correlation heatmap with values
    - Highlighted high correlations
    - Summary of redundant feature pairs
    """
    # Filter to available columns
    available_cols = [c for c in numeric_cols if c in df.columns]
    
    if len(available_cols) < 2:
        print("Not enough numeric columns for correlation analysis")
        return
    
    # Compute correlation matrix
    corr_matrix = df[available_cols].corr()
    
    # Create figure with two subplots
    fig = plt.figure(figsize=figsize)
    
    # Main heatmap
    ax1 = fig.add_axes([0.1, 0.25, 0.65, 0.65])
    
    # Create mask for upper triangle (optional - keep full for readability)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    # Custom colormap centered at 0
    cmap = sns.diverging_palette(250, 15, s=75, l=40, n=9, center='light', as_cmap=True)
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap=cmap,
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.8, 'label': 'Correlation'},
        ax=ax1,
        annot_kws={'size': 8}
    )
    
    ax1.set_title('Feature Correlation Matrix\n(Lower Triangle)', 
                  fontsize=14, fontweight='bold', pad=20)
    
    # Rotate labels for readability
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right', fontsize=9)
    ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0, fontsize=9)
    
    # Find high correlations and create summary
    high_corr_pairs = []
    moderate_corr_pairs = []
    
    for i in range(len(available_cols)):
        for j in range(i + 1, len(available_cols)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) >= threshold_high:
                high_corr_pairs.append((available_cols[i], available_cols[j], corr_val))
            elif abs(corr_val) >= threshold_moderate:
                moderate_corr_pairs.append((available_cols[i], available_cols[j], corr_val))
    
    # Sort by absolute correlation
    high_corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    moderate_corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    
    # Add text summary
    summary_text = "REDUNDANCY ANALYSIS\n" + "=" * 40 + "\n\n"
    
    summary_text += f"HIGH CORRELATION (|r| ≥ {threshold_high}):\n"
    summary_text += "   Consider keeping only ONE from each pair\n\n"
    
    if high_corr_pairs:
        for feat1, feat2, corr in high_corr_pairs:
            summary_text += f"   • {feat1}\n     ↔ {feat2}\n     r = {corr:.3f}\n\n"
    else:
        summary_text += "   None found\n\n"
    
    summary_text += f"MODERATE CORRELATION ({threshold_moderate} ≤ |r| < {threshold_high}):\n"
    summary_text += "   Monitor but likely acceptable\n\n"
    
    if moderate_corr_pairs:
        for feat1, feat2, corr in moderate_corr_pairs[:5]:  # Top 5 only
            summary_text += f"   • {feat1} ↔ {feat2}: r = {corr:.3f}\n"
        if len(moderate_corr_pairs) > 5:
            summary_text += f"   ... and {len(moderate_corr_pairs) - 5} more\n"
    else:
        summary_text += "   None found\n"
    
    # Add text box
    fig.text(0.78, 0.5, summary_text,
             fontsize=9,
             fontfamily='monospace',
             verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, pad=1))
    
    # Save
    output_path = PLOTS_OUTPUT_DIR / "correlation_matrix.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved correlation analysis to {output_path}")
    
    # Also print to console
    print("\n" + "=" * 60)
    print("CORRELATION SUMMARY")
    print("=" * 60)
    
    if high_corr_pairs:
        print(f"\nHIGH CORRELATIONS (|r| ≥ {threshold_high}) - LIKELY REDUNDANT:")
        for feat1, feat2, corr in high_corr_pairs:
            print(f"   {feat1} ↔ {feat2}: r = {corr:.3f}")
    
    if moderate_corr_pairs:
        print(f"\nMODERATE CORRELATIONS ({threshold_moderate} ≤ |r| < {threshold_high}):")
        for feat1, feat2, corr in moderate_corr_pairs:
            print(f"   {feat1} ↔ {feat2}: r = {corr:.3f}")
    
    return high_corr_pairs, moderate_corr_pairs


def create_distribution_summary(
    df: pd.DataFrame,
    numeric_cols: list[str],
) -> None:
    """
    Create a single figure with all numeric distributions.
    2 columns per row so each panel has enough room to be readable.
    """
    available_cols = [c for c in numeric_cols if c in df.columns]
    n_cols = len(available_cols)

    if n_cols == 0:
        print("No numeric columns available")
        return

    # 2 columns per row — each panel gets meaningful width
    N_GRID_COLS = 2
    n_rows = (n_cols + N_GRID_COLS - 1) // N_GRID_COLS

    # native size = \linewidth × (approx 1.8 in per row)
    fig, axes = plt.subplots(n_rows, N_GRID_COLS, figsize=(5.9, n_rows * 2.0))
    axes = axes.flatten() if n_cols > 1 else [axes]

    for idx, col in enumerate(available_cols):
        ax = axes[idx]

        data = df[col].dropna()
        mean_val   = data.mean()
        median_val = data.median()
        std_val    = data.std()

        sns.histplot(data, kde=True, ax=ax, color='steelblue', alpha=0.7)

        ax.axvline(mean_val,   color='red',   linestyle='--', linewidth=1.0,
                   label=f'Mean: {mean_val:.2f}')
        ax.axvline(median_val, color='green', linestyle=':',  linewidth=1.0,
                   label=f'Median: {median_val:.2f}')

        # n= in the title keeps it out of the plot area entirely
        ax.set_title(f"{col.replace('_', ' ').title()}  (n={len(data):,})",
                     fontsize=9, fontweight='bold')
        ax.set_xlabel('')
        ax.tick_params(axis='both', labelsize=8)
        ax.legend(fontsize=8, loc='upper right')

    # Hide empty subplots
    for idx in range(n_cols, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle('Numeric Feature Distributions', fontsize=10, fontweight='bold')
    fig.tight_layout()

    output_path = PLOTS_OUTPUT_DIR / "numeric_distributions.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved distribution summary to {output_path}")


def create_categorical_summary(
    df: pd.DataFrame,
    categorical_cols: list[str],
) -> None:
    """
    Create a single figure with all categorical distributions.
    One panel per row so long education labels have full 5.9 in width.
    """
    available_cols = [c for c in categorical_cols if c in df.columns]
    n_panels = len(available_cols)

    if n_panels == 0:
        print("No categorical columns available")
        return

    def _wrap(label: str, max_chars: int = 35) -> str:
        """Wrap long labels at word boundaries."""
        if len(str(label)) <= max_chars:
            return str(label)
        words = str(label).split()
        lines, current = [], ""
        for word in words:
            if len(current) + len(word) + 1 <= max_chars:
                current = (current + " " + word).lstrip()
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return "\n".join(lines)

    # Compute per-panel height based on its category count
    row_heights = []
    panel_data  = []
    for col in available_cols:
        vc = df[col].value_counts()
        if len(vc) > 15:
            vc = vc.head(15)
            suffix = f" (top 15 of {df[col].nunique()})"
        else:
            suffix = ""
        panel_data.append((col, vc, suffix))
        # 0.35 in per bar + 0.6 in overhead (title + xlabel)
        row_heights.append(max(2.2, len(vc) * 0.35 + 0.6))

    fig, axes = plt.subplots(
        n_panels, 1,
        figsize=(5.9, sum(row_heights)),
        gridspec_kw={"height_ratios": row_heights},
    )
    if n_panels == 1:
        axes = [axes]

    for ax, (col, value_counts, suffix) in zip(axes, panel_data):
        labels = [_wrap(str(lbl)) for lbl in value_counts.index]

        bars = ax.barh(range(len(value_counts)), value_counts.values,
                       color='steelblue', alpha=0.7, height=0.7)
        ax.set_yticks(range(len(value_counts)))
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()

        ax.set_title(f"{col.replace('_', ' ').title()}{suffix}",
                     fontsize=10, fontweight='bold')
        ax.set_xlabel('Count', fontsize=9)
        ax.tick_params(axis='x', labelsize=8)

        x_max = value_counts.values.max()
        for bar, count in zip(bars, value_counts.values):
            ax.text(count + x_max * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f'{count:,}', va='center', fontsize=8)
        ax.set_xlim(0, x_max * 1.18)

    fig.suptitle('Categorical Feature Distributions', fontsize=11, fontweight='bold')
    fig.tight_layout()

    output_path = PLOTS_OUTPUT_DIR / "categorical_distributions.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved categorical summary to {output_path}")


def create_feature_block_analysis(
    df: pd.DataFrame,
    figsize: tuple[int, int] = (16, 10)
) -> None:
    """
    Create a plot showing correlations WITHIN semantic feature blocks.
    Helps identify which features within a block are redundant.
    """
    # Define semantic blocks
    blocks = {
        'Participation Volume': [
            'total_participations', 
            'participations_90d', 
            'participations_180d', 
            'participations_365d'
        ],
        'Response Timing': [
            'avg_response_delay_hours', 
            'median_response_delay_hours'
        ],
        'Completion Quality': [
            'completion_rate', 
            'full_completion_rate'
        ],
        'Tenure & Activity': [
            'panel_age_days', 
            'days_since_last',
            'response_rate'
        ]
    }
    
    # Filter to available columns
    blocks_filtered = {}
    for block_name, cols in blocks.items():
        available = [c for c in cols if c in df.columns]
        if len(available) >= 2:
            blocks_filtered[block_name] = available
    
    if not blocks_filtered:
        print("Not enough features for block analysis")
        return
    
    n_blocks = len(blocks_filtered)
    fig, axes = plt.subplots(1, n_blocks, figsize=figsize)
    
    if n_blocks == 1:
        axes = [axes]
    
    cmap = sns.diverging_palette(250, 15, s=75, l=40, n=9, center='light', as_cmap=True)
    
    for idx, (block_name, cols) in enumerate(blocks_filtered.items()):
        ax = axes[idx]
        
        corr = df[cols].corr()
        
        sns.heatmap(
            corr,
            annot=True,
            fmt='.2f',
            cmap=cmap,
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            ax=ax,
            cbar=idx == n_blocks - 1,  # Only show colorbar on last plot
            annot_kws={'size': 10}
        )
        
        ax.set_title(block_name, fontsize=11, fontweight='bold')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    
    fig.suptitle('Within-Block Feature Correlations\n(High correlation within block = redundancy)', 
                 fontsize=13, fontweight='bold', y=1.05)
    plt.tight_layout()
    
    output_path = PLOTS_OUTPUT_DIR / "feature_block_correlations.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved block analysis to {output_path}")


def create_categorical_vs_numeric_summary(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    figsize: tuple[int, int] = (18, 14)
) -> None:
    """
    Create a summary showing how numeric features vary by key categorical variables.
    
    Layout:
        - Rows = categorical variables (gender, edu, lang)
        - Columns = numeric variables (response_rate, age, ...)
        - Each cell = boxplot showing distribution of that numeric BY that categorical
    """
    # Select key categoricals (low cardinality only)
    key_categoricals = [
        col for col in categorical_cols 
        if col in df.columns and df[col].nunique() <= 10
    ]
    
    available_numerics = [c for c in numeric_cols if c in df.columns]
    
    if not key_categoricals or not available_numerics:
        print("Not enough features for categorical vs numeric analysis")
        return
    
    # Limit for readability
    key_categoricals = key_categoricals[:3]
    key_numerics = available_numerics[:6]
    
    n_rows = len(key_categoricals)
    n_cols = len(key_numerics)
    
    # Create encoding for long categorical values (like education)
    encoding_maps = {}
    for cat_col in key_categoricals:
        unique_vals = df[cat_col].dropna().unique()
        # Encode if any value is longer than 10 characters
        if any(len(str(v)) > 10 for v in unique_vals):
            sorted_vals = sorted(unique_vals, key=str)
            encoding_maps[cat_col] = {val: f"E{i+1}" for i, val in enumerate(sorted_vals)}
    
    # Create figure
    fig, axes = plt.subplots(
        n_rows, n_cols, 
        figsize=figsize,
        constrained_layout=True
    )
    
    # Ensure axes is always 2D
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    # Create each boxplot
    for row_idx, cat_col in enumerate(key_categoricals):
        for col_idx, num_col in enumerate(key_numerics):
            ax = axes[row_idx, col_idx]
            
            # Create a copy with encoded values if needed
            if cat_col in encoding_maps:
                plot_df = df.copy()
                plot_df[cat_col] = plot_df[cat_col].map(encoding_maps[cat_col])
                # Sort by encoded value
                order = sorted(plot_df[cat_col].dropna().unique())
            else:
                plot_df = df
                order = None
            
            # The boxplot: x = categorical groups, y = numeric values
            sns.boxplot(
                data=plot_df, 
                x=cat_col, 
                y=num_col, 
                ax=ax, 
                palette='Set2',
                order=order
            )
            
            # X-axis labels
            ax.set_xticklabels(
                ax.get_xticklabels(), 
                rotation=45, 
                ha='right', 
                fontsize=9
            )
            ax.set_xlabel(cat_col.replace('_', ' ').title(), fontsize=9)
            
            # Y-axis: show numeric label for EVERY cell
            ax.set_ylabel(num_col.replace('_', ' ').title(), fontsize=9)
            
            # Title: only on top row
            if row_idx == 0:
                ax.set_title(
                    num_col.replace('_', ' ').title(), 
                    fontsize=11, 
                    fontweight='bold'
                )
    
    # Build legend text for encoded categoricals
    if encoding_maps:
        legend_text = "LEGEND\n" + "=" * 30 + "\n\n"
        for cat_col, mapping in encoding_maps.items():
            legend_text += f"▶ {cat_col.upper()}\n"
            for original, encoded in sorted(mapping.items(), key=lambda x: x[1]):
                # Truncate very long values
                display_val = str(original)
                if len(display_val) > 40:
                    display_val = display_val[:37] + "..."
                legend_text += f"  {encoded} = {display_val}\n"
            legend_text += "\n"
        
        fig.text(
            1.02, 0.5,
            legend_text.strip(),
            fontsize=9,
            fontfamily='monospace',
            verticalalignment='center',
            horizontalalignment='left',
            transform=fig.transFigure,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9)
        )
    
    fig.suptitle(
        'How Numeric Features Vary by Categorical Groups\n'
        'Each row groups data by a different categorical variable',
        fontsize=14, 
        fontweight='bold'
    )
    
    output_path = PLOTS_OUTPUT_DIR / "categorical_vs_numeric.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved categorical vs numeric summary to {output_path}")


def print_data_summary(df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]) -> None:
    """Print a text summary of the data."""
    print("\n" + "=" * 60)
    print("DATA SUMMARY")
    print("=" * 60)
    
    print(f"\nTotal records: {len(df):,}")
    
    print(f"\nNUMERIC FEATURES ({len([c for c in numeric_cols if c in df.columns])} available):")
    for col in numeric_cols:
        if col in df.columns:
            data = df[col]
            print(f"  {col}:")
            print(f"    Range: [{data.min():.2f}, {data.max():.2f}]")
            print(f"    Mean: {data.mean():.2f}, Median: {data.median():.2f}, Std: {data.std():.2f}")
            print(f"    Missing: {data.isna().sum()} ({data.isna().mean()*100:.1f}%)")
    
    print(f"\nCATEGORICAL FEATURES ({len([c for c in categorical_cols if c in df.columns])} available):")
    for col in categorical_cols:
        if col in df.columns:
            data = df[col]
            print(f"  {col}:")
            print(f"    Unique values: {data.nunique()}")
            print(f"    Top 3: {dict(data.value_counts().head(3))}")
            print(f"    Missing: {data.isna().sum()} ({data.isna().mean()*100:.1f}%)")


def main():
    """
    Main entry point - creates essential EDA plots.
    
    Generates only 5 key plots:
    1. Correlation matrix with redundancy analysis
    2. Feature block correlations (within-group redundancy)
    3. Numeric feature distributions
    4. Categorical feature distributions
    5. Categorical vs Numeric summary
    """
    PLOTS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading data...")
    panel = load_panel_data()
    
    print(f"\n{'=' * 60}")
    print("USER ATTRIBUTE EDA - STREAMLINED")
    print(f"Output directory: {PLOTS_OUTPUT_DIR}")
    print(f"{'=' * 60}")
    
    # Print text summary
    print_data_summary(panel, NUMERIC_COLS, CATEGORICAL_COLS)
    
    # Generate plots
    print("\n[1/5] Creating correlation matrix with redundancy analysis...")
    create_correlation_analysis(panel, NUMERIC_COLS)
    
    print("\n[2/5] Creating feature block correlations...")
    create_feature_block_analysis(panel)
    
    print("\n[3/5] Creating numeric distribution summary...")
    create_distribution_summary(panel, NUMERIC_COLS)
    
    print("\n[4/5] Creating categorical distribution summary...")
    create_categorical_summary(panel, CATEGORICAL_COLS)
    
    print("\n[5/5] Creating categorical vs numeric summary...")
    create_categorical_vs_numeric_summary(panel, NUMERIC_COLS, CATEGORICAL_COLS)
    
    print(f"\n{'=' * 60}")
    print("EDA complete! Generated 5 summary plots.")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()