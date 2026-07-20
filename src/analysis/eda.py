"""
Survey EDA and visualisation module.

Generates exploratory plots for the survey dataset:
  - Response rate distributions (histograms, boxplots, scatter plots)
  - Response rate over time
  - Subscriber / unsubscriber trends
  - Dashboard summaries (response-rate metrics, subscriber activity, time)

Data is sourced directly from filled_history and lookup_surveys_complete via
``_build_surveys_from_filled_history()``, which recomputes response rates from
invitation records (consistent with the prediction pipeline).

Run as a script to regenerate all plots:
    python -m src.analysis.eda
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Optional, List, Tuple, Union
from pathlib import Path

from config.settings import PLOTS_DIR


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_STYLE = {
    'figure.figsize': (5.9, 3.5),
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'font.size': 9,
}

COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'accent': '#F18F01',
    'success': "#1DC745",
    'neutral': '#3B1F2B',
}

RATE_YLIM = (0, 1)

WEEKDAY_LABELS = {
    0: 'Mon',
    1: 'Tue',
    2: 'Wed',
    3: 'Thu',
    4: 'Fri',
    5: 'Sat',
    6: 'Sun'
}

MONTH_LABELS = {
    1: 'Jan',
    2: 'Feb',
    3: 'Mar',
    4: 'Apr',
    5: 'May',
    6: 'Jun',
    7: 'Jul',
    8: 'Aug',
    9: 'Sep',
    10: 'Oct',
    11: 'Nov',
    12: 'Dec'
}


def apply_default_style():
    """Apply default matplotlib style settings."""
    plt.rcParams.update(DEFAULT_STYLE)
    sns.set_theme(style="whitegrid")


def get_weekday_labels(weekdays: List[int]) -> List[str]:
    """Convert numeric weekdays to string labels."""
    return [WEEKDAY_LABELS.get(w, str(w)) for w in weekdays]


def get_month_labels(months: List[int]) -> List[str]:
    """Convert numeric months to string labels."""
    return [MONTH_LABELS.get(m, str(m)) for m in months]


def add_readable_labels(data: pd.DataFrame) -> pd.DataFrame:
    """Add readable weekday and month labels to dataframe."""
    df = data.copy()
    
    if 'launchdate_weekday' in df.columns:
        df['weekday_label'] = df['launchdate_weekday'].map(WEEKDAY_LABELS)
    
    if 'launchdate_month' in df.columns:
        df['month_label'] = df['launchdate_month'].map(MONTH_LABELS)
    
    return df


# ============================================================
# GENERIC PLOTTING FUNCTIONS
# ============================================================

def create_scatter(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    hue: Optional[str] = None,
    size: Optional[str] = None,
    add_regression: bool = False,
    add_correlation: bool = True,
    figsize: Tuple[int, int] = (10, 6),
    alpha: float = 0.6,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """Create a scatter plot with optional regression line and correlation."""
    apply_default_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    scatter_kwargs = {
        'data': data,
        'x': x,
        'y': y,
        'alpha': alpha,
        'ax': ax,
        'color': COLORS['primary'],
    }
    
    if hue:
        scatter_kwargs['hue'] = hue
        scatter_kwargs.pop('color')
    if size:
        scatter_kwargs['size'] = size
    
    sns.scatterplot(**scatter_kwargs)
    
    if add_regression:
        sns.regplot(
            data=data, x=x, y=y, ax=ax,
            scatter=False,
            color=COLORS['secondary'],
            line_kws={'linewidth': 2, 'linestyle': '--'}
        )
    
    if add_correlation:
        valid_data = data[[x, y]].dropna()
        if len(valid_data) > 1:
            corr = valid_data[x].corr(valid_data[y])
            ax.annotate(
                f'r = {corr:.3f}',
                xy=(0.05, 0.95),
                xycoords='axes fraction',
                fontsize=11,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
            )
    
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title or f'{x} vs {y}')
    
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    if show:
        plt.show()
    
    return fig, ax


def create_histogram(
    data: pd.DataFrame,
    x: str,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: str = 'Count',
    bins: Union[int, str, List] = 'auto',
    hue: Optional[str] = None,
    kde: bool = False,
    figsize: Tuple[int, int] = (10, 6),
    xlim: Optional[Tuple[float, float]] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """Create a histogram with optional KDE overlay."""
    apply_default_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    hist_kwargs = {
        'data': data,
        'x': x,
        'bins': bins,
        'kde': kde,
        'ax': ax,
        'color': COLORS['primary'],
    }
    
    if hue:
        hist_kwargs['hue'] = hue
        hist_kwargs.pop('color')
    
    sns.histplot(**hist_kwargs)
    
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel)
    ax.set_title(title or f'Distribution of {x}')
    
    if xlim:
        ax.set_xlim(xlim)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    if show:
        plt.show()
    
    return fig, ax


def create_boxplot(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    hue: Optional[str] = None,
    order: Optional[List] = None,
    figsize: Tuple[int, int] = (12, 6),
    rotate_labels: int = 45,
    show_points: bool = False,
    ylim: Optional[Tuple[float, float]] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """Create a boxplot for comparing distributions across categories."""
    apply_default_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    box_kwargs = {
        'data': data,
        'x': x,
        'y': y,
        'ax': ax,
        'palette': 'viridis',
    }
    
    if hue:
        box_kwargs['hue'] = hue
    if order:
        box_kwargs['order'] = order
    
    sns.boxplot(**box_kwargs)
    
    if show_points:
        strip_kwargs = {
            'data': data,
            'x': x,
            'y': y,
            'ax': ax,
            'color': 'black',
            'alpha': 0.4,
            'size': 4,
        }
        if order:
            strip_kwargs['order'] = order
        sns.stripplot(**strip_kwargs)
    
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title or f'{y} by {x}')
    
    if ylim:
        ax.set_ylim(ylim)
    
    if rotate_labels:
        plt.xticks(rotation=rotate_labels, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    if show:
        plt.show()
    
    return fig, ax


def create_time_series(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    hue: Optional[str] = None,
    marker: str = 'o',
    figsize: Tuple[int, int] = (12, 6),
    rotate_labels: int = 45,
    ylim: Optional[Tuple[float, float]] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """Create a time series line plot."""
    apply_default_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    line_kwargs = {
        'data': data,
        'x': x,
        'y': y,
        'ax': ax,
        'marker': marker,
        'markersize': 6,
    }
    
    if hue:
        line_kwargs['hue'] = hue
    else:
        line_kwargs['color'] = COLORS['primary']
    
    sns.lineplot(**line_kwargs)
    
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title or f'{y} over {x}')
    
    if ylim:
        ax.set_ylim(ylim)
    
    if rotate_labels:
        plt.xticks(rotation=rotate_labels, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    if show:
        plt.show()
    
    return fig, ax


def create_multi_scatter(
    data: pd.DataFrame,
    pairs: List[Tuple[str, str]],
    titles: Optional[List[str]] = None,
    ncols: int = 2,
    figsize_per_plot: Tuple[int, int] = (5, 4),
    add_regression: bool = True,
    ylims: Optional[List[Tuple[float, float]]] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, np.ndarray]:
    """Create multiple scatter plots in a grid layout."""
    apply_default_style()
    
    n_plots = len(pairs)
    nrows = (n_plots + ncols - 1) // ncols
    
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows)
    )
    
    if n_plots == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for i, (x, y) in enumerate(pairs):
        ax = axes[i]
        
        sns.scatterplot(
            data=data, x=x, y=y, ax=ax,
            alpha=0.6, color=COLORS['primary']
        )
        
        if add_regression:
            sns.regplot(
                data=data, x=x, y=y, ax=ax,
                scatter=False,
                color=COLORS['secondary'],
                line_kws={'linewidth': 2, 'linestyle': '--'}
            )
        
        valid_data = data[[x, y]].dropna()
        if len(valid_data) > 1:
            corr = valid_data[x].corr(valid_data[y])
            ax.annotate(
                f'r = {corr:.3f}',
                xy=(0.05, 0.95),
                xycoords='axes fraction',
                fontsize=9,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
            )
        
        title = titles[i] if titles and i < len(titles) else f'{x} vs {y}'
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        
        if ylims and i < len(ylims) and ylims[i]:
            ax.set_ylim(ylims[i])
    
    for i in range(n_plots, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    if show:
        plt.show()
    
    return fig, axes


# ============================================================
# STANDALONE SURVEY PLOTS
# ============================================================

def plot_rr_vs_launchdate_histogram(
    data: pd.DataFrame,
    rr_column: str = 'response_rate',
    period: str = 'month',
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot response rate distribution by launch date period."""
    period_column_map = {
        'year': 'launchdate_year',
        'month': 'launchdate_month',
        'week': 'launchdate_week',
    }
    period_col = period_column_map.get(period, 'launchdate_month')
    
    return create_histogram(
        data=data,
        x=rr_column,
        hue=period_col if period == 'year' else None,
        title=f'Response Rate Distribution by {period.title()}',
        xlabel='Response Rate',
        kde=True,
        xlim=RATE_YLIM,
        save_path=save_path,
        show=show
    )


def plot_rr_vs_invites(
    data: pd.DataFrame,
    invites_column: str = 'amount_of_invites',
    rr_column: str = 'response_rate',
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """Scatter plot of response rate vs number of invites."""
    return create_scatter(
        data=data,
        x=invites_column,
        y=rr_column,
        title='Response Rate vs Number of Invites',
        xlabel='Number of Invites',
        ylabel='Response Rate',
        add_regression=True,
        ylim=RATE_YLIM,
        save_path=save_path,
        show=show
    )


def plot_rr_vs_dropout(
    data: pd.DataFrame,
    dropout_column: str = 'dropout_rate',
    rr_column: str = 'response_rate',
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """Scatter plot of response rate vs dropout rate."""
    return create_scatter(
        data=data,
        x=dropout_column,
        y=rr_column,
        title='Response Rate vs Dropout Rate',
        xlabel='Dropout Rate',
        ylabel='Response Rate',
        add_regression=True,
        xlim=RATE_YLIM,
        ylim=RATE_YLIM,
        save_path=save_path,
        show=show
    )


def plot_subscribers_vs_rr(
    data: pd.DataFrame,
    rr_column: str = 'response_rate',
    subscribers_column: str = 'subscribed_count',
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """Scatter plot of subscribers vs response rate."""
    return create_scatter(
        data=data,
        x=rr_column,
        y=subscribers_column,
        title='Subscribers vs Response Rate',
        xlabel='Response Rate',
        ylabel='Subscribers',
        add_regression=True,
        xlim=RATE_YLIM,
        save_path=save_path,
        show=show
    )


def plot_unsubscribers_vs_rr(
    data: pd.DataFrame,
    rr_column: str = 'response_rate',
    unsubscribers_column: str = 'unsubscribed_count',
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """Scatter plot of unsubscribers vs response rate."""
    return create_scatter(
        data=data,
        x=rr_column,
        y=unsubscribers_column,
        title='Unsubscribers vs Response Rate',
        xlabel='Response Rate',
        ylabel='Unsubscribers',
        add_regression=True,
        xlim=RATE_YLIM,
        save_path=save_path,
        show=show
    )


def plot_dropout_vs_subscribers(
    data: pd.DataFrame,
    subscribers_column: str = 'subscribed_count',
    dropout_column: str = 'dropout_rate',
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """Scatter plot of dropout rate vs new subscribers."""
    return create_scatter(
        data=data,
        x=subscribers_column,
        y=dropout_column,
        title='Dropout Rate vs New Subscribers',
        xlabel='New Subscribers',
        ylabel='Dropout Rate',
        add_regression=True,
        ylim=RATE_YLIM,
        save_path=save_path,
        show=show
    )


def plot_rr_boxplot_by_period(
    data: pd.DataFrame,
    rr_column: str = 'response_rate',
    period: str = 'month',
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """Boxplot of response rate grouped by time period."""
    df = add_readable_labels(data)
    
    if period == 'month':
        x_col = 'month_label'
        month_order = list(MONTH_LABELS.values())
        available_months = df['month_label'].dropna().unique()
        order = [m for m in month_order if m in available_months]
        xlabel = 'Month'
    elif period == 'week':
        x_col = 'weekday_label'
        order = list(WEEKDAY_LABELS.values())
        xlabel = 'Weekday'
    else:
        x_col = 'launchdate_year'
        df_sorted = df.sort_values('launchdate_year')
        order = df_sorted['launchdate_year'].dropna().unique().tolist()
        xlabel = 'Year'
    
    return create_boxplot(
        data=df,
        x=x_col,
        y=rr_column,
        title=f'Response Rate by {period.title()}',
        xlabel=xlabel,
        ylabel='Response Rate',
        order=order,
        show_points=True,
        ylim=RATE_YLIM,
        rotate_labels=0 if period in ['week', 'year'] else 45,
        save_path=save_path,
        show=show
    )


def plot_rr_over_time(
    data: pd.DataFrame,
    date_column: str = 'launchdate',
    rr_column: str = 'response_rate',
    add_trend: bool = True,
    figsize: Tuple[int, int] = (14, 6),
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Scatter plot showing response rate for each survey over time.
    
    Each dot represents a single survey, with x = launch date and y = response rate.
    Optionally includes a trend line (LOWESS smoother).
    """
    apply_default_style()
    
    df = data.copy()
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.dropna(subset=[date_column, rr_column])
    df = df.sort_values(date_column)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Use matplotlib directly instead of seaborn for datetime x-axis
    ax.scatter(
        df[date_column],
        df[rr_column],
        alpha=0.6,
        color=COLORS['primary'],
        s=50
    )
    
    # Add trend line
    if add_trend and len(df) > 5:
        try:
            from scipy.ndimage import uniform_filter1d
            
            y_values = df[rr_column].values.astype(float)
            x_values = df[date_column].values
            
            # Apply moving average smoothing
            window_size = max(5, len(y_values) // 20) # moving avg looks at the 5 nearest neighbors, but not more than 5% of the data
            y_smooth = uniform_filter1d(y_values, size=window_size, mode='nearest')
            
            ax.plot(
                x_values, y_smooth,
                color=COLORS['secondary'],
                linewidth=2,
                linestyle='-',
                label='Trend (Moving Avg)',
                alpha=0.8
            )
            ax.legend()
        except ImportError:
            pass
    
    ax.set_xlabel('Launch Date')
    ax.set_ylabel('Response Rate')
    ax.set_title('Response Rate Over Time (Individual Surveys)')
    ax.set_ylim(RATE_YLIM)
    
    # Format x-axis dates
    fig.autofmt_xdate()
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    if show:
        plt.show()
    
    return fig, ax


def plot_survey_sankey(
    data: pd.DataFrame,
    invites_column: str = 'amount_of_invites',
    started_column: str = 'started',
    completed_column: str = 'completed',
    dropped_column: str = 'dropped',
    title: str = 'Survey Response Flow',
    save_path: Optional[str] = None,
    show: bool = True
):
    """Create a Sankey diagram showing survey response flow."""
    total_invites = data[invites_column].sum()
    total_started = data[started_column].sum() if started_column in data.columns else 0
    total_completed = data[completed_column].sum() if completed_column in data.columns else 0
    total_dropped = data[dropped_column].sum() if dropped_column in data.columns else total_started - total_completed
    total_not_started = total_invites - total_started
    
    labels = ['Invites', 'Started', 'Not Started', 'Completed', 'Dropped']
    sources = [0, 0, 1, 1]
    targets = [1, 2, 3, 4]
    values = [total_started, total_not_started, total_completed, total_dropped]
    
    try:
        import plotly.graph_objects as go
        
        fig = go.Figure(data=[go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=labels,
                color=[COLORS['primary'], COLORS['secondary'], 
                       COLORS['accent'], COLORS['success'], COLORS['neutral']]
            ),
            link=dict(
                source=sources,
                target=targets,
                value=values,
            )
        )])
        
        fig.update_layout(
            title_text=title,
            font_size=12,
            width=1200,
            height=800,
        )
        
        if save_path:
            fig.write_image(save_path)
            print(f"Saved plot to {save_path}")
        
        if show:
            fig.show()
        
        return fig
        
    except ImportError:
        print("Plotly not installed. Creating simplified bar chart instead.")
        print("Install plotly with: pip install plotly kaleido")
        
        apply_default_style()
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bar_data = {
            'Stage': labels,
            'Count': [total_invites, total_started, total_not_started, total_completed, total_dropped]
        }
        colors = [COLORS['primary'], COLORS['secondary'], COLORS['accent'], 
                  COLORS['success'], COLORS['neutral']]
        
        ax.bar(bar_data['Stage'], bar_data['Count'], color=colors)
        ax.set_ylabel('Count')
        ax.set_title(title + ' (Simplified)')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {save_path}")
        
        if show:
            plt.show()
        
        return fig


# ============================================================
# DASHBOARD: RESPONSE RATE METRICS
# ============================================================

def create_rr_metrics_dashboard(
    data: pd.DataFrame,
    rr_column: str = 'response_rate',
    invites_column: str = 'amount_of_invites',
    dropout_column: str = 'dropout_rate',
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Dashboard focusing on response rate metrics.
    
    Plots:
        - RR Distribution (histogram)
        - RR vs Invites (scatter)
        - RR vs Dropout Rate (scatter)
    """
    apply_default_style()
    
    # 3 rows × 1 col so each title has the full width and never overlaps
    # native size = \linewidth = 5.9 in; ~2 in per row
    fig, axes = plt.subplots(3, 1, figsize=(5.9, 6.0))

    # 1. Response Rate Histogram
    sns.histplot(data=data, x=rr_column, kde=True, ax=axes[0], color=COLORS['primary'])
    axes[0].set_title('Response Rate Distribution')
    axes[0].set_xlabel('Response Rate')
    axes[0].set_xlim(RATE_YLIM)

    # 2. RR vs Invites
    sns.scatterplot(data=data, x=invites_column, y=rr_column, ax=axes[1], alpha=0.6)
    sns.regplot(data=data, x=invites_column, y=rr_column, ax=axes[1], scatter=False, color='red')
    axes[1].set_title('Response Rate vs Number of Invitations')
    axes[1].set_ylim(RATE_YLIM)

    # 3. RR vs Dropout
    if dropout_column in data.columns:
        sns.scatterplot(data=data, x=dropout_column, y=rr_column, ax=axes[2], alpha=0.6)
        sns.regplot(data=data, x=dropout_column, y=rr_column, ax=axes[2], scatter=False, color='red')
        axes[2].set_title('Response Rate vs Dropout Rate')
        axes[2].set_xlim(RATE_YLIM)
        axes[2].set_ylim(RATE_YLIM)
    else:
        axes[2].text(0.5, 0.5, 'No dropout data', ha='center', va='center',
                     transform=axes[2].transAxes)
        axes[2].set_title('Response Rate vs Dropout Rate')

    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved dashboard to {save_path}")
    
    if show:
        plt.show()
    
    return fig, axes


# ============================================================
# DASHBOARD: SUBSCRIBER ENGAGEMENT
# ============================================================

def create_subscriber_dashboard(
    data: pd.DataFrame,
    rr_column: str = 'response_rate',
    subscribers_column: str = 'subscribed_count',
    unsubscribers_column: str = 'unsubscribed_count',
    dropout_column: str = 'dropout_rate',
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Dashboard focusing on subscriber engagement.
    
    Plots:
        - Subscribers vs RR (scatter)
        - Unsubscribers vs RR (scatter)
        - Dropout Rate vs Subscribers (scatter)
    """
    apply_default_style()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Subscribers vs Response Rate
    if subscribers_column in data.columns:
        sns.scatterplot(
            data=data, x=rr_column, y=subscribers_column,
            ax=axes[0], alpha=0.6, color=COLORS['primary']
        )
        sns.regplot(
            data=data, x=rr_column, y=subscribers_column,
            ax=axes[0], scatter=False, color='red'
        )
        axes[0].set_title('Subscribers vs Response Rate')
        axes[0].set_xlabel('Response Rate')
        axes[0].set_ylabel('Subscribers')
        axes[0].set_xlim(RATE_YLIM)
    else:
        axes[0].text(0.5, 0.5, 'No subscriber data', ha='center', va='center', transform=axes[0].transAxes)
        axes[0].set_title('Subscribers vs Response Rate')
    
    # 2. Unsubscribers vs Response Rate
    if unsubscribers_column in data.columns:
        sns.scatterplot(
            data=data, x=rr_column, y=unsubscribers_column,
            ax=axes[1], alpha=0.6, color=COLORS['secondary']
        )
        sns.regplot(
            data=data, x=rr_column, y=unsubscribers_column,
            ax=axes[1], scatter=False, color='red'
        )
        axes[1].set_title('Unsubscribers vs Response Rate')
        axes[1].set_xlabel('Response Rate')
        axes[1].set_ylabel('Unsubscribers')
        axes[1].set_xlim(RATE_YLIM)
    else:
        axes[1].text(0.5, 0.5, 'No unsubscriber data', ha='center', va='center', transform=axes[1].transAxes)
        axes[1].set_title('Unsubscribers vs Response Rate')
    
    # 3. Dropout Rate vs Subscribers
    if dropout_column in data.columns and subscribers_column in data.columns:
        sns.scatterplot(data=data, x=subscribers_column, y=dropout_column, ax=axes[2], alpha=0.6)
        sns.regplot(data=data, x=subscribers_column, y=dropout_column, ax=axes[2], scatter=False, color='red')
        axes[2].set_title('Dropout Rate vs Subscribers')
        axes[2].set_xlabel('Subscribers')
        axes[2].set_ylabel('Dropout Rate')
        axes[2].set_ylim(RATE_YLIM)
    else:
        axes[2].text(0.5, 0.5, 'Missing data', ha='center', va='center', transform=axes[2].transAxes)
        axes[2].set_title('Dropout Rate vs Subscribers')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved dashboard to {save_path}")
    
    if show:
        plt.show()
    
    return fig, axes


# ============================================================
# DASHBOARD: TIME-BASED ANALYSIS
# ============================================================

def create_time_dashboard(
    data: pd.DataFrame,
    date_column: str = 'launchdate',
    rr_column: str = 'response_rate',
    invites_column: str = 'amount_of_invites',
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Dashboard focusing on time-based analysis.
    
    Layout (2x3):
        Row 1: RR Over Time (scatter) | Avg RR by Month (line) | Invites by Month (bar)
        Row 2: RR by Year (boxplot)   | RR by Weekday (boxplot) | (empty)
    """
    apply_default_style()
    df = add_readable_labels(data)
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.dropna(subset=[date_column, rr_column])
    df = df.sort_values(date_column)
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    
    # Define orders
    month_order = list(MONTH_LABELS.values())
    available_months = df['month_label'].dropna().unique()
    month_order_filtered = [m for m in month_order if m in available_months]
    weekday_order = list(WEEKDAY_LABELS.values())
    
    # Row 1, Col 1: RR Over Time (individual surveys) - use matplotlib directly
    axes[0, 0].scatter(
        df[date_column],
        df[rr_column],
        alpha=0.6,
        color=COLORS['primary'],
        s=50
    )
    # Add trend line
    if len(df) > 5:
        try:
            from scipy.ndimage import uniform_filter1d
            y_values = df[rr_column].values.astype(float)
            x_values = df[date_column].values
            window_size = max(5, len(y_values) // 20)
            y_smooth = uniform_filter1d(y_values, size=window_size, mode='nearest')
            axes[0, 0].plot(x_values, y_smooth, color=COLORS['secondary'], linewidth=2, alpha=0.8)
        except ImportError:
            pass
    axes[0, 0].set_title('Response Rate Over Time')
    axes[0, 0].set_xlabel('Launch Date')
    axes[0, 0].set_ylabel('Response Rate')
    axes[0, 0].set_ylim(RATE_YLIM)
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Row 1, Col 2: Avg RR by Month (line)
    monthly_rr = df.groupby('month_label')[rr_column].mean().reset_index()
    monthly_rr['month_order'] = monthly_rr['month_label'].map({v: k for k, v in MONTH_LABELS.items()})
    monthly_rr = monthly_rr.sort_values('month_order')
    sns.lineplot(data=monthly_rr, x='month_label', y=rr_column, ax=axes[0, 1], marker='o')
    axes[0, 1].set_title('Average Response Rate by Month')
    axes[0, 1].set_xlabel('Month')
    axes[0, 1].set_ylabel('Response Rate')
    axes[0, 1].set_ylim(RATE_YLIM)
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Row 1, Col 3: Invites by Month (bar)
    monthly_invites = df.groupby('month_label')[invites_column].sum().reset_index()
    monthly_invites['month_order'] = monthly_invites['month_label'].map({v: k for k, v in MONTH_LABELS.items()})
    monthly_invites = monthly_invites.sort_values('month_order')
    sns.barplot(data=monthly_invites, x='month_label', y=invites_column, ax=axes[0, 2], 
                color=COLORS['primary'], order=month_order_filtered)
    axes[0, 2].set_title('Total Invites by Month')
    axes[0, 2].set_xlabel('Month')
    axes[0, 2].set_ylabel('Invites')
    axes[0, 2].tick_params(axis='x', rotation=45)
    
    # Row 2, Col 1: RR by Year (boxplot)
    if df['launchdate_year'].nunique() > 1:
        sns.boxplot(data=df, x='launchdate_year', y=rr_column, ax=axes[1, 0])
        axes[1, 0].set_title('Response Rate by Year')
        axes[1, 0].set_xlabel('Year')
    else:
        sns.boxplot(data=df, x='month_label', y=rr_column, ax=axes[1, 0], order=month_order_filtered)
        axes[1, 0].set_title('Response Rate by Month')
        axes[1, 0].set_xlabel('Month')
        axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].set_ylabel('Response Rate')
    axes[1, 0].set_ylim(RATE_YLIM)
    
    # Row 2, Col 2: RR by Weekday (boxplot)
    if 'weekday_label' in df.columns:
        sns.boxplot(data=df, x='weekday_label', y=rr_column, ax=axes[1, 1], order=weekday_order)
        axes[1, 1].set_title('Response Rate by Weekday')
        axes[1, 1].set_xlabel('Weekday')
        axes[1, 1].set_ylabel('Response Rate')
        axes[1, 1].set_ylim(RATE_YLIM)
    else:
        axes[1, 1].text(0.5, 0.5, 'No weekday data', ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Response Rate by Weekday')
    
    # Row 2, Col 3: Hide empty plot
    axes[1, 2].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved dashboard to {save_path}")
    
    if show:
        plt.show()
    
    return fig, axes


# ============================================================
# COMBINED DASHBOARD (ALL IN ONE)
# ============================================================

def create_full_dashboard(
    data: pd.DataFrame,
    date_column: str = 'launchdate',
    rr_column: str = 'response_rate',
    invites_column: str = 'amount_of_invites',
    dropout_column: str = 'dropout_rate',
    subscribers_column: str = 'subscribed_count',
    unsubscribers_column: str = 'unsubscribed_count',
    save_path: Optional[str] = None,
    show: bool = True
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Full comprehensive dashboard with all visualizations.
    
    Layout (2x5):
        Row 1: RR Histogram | RR vs Invites | RR vs Dropout | Subs vs RR | Unsubs vs RR
        Row 2: RR Over Time | Avg RR/Month  | Invites/Month | RR by Year | RR by Weekday
    """
    apply_default_style()
    df = add_readable_labels(data)
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.dropna(subset=[date_column, rr_column])
    df = df.sort_values(date_column)
    
    fig, axes = plt.subplots(2, 5, figsize=(30, 10))
    
    # Define orders
    month_order = list(MONTH_LABELS.values())
    available_months = df['month_label'].dropna().unique()
    month_order_filtered = [m for m in month_order if m in available_months]
    weekday_order = list(WEEKDAY_LABELS.values())
    
    # ========== ROW 1 ==========
    
    # Row 1, Col 1: Response Rate Histogram
    sns.histplot(data=df, x=rr_column, kde=True, ax=axes[0, 0], color=COLORS['primary'])
    axes[0, 0].set_title('Response Rate Distribution')
    axes[0, 0].set_xlabel('Response Rate')
    axes[0, 0].set_xlim(RATE_YLIM)
    
    # Row 1, Col 2: RR vs Invites
    sns.scatterplot(data=df, x=invites_column, y=rr_column, ax=axes[0, 1], alpha=0.6)
    sns.regplot(data=df, x=invites_column, y=rr_column, ax=axes[0, 1], scatter=False, color='red')
    axes[0, 1].set_title('Response Rate vs Invites')
    axes[0, 1].set_ylim(RATE_YLIM)
    
    # Row 1, Col 3: RR vs Dropout
    if dropout_column in df.columns:
        sns.scatterplot(data=df, x=dropout_column, y=rr_column, ax=axes[0, 2], alpha=0.6)
        sns.regplot(data=df, x=dropout_column, y=rr_column, ax=axes[0, 2], scatter=False, color='red')
        axes[0, 2].set_xlim(RATE_YLIM)
        axes[0, 2].set_ylim(RATE_YLIM)
    else:
        axes[0, 2].text(0.5, 0.5, 'No dropout data', ha='center', va='center', transform=axes[0, 2].transAxes)
    axes[0, 2].set_title('Response Rate vs Dropout Rate')
    
    # Row 1, Col 4: Subscribers vs RR
    if subscribers_column in df.columns:
        sns.scatterplot(data=df, x=rr_column, y=subscribers_column, ax=axes[0, 3], alpha=0.6, color=COLORS['primary'])
        sns.regplot(data=df, x=rr_column, y=subscribers_column, ax=axes[0, 3], scatter=False, color='red')
        axes[0, 3].set_xlim(RATE_YLIM)
    else:
        axes[0, 3].text(0.5, 0.5, 'No subscriber data', ha='center', va='center', transform=axes[0, 3].transAxes)
    axes[0, 3].set_title('Subscribers vs Response Rate')
    axes[0, 3].set_xlabel('Response Rate')
    axes[0, 3].set_ylabel('Subscribers')
    
    # Row 1, Col 5: Unsubscribers vs RR
    if unsubscribers_column in df.columns:
        sns.scatterplot(data=df, x=rr_column, y=unsubscribers_column, ax=axes[0, 4], alpha=0.6, color=COLORS['secondary'])
        sns.regplot(data=df, x=rr_column, y=unsubscribers_column, ax=axes[0, 4], scatter=False, color='red')
        axes[0, 4].set_xlim(RATE_YLIM)
    else:
        axes[0, 4].text(0.5, 0.5, 'No unsubscriber data', ha='center', va='center', transform=axes[0, 4].transAxes)
    axes[0, 4].set_title('Unsubscribers vs Response Rate')
    axes[0, 4].set_xlabel('Response Rate')
    axes[0, 4].set_ylabel('Unsubscribers')
    
    # ========== ROW 2 ==========
    
    # Row 2, Col 1: RR Over Time (use matplotlib directly)
    axes[1, 0].scatter(
        df[date_column],
        df[rr_column],
        alpha=0.6,
        color=COLORS['primary'],
        s=30
    )
    if len(df) > 5:
        try:
            from scipy.ndimage import uniform_filter1d
            y_values = df[rr_column].values.astype(float)
            x_values = df[date_column].values
            window_size = max(5, len(y_values) // 20)
            y_smooth = uniform_filter1d(y_values, size=window_size, mode='nearest')
            axes[1, 0].plot(x_values, y_smooth, color=COLORS['secondary'], linewidth=2, alpha=0.8)
        except ImportError:
            pass
    axes[1, 0].set_title('Response Rate Over Time')
    axes[1, 0].set_xlabel('Launch Date')
    axes[1, 0].set_ylabel('Response Rate')
    axes[1, 0].set_ylim(RATE_YLIM)
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Row 2, Col 2: Avg RR by Month (line)
    monthly_rr = df.groupby('month_label')[rr_column].mean().reset_index()
    monthly_rr['month_order'] = monthly_rr['month_label'].map({v: k for k, v in MONTH_LABELS.items()})
    monthly_rr = monthly_rr.sort_values('month_order')
    sns.lineplot(data=monthly_rr, x='month_label', y=rr_column, ax=axes[1, 1], marker='o')
    axes[1, 1].set_title('Avg Response Rate by Month')
    axes[1, 1].set_xlabel('Month')
    axes[1, 1].set_ylabel('Response Rate')
    axes[1, 1].set_ylim(RATE_YLIM)
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    # Row 2, Col 3: Invites by Month (bar)
    monthly_invites = df.groupby('month_label')[invites_column].sum().reset_index()
    monthly_invites['month_order'] = monthly_invites['month_label'].map({v: k for k, v in MONTH_LABELS.items()})
    monthly_invites = monthly_invites.sort_values('month_order')
    sns.barplot(data=monthly_invites, x='month_label', y=invites_column, ax=axes[1, 2], 
                color=COLORS['primary'], order=month_order_filtered)
    axes[1, 2].set_title('Total Invites by Month')
    axes[1, 2].set_xlabel('Month')
    axes[1, 2].set_ylabel('Invites')
    axes[1, 2].tick_params(axis='x', rotation=45)
    
    # Row 2, Col 4: RR by Year (boxplot)
    if df['launchdate_year'].nunique() > 1:
        sns.boxplot(data=df, x='launchdate_year', y=rr_column, ax=axes[1, 3])
        axes[1, 3].set_title('Response Rate by Year')
        axes[1, 3].set_xlabel('Year')
    else:
        sns.boxplot(data=df, x='month_label', y=rr_column, ax=axes[1, 3], order=month_order_filtered)
        axes[1, 3].set_title('Response Rate by Month')
        axes[1, 3].set_xlabel('Month')
        axes[1, 3].tick_params(axis='x', rotation=45)
    axes[1, 3].set_ylabel('Response Rate')
    axes[1, 3].set_ylim(RATE_YLIM)
    
    # Row 2, Col 5: RR by Weekday (boxplot)
    if 'weekday_label' in df.columns:
        sns.boxplot(data=df, x='weekday_label', y=rr_column, ax=axes[1, 4], order=weekday_order)
        axes[1, 4].set_title('Response Rate by Weekday')
        axes[1, 4].set_xlabel('Weekday')
        axes[1, 4].set_ylabel('Response Rate')
        axes[1, 4].set_ylim(RATE_YLIM)
    else:
        axes[1, 4].text(0.5, 0.5, 'No weekday data', ha='center', va='center', transform=axes[1, 4].transAxes)
        axes[1, 4].set_title('Response Rate by Weekday')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved dashboard to {save_path}")
    
    if show:
        plt.show()
    
    return fig, axes


# ============================================================
# MAIN EXECUTION
# ============================================================

def _build_surveys_from_filled_history() -> pd.DataFrame:
    """
    Build a per-survey DataFrame from filled_history (373 surveys, pipeline
    source) joined with lookup_surveys_complete for metadata columns
    (dropout_rate, subscribed_count, launchdate, etc.).
    The response_rate column is computed from the invitation records, not
    taken from any pre-stored column, ensuring consistency with the model.
    """
    import pyarrow.parquet as pq
    from config.settings import FILLED_HISTORY_TABLE, SURVEY_LOOKUP_TABLE

    fh = pd.read_parquet(
        FILLED_HISTORY_TABLE,
        filters=[("generated", "==", False)],
        columns=["sid", "db", "completed"],
    )
    survey_stats = (
        fh.groupby(["sid", "db"])
        .agg(
            amount_of_invites=("completed", "count"),
            response_rate=("completed", lambda x: (x == 2).mean()),
        )
        .reset_index()
    )

    lookup = pd.read_parquet(
        SURVEY_LOOKUP_TABLE,
        columns=["sid", "db", "launchdate", "dropout_rate",
                 "subscribed_count", "unsubscribed_count",
                 "dropouts", "completions"],
    )
    lookup["launchdate"] = pd.to_datetime(lookup["launchdate"], utc=False).dt.tz_localize(None)

    surveys = survey_stats.merge(lookup, on=["sid", "db"], how="left")
    return surveys


def main():
    """Main function to generate all survey plots."""

    surveys = _build_surveys_from_filled_history()

    print("=" * 60)
    print("  SURVEY DATA VISUALIZATION  (source: filled_history, 373 surveys)")
    print("=" * 60)
    print(f"\nLoaded {len(surveys)} surveys")
    print(f"Columns: {list(surveys.columns)}")
    
    output_dir = Path(PLOTS_DIR/"eda/survey_attributes")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate dashboards
    create_rr_metrics_dashboard(
        surveys,
        save_path=output_dir / 'dashboard_rr_metrics.png'
    )
    
    create_subscriber_dashboard(
        surveys,
        save_path=output_dir / 'dashboard_subscribers.png'
    )
    
    create_time_dashboard(
        surveys,
        save_path=output_dir / 'dashboard_time.png'
    )
    
    create_full_dashboard(
        surveys,
        save_path=output_dir / 'dashboard_full.png'
    )
    
    # Generate standalone RR over time plot
    plot_rr_over_time(
        surveys,
        save_path=output_dir / 'rr_over_time.png'
    )
    
    print("\n" + "=" * 60)
    print("  AVAILABLE FUNCTIONS")
    print("=" * 60)
    print("\nStandalone plots:")
    print("  - plot_rr_vs_launchdate_histogram()")
    print("  - plot_rr_vs_invites()")
    print("  - plot_rr_vs_dropout()")
    print("  - plot_subscribers_vs_rr()")
    print("  - plot_unsubscribers_vs_rr()")
    print("  - plot_dropout_vs_subscribers()")
    print("  - plot_rr_boxplot_by_period()")
    print("  - plot_rr_over_time()")
    print("  - plot_survey_sankey()")
    print("\nDashboards:")
    print("  - create_rr_metrics_dashboard()")
    print("  - create_subscriber_dashboard()")
    print("  - create_time_dashboard()")
    print("  - create_full_dashboard()")
    
    return surveys


if __name__ == "__main__":
    main()