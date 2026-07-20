import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import calendar

import statsmodels.api as sm

from config.settings import (
    FILLED_HISTORY_TABLE,
    SURVEY_LOOKUP_TABLE,
    PLOTS_DIR,
    LAUNCHDATE_TIME_OF_DAY_MAPPING
)


def weekday_rr(surveys):

    day_counts = surveys.groupby('launchdate_weekday')['response_rate'].count()
    day_mappings = [f"{calendar.day_abbr[d]} ({day_counts[d]})" for d in range(0, 7)]

    # figsize = final print width 15 cm = 5.91 in
    fig, ax = plt.subplots(figsize=(5.9, 3.5))

    ax.boxplot(
        [surveys.loc[surveys['launchdate_weekday'] == d, 'response_rate'] for d in range(0, 7)],
        tick_labels=day_mappings
    )

    ax.set(title="Response Rate by Day of the Week",
           xlabel="Day of Week",
           ylabel="Response Rate")

    ax.tick_params(axis='both', labelsize=9)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    ax.title.set_size(10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.set_xticklabels(labels=day_mappings, rotation=35, ha='right', fontsize=8)

    fig.tight_layout()

    plt.savefig(PLOTS_DIR / "seasonality/weekday_rr.png", dpi=300, bbox_inches='tight')


def week_rr(surveys):

    weekly_avg = surveys.groupby('launchdate_week')['response_rate'].mean().reset_index()

    # figsize = final print width 15 cm = 5.91 in
    fig, ax = plt.subplots(figsize=(5.9, 3.2))

    ax.plot(weekly_avg['launchdate_week'],
            weekly_avg['response_rate'],
            linewidth=2,
            color="tab:blue")

    ax.set(title="Average Response Rate by Week of the Year",
           xlabel="Week of Year",
           ylabel="Response Rate")

    ax.tick_params(axis='both', labelsize=9)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    ax.title.set_size(10)
    ax.grid(True, linestyle="--", alpha=0.6)

    fig.tight_layout()

    plt.savefig(PLOTS_DIR / "seasonality/week_rr.png", dpi=300, bbox_inches='tight')


def month_rr(surveys):

    month_counts = surveys.groupby('launchdate_month')['response_rate'].count()
    month_mappings = [f"{calendar.month_abbr[m]} ({month_counts[m]})" for m in range(1, 13)]

    # figsize = final print width 15 cm = 5.91 in
    fig, ax = plt.subplots(figsize=(5.9, 3.5))

    ax.boxplot(
        [surveys.loc[surveys['launchdate_month'] == m, 'response_rate'] for m in range(1, 13)],
        tick_labels=month_mappings
    )

    ax.set_xticklabels(month_mappings, rotation=35, ha='right', fontsize=8)
    ax.set(title="Response Rate by Month",
           xlabel="Month",
           ylabel="Response Rate")
    ax.tick_params(axis='y', labelsize=9)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    ax.title.set_size(10)
    ax.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    plt.savefig(PLOTS_DIR / "seasonality/month_rr.png", dpi=300, bbox_inches='tight')


def weekday_heatmap_rr(surveys):
    time_labels = [f"{tod} ({start}-{end})" for tod, (start,end) in LAUNCHDATE_TIME_OF_DAY_MAPPING.items()]
    
    weekday_map = {i:day for i, day in enumerate(calendar.day_abbr)}
    surveys['weekday_name'] = surveys['launchdate_weekday'].map(weekday_map)
    
    heatmap_mean = surveys.pivot_table(index = 'launchdate_time_of_day',
                                        columns = 'weekday_name',
                                        values = 'response_rate',
                                        aggfunc = 'mean').fillna(np.nan)
    
    heatmap_count = surveys.pivot_table(index = 'launchdate_time_of_day',
                                        columns = 'weekday_name',
                                        values = 'response_rate',
                                        aggfunc = 'count').fillna(0)
    
    annot_text = heatmap_mean.round(2).astype(str) + "\n(n=" + heatmap_count.astype(int).astype(str) + ")"
    
    weekday_order = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    heatmap_mean = heatmap_mean[weekday_order]
    heatmap_count = heatmap_count[weekday_order]
    annot_text = annot_text[weekday_order]
    
    time_order = list(LAUNCHDATE_TIME_OF_DAY_MAPPING.keys())
    heatmap_mean = heatmap_mean.reindex(time_order)
    heatmap_count = heatmap_count.reindex(time_order)
    annot_text = annot_text.reindex(time_order)
    
    # figsize = final print width 15 cm = 5.91 in
    fig, ax = plt.subplots(figsize=(5.9, 3.2))

    sns.heatmap(heatmap_mean,
                annot=annot_text,
                fmt="",
                cmap="YlGnBu",
                linewidths=0.5,
                ax=ax,
                annot_kws={"size": 7},
                cbar_kws={'label': 'Avg. Response Rate', 'shrink': 0.8})

    ax.set_yticklabels(time_labels, rotation=0, fontsize=8)
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=8)
    ax.set_title('Response Rate by Time of Day and Weekday', fontsize=10)
    ax.set_xlabel('Weekday', fontsize=9)
    ax.set_ylabel('Time of Day', fontsize=9)
    fig.tight_layout()

    plt.savefig(PLOTS_DIR / "seasonality/heatmap.png", dpi=300, bbox_inches='tight')

def plot_seasonality():
    surveys = load_data()
    
    weekday_rr(surveys)
    week_rr(surveys)
    month_rr(surveys)
    weekday_heatmap_rr(surveys)




def circular_regression(df, theta):
    
    X = np.column_stack([np.sin(theta), np.cos(theta)])
    X = sm.add_constant(X)
    y = df['response_rate'].values
    model = sm.OLS(y,X).fit()
    amplitude = np.sqrt(model.params[1]**2 + model.params[2]**2)
    phase = np.arctan2(model.params[2], model.params[1])
    
    return model, amplitude, phase


def analyse_month_seasonality(surveys):
    month = surveys['launchdate_month'].astype(int)
    theta = 2 * np.pi * (month-1)/12
    model, amplitude, phase = circular_regression(surveys, theta)
    print("="*60+"\nMonthly Seasonality analysis using Circular Regression\n" + "="*60)
    print(model.summary())
    print(f"Seasonal amplitude: {amplitude:.3f}, Peak at angle {phase:.3f} rad corresponding to the {get_value_from_rad(phase, 12):.0f} month")


def analyse_week_seasonality(surveys):
    theta = 2 * np.pi * (surveys['launchdate_week'] - 1) / 52
    model, amplitude, phase = circular_regression(surveys, theta)
    print("="*60+"\nWeekly Seasonality analysis using Circular Regression\n" + "="*60)
    print(model.summary())
    print(f"Seasonal amplitude: {amplitude:.3f}, Peak at angle {phase:.3f} rad corresponding to the {get_value_from_rad(phase, 52):.0f} week")


def analyse_weekday_seasonality(surveys):
    theta = 2 * np.pi * surveys['launchdate_weekday'] / 7
    model, amplitude, phase = circular_regression(surveys, theta)
    print("="*60+"\nWeekday Seasonality analysis using Circular Regression\n" + "="*60)
    print(model.summary())
    print(f"Seasonal aplitude: {amplitude:.3f}, Peak at angle {phase:.3f} rad corresponding to the {get_value_from_rad(phase, 7):.0f} weekday")


def analyse_time_day_seasonality(surveys):
    theta = 2 * np.pi * (surveys['launchdate_hour']) / 24
    model, amplitude, phase = circular_regression(surveys, theta)
    print("="*60+"\nHourly Seasonality analysis using Circular Regression\n" + "="*60)
    print(model.summary())
    print(f"Seasonal amplitude: {amplitude:.3f}, Peak at angle {phase:.3f} rad corresponding to the {get_value_from_rad(phase, 52):.0f} hour")


def get_value_from_rad(rad, interval):
    return (interval * rad / (2*np.pi)) % interval


def analyse_seasonality():
    surveys = load_data()
    analyse_weekday_seasonality(surveys)
    analyse_month_seasonality(surveys)
    analyse_week_seasonality(surveys)
    analyse_time_day_seasonality(surveys)


def load_data():
    """
    Build a per-survey DataFrame from filled_history (pipeline source, 373 surveys)
    joined with launch-date metadata from lookup_surveys_complete.
    Response rates are computed from the invitation records, not from any
    pre-stored column, ensuring consistency with the prediction pipeline.
    """
    fh = pd.read_parquet(
        FILLED_HISTORY_TABLE,
        filters=[("generated", "==", False)],
        columns=["sid", "db", "completed"],
    )
    survey_stats = (
        fh.groupby(["sid", "db"])
        .agg(
            invite_count=("completed", "count"),
            response_rate=("completed", lambda x: (x == 2).mean()),
        )
        .reset_index()
    )

    lookup = pd.read_parquet(
        SURVEY_LOOKUP_TABLE,
        columns=["sid", "db", "launchdate"],
    )
    lookup["launchdate"] = pd.to_datetime(lookup["launchdate"], utc=False).dt.tz_localize(None)

    surveys = survey_stats.merge(lookup, on=["sid", "db"], how="left")
    surveys = surveys.dropna(subset=["launchdate"])

    surveys["launchdate_weekday"]   = surveys["launchdate"].dt.weekday
    surveys["launchdate_month"]     = surveys["launchdate"].dt.month
    surveys["launchdate_week"]      = surveys["launchdate"].dt.isocalendar().week.astype(int)
    surveys["launchdate_time_of_day"] = surveys["launchdate"].dt.hour.map(
        lambda h: next(
            (label for label, (start, end) in LAUNCHDATE_TIME_OF_DAY_MAPPING.items()
             if (start <= h < end) or (start > end and (h >= start or h < end))),
            "unknown",
        )
    )
    return surveys



if __name__ == "__main__":
    # plot_seasonality()
    analyse_seasonality()
