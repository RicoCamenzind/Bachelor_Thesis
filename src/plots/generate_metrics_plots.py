"""
generate_metrics_plots.py
=========================
Generates 7 figures from stored result files (JSON / CSV).
No raw data loading — runs in seconds.

Figures produced
----------------
  fig_cv_diagram.pdf/png          — sliding-window CV schematic
  fig_baseline_auc_box.pdf/png    — per-fold AUC-ROC boxplot (baseline)
  fig_fold_auc_line.pdf/png       — per-fold AUC-ROC lines (both models)
  fig_model_bar.pdf/png           — grouped bars AUC-PR + AUC-ROC
  fig_feature_importance_bar.pdf/png — horizontal MDI bars (20 features)
  fig_category_importance_bar.pdf/png — importance by category
  fig_person_survey_share.pdf/png — person-level vs survey-level share

Run from repo root:
    python src/plots/generate_metrics_plots.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ── paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.parent
OUT  = ROOT / "Plots" / "final_plots"
OUT.mkdir(parents=True, exist_ok=True)

FOLD_JSON      = ROOT / "Results/response_prediction/fold_results.json"
AGG_JSON       = ROOT / "Results/response_prediction/aggregated_metrics.json"
FEAT_CSV       = ROOT / "Results/response_prediction/feature_importance.csv"
BL_FOLD_JSON   = ROOT / "Results/response_prediction_baseline/fold_results.json"
BL_AGG_JSON    = ROOT / "Results/response_prediction_baseline/aggregated_metrics_matched25.json"
AGG_N10_JSON   = ROOT / "Results/response_prediction_n10/aggregated_metrics.json"
AGG_N1000_JSON = ROOT / "Results/response_prediction_n1000/aggregated_metrics.json"
FEAT_PERF_CSV  = ROOT / "Results/response_prediction_with_perf/feature_importance.csv"

# ── style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.size":        10,
    "axes.labelsize":   10,
    "axes.titlesize":   11,
    "legend.fontsize":  9,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "axes.spines.top":  False,
    "axes.spines.right": False,
})

# Consistent category colours (used across all three importance figures)
CAT_COLOURS = {
    "Historical":   "#4C72B0",
    "Demographic":  "#DD8452",
    "Survey":       "#55A868",
}

FEATURE_CATEGORY = {
    "pit_response_rate":      "Historical",
    "pit_days_since_last":    "Historical",
    "pit_prior_completions":  "Historical",
    "pre_window_completions": "Historical",
    "pit_panel_age_days":     "Historical",
    "pit_avg_delay_hours":    "Historical",
    "pit_participations_90d": "Historical",
    "pit_prior_invitations":  "Historical",
    "pre_window_invitations": "Historical",
    "pit_completion_rate":    "Historical",
    "edu":                    "Demographic",
    "gender":                 "Demographic",
    "lang":                   "Demographic",
    "gebjahr":                "Demographic",
    "cat1_enc":               "Survey",
    "cat2_enc":               "Survey",
    "cat3_enc":               "Survey",
    "launchdate_month":       "Survey",
    "launchdate_weekday":     "Survey",
    "launchdate_year":        "Survey",
}

FEATURE_LABELS = {
    "pit_response_rate":      "Historical RR (PIT)",
    "pit_days_since_last":    "Days since last completion",
    "pit_prior_completions":  "Prior completions (PIT)",
    "pre_window_completions": "Pre-window completions",
    "pit_panel_age_days":     "Panel age (days, PIT)",
    "pit_avg_delay_hours":    "Avg. delay hours (PIT)",
    "pit_participations_90d": "Participations last 90 d",
    "pit_prior_invitations":  "Prior invitations (PIT)",
    "pre_window_invitations": "Pre-window invitations",
    "pit_completion_rate":    "Completion rate (PIT)",
    "edu":                    "Education level",
    "gender":                 "Gender",
    "lang":                   "Language region",
    "gebjahr":                "Birth year",
    "cat1_enc":               "Survey category 1",
    "cat2_enc":               "Survey category 2",
    "cat3_enc":               "Survey category 3",
    "launchdate_month":       "Launch month",
    "launchdate_weekday":     "Launch weekday",
    "launchdate_year":        "Launch year",
}

def _save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  saved {name}")


# ── load data ─────────────────────────────────────────────────────────────────
with open(FOLD_JSON)    as f: _d = json.load(f); full_folds  = _d["folds"] if isinstance(_d, dict) else _d
with open(AGG_JSON)     as f: full_agg    = json.load(f)
with open(BL_FOLD_JSON) as f: _d = json.load(f); _bl_all    = _d["folds"] if isinstance(_d, dict) else _d
with open(BL_AGG_JSON)  as f: bl_agg      = json.load(f)

# Keep only the 25 baseline folds whose test windows match the full model
_full_windows = {(f["test_start"], f["test_end"]) for f in full_folds}
bl_folds = [f for f in _bl_all if (f["test_start"], f["test_end"]) in _full_windows]

feat_df = pd.read_csv(FEAT_CSV)
feat_df["category"] = feat_df["feature"].map(FEATURE_CATEGORY)
feat_df["label"]    = feat_df["feature"].map(FEATURE_LABELS)
feat_df = feat_df.sort_values("mean_importance", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CV DIAGRAM
# ─────────────────────────────────────────────────────────────────────────────
def plot_cv_diagram() -> None:
    """Schematic of the sliding-window cross-validation."""
    folds_to_show = full_folds[:5]

    TRAIN_CLR = "#4C72B0"
    TEST_CLR  = "#C44E52"
    BAR_H     = 0.6
    PAD       = 0.15

    # figsize = final print width \linewidth = 5.9 in
    fig, ax = plt.subplots(figsize=(5.9, 2.8))

    # Convert all dates to float (days since first train_start)
    t0 = pd.Timestamp(folds_to_show[0]["train_start"])

    def days(d: str) -> float:
        return (pd.Timestamp(d) - t0).days

    for i, fold in enumerate(folds_to_show):
        y = len(folds_to_show) - 1 - i
        ts  = days(fold["train_start"])
        te  = days(fold["train_end"])
        tes = days(fold["test_start"])
        tee = days(fold["test_end"])

        ax.barh(y, te - ts, left=ts, height=BAR_H, color=TRAIN_CLR, alpha=0.85)
        ax.barh(y, tee - tes, left=tes, height=BAR_H, color=TEST_CLR, alpha=0.85)
        ax.text(-8, y, f"Fold {fold['fold']}", va="center", ha="right", fontsize=9)

    # x-axis: months
    date_ticks = pd.date_range(
        folds_to_show[0]["train_start"],
        folds_to_show[-1]["test_end"],
        freq="3MS",
    )
    ax.set_xticks([(d - t0).days for d in date_ticks])
    ax.set_xticklabels([d.strftime("%b %Y") for d in date_ticks], rotation=35, ha="right", fontsize=9)

    ax.set_yticks([])
    ax.set_xlim(-50, days(folds_to_show[-1]["test_end"]) + 20)
    ax.set_ylim(-0.6, len(folds_to_show) - 0.4)
    ax.set_xlabel("Date")

    train_patch = mpatches.Patch(color=TRAIN_CLR, alpha=0.85, label="Training window (6 months)")
    test_patch  = mpatches.Patch(color=TEST_CLR,  alpha=0.85, label="Test window (3 months)")
    # Legend placed in lower-right to avoid overlap with the fold bars
    ax.legend(handles=[train_patch, test_patch], loc="lower right", fontsize=9)

    fig.tight_layout()
    _save(fig, "fig_cv_diagram")


# ─────────────────────────────────────────────────────────────────────────────
# 2. BASELINE AUC-ROC BOXPLOT
# ─────────────────────────────────────────────────────────────────────────────
def plot_baseline_auc_box() -> None:
    bl_aucs = [f["metrics"]["auc_roc"] for f in bl_folds]
    mean_v  = np.mean(bl_aucs)
    std_v   = np.std(bl_aucs)

    # native width = 0.55 * 5.9 in = 3.25 in (matches LaTeX include)
    fig, ax = plt.subplots(figsize=(3.25, 4))
    bp = ax.boxplot(
        bl_aucs,
        widths=0.45,
        patch_artist=True,
        medianprops=dict(color="white", linewidth=2),
        boxprops=dict(facecolor="#4C72B0", alpha=0.75),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker="o", markersize=4, markerfacecolor="#4C72B0", alpha=0.5),
    )
    ax.scatter([1], [mean_v], marker="D", color="white", s=40, zorder=5, label=f"Mean = {mean_v:.3f}")
    ax.set_xticks([1])
    ax.set_xticklabels(["Baseline\n(performance score)"])
    ax.set_ylabel("AUC-ROC")
    ax.set_ylim(0.7, 0.935)  # extra headroom so title clears the top y-tick
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9)
    ax.set_title(
        f"Baseline AUC-ROC\n(n={len(bl_aucs)} folds, std={std_v:.3f})",
        pad=8,
    )

    fig.tight_layout()
    _save(fig, "fig_baseline_auc_box")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FOLD AUC-ROC LINE (both models)
# ─────────────────────────────────────────────────────────────────────────────
def plot_fold_auc_line() -> None:
    # Sort both fold lists by test_start date (aligned on matched windows)
    full_sorted = sorted(full_folds, key=lambda x: x["test_start"])
    bl_sorted   = sorted(bl_folds,   key=lambda x: x["test_start"])

    full_aucs = [f["metrics"]["auc_roc"] for f in full_sorted]
    bl_aucs   = [f["metrics"]["auc_roc"] for f in bl_sorted]
    xs        = list(range(1, len(full_aucs) + 1))   # both lists are length 25

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(xs, bl_aucs,   color="#DD8452", marker="o", markersize=4, linewidth=1.4,
            label=f"Baseline  (mean {np.mean(bl_aucs):.3f})")
    ax.plot(xs, full_aucs, color="#4C72B0", marker="s", markersize=4, linewidth=1.4,
            label=f"Full RF model  (mean {np.mean(full_aucs):.3f})")

    ax.set_xlabel("Fold (chronological)")
    ax.set_ylabel("AUC-ROC")
    ax.set_ylim(0.70, 0.92)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()
    _save(fig, "fig_fold_auc_line")


# ─────────────────────────────────────────────────────────────────────────────
# 4. MODEL COMPARISON BAR (AUC-PR + AUC-ROC)
# ─────────────────────────────────────────────────────────────────────────────
def plot_model_bar() -> None:
    metrics = ["AUC-PR", "AUC-ROC"]
    bl_means  = [bl_agg["auc_pr"]["mean"],  bl_agg["auc_roc"]["mean"]]
    bl_stds   = [bl_agg["auc_pr"]["std"],   bl_agg["auc_roc"]["std"]]
    full_means = [full_agg["auc_pr"]["mean"], full_agg["auc_roc"]["mean"]]
    full_stds  = [full_agg["auc_pr"]["std"],  full_agg["auc_roc"]["std"]]

    x      = np.arange(len(metrics))
    width  = 0.32
    # native width = 0.85 * 5.9 in = 5.0 in
    fig, ax = plt.subplots(figsize=(5.0, 3.8))

    ax.bar(x - width/2, bl_means,   width, yerr=bl_stds,   capsize=4,
           color="#DD8452", alpha=0.85, label="Baseline", error_kw=dict(linewidth=1.2))
    ax.bar(x + width/2, full_means, width, yerr=full_stds, capsize=4,
           color="#4C72B0", alpha=0.85, label="Full RF model", error_kw=dict(linewidth=1.2))

    # Place value labels above the error-bar caps (mean + std + small gap)
    GAP = 0.012
    for xi, (bm, bs, fm, fs) in enumerate(zip(bl_means, bl_stds, full_means, full_stds)):
        ax.text(xi - width/2, bm + bs + GAP, f"{bm:.3f}", ha="center", va="bottom", fontsize=9)
        ax.text(xi + width/2, fm + fs + GAP, f"{fm:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score (mean ± std across folds)")
    # Enough headroom for value labels above the tallest error bar
    top = max(bm + bs for bm, bs in zip(bl_means + full_means, bl_stds + full_stds))
    ax.set_ylim(0, top + 0.07)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()
    _save(fig, "fig_model_bar")


# ─────────────────────────────────────────────────────────────────────────────
# 5. FEATURE IMPORTANCE HORIZONTAL BAR
# ─────────────────────────────────────────────────────────────────────────────
def plot_feature_importance_bar() -> None:
    df = feat_df.copy()
    colours = [CAT_COLOURS[df.loc[i, "category"]] for i in df.index]

    fig, ax = plt.subplots(figsize=(7, 6))
    bars = ax.barh(
        df["label"],
        df["mean_importance"],
        xerr=df["std_importance"],
        color=colours,
        alpha=0.85,
        capsize=3,
        error_kw=dict(linewidth=1.0),
        height=0.7,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Mean MDI importance")
    ax.xaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    legend_patches = [mpatches.Patch(color=c, label=k, alpha=0.85)
                      for k, c in CAT_COLOURS.items()]
    ax.legend(handles=legend_patches, loc="lower right")

    fig.tight_layout()
    _save(fig, "fig_feature_importance_bar")


# ─────────────────────────────────────────────────────────────────────────────
# 6. CATEGORY IMPORTANCE BAR
# ─────────────────────────────────────────────────────────────────────────────
def plot_category_importance_bar() -> None:
    cat_totals = (
        feat_df.groupby("category")["mean_importance"]
        .sum()
        .reindex(["Historical", "Demographic", "Survey"])
    )
    colours = [CAT_COLOURS[c] for c in cat_totals.index]

    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    bars = ax.bar(cat_totals.index, cat_totals.values, color=colours, alpha=0.85, width=0.5)

    for bar, val in zip(bars, cat_totals.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.1%}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Summed MDI importance")
    ax.set_ylim(0, 1.0)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    fig.tight_layout()
    _save(fig, "fig_category_importance_bar")


# ─────────────────────────────────────────────────────────────────────────────
# 7. PERSON vs SURVEY SHARE (stacked bar)
# ─────────────────────────────────────────────────────────────────────────────
def plot_person_survey_share() -> None:
    cat_totals = feat_df.groupby("category")["mean_importance"].sum()

    person_share = cat_totals.get("Historical", 0) + cat_totals.get("Demographic", 0)
    survey_share = cat_totals.get("Survey", 0)
    total = person_share + survey_share

    person_share /= total
    survey_share /= total

    # native width = 0.5 * 5.9 in = 2.95 in
    fig, ax = plt.subplots(figsize=(2.95, 4))
    ax.bar(["Feature importance"], [person_share],
           color=CAT_COLOURS["Historical"], alpha=0.85)
    ax.bar(["Feature importance"], [survey_share], bottom=[person_share],
           color=CAT_COLOURS["Survey"], alpha=0.85)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of total MDI importance")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    # No external legend — values and category names are annotated inside the bars

    # Annotate person-level segment (tall enough for two lines)
    ax.text(0, person_share / 2,
            f"Person-level\n{person_share:.1%}",
            ha="center", va="center",
            fontsize=9, color="white", fontweight="bold")
    # Annotate survey-level segment — place just above its midpoint
    ax.text(0, person_share + survey_share / 2,
            f"Survey\n{survey_share:.1%}",
            ha="center", va="center",
            fontsize=8, color="white", fontweight="bold")

    fig.tight_layout()
    _save(fig, "fig_person_survey_share")


# ─────────────────────────────────────────────────────────────────────────────
# 8. TREE-COUNT ROBUSTNESS BAR
# ─────────────────────────────────────────────────────────────────────────────
def plot_tree_count_robustness() -> None:
    """Grouped bar: AUC-PR and Lift@10% for n=10, 500, 1000 trees."""
    with open(AGG_N10_JSON)   as f: agg10   = json.load(f)
    with open(AGG_JSON)        as f: agg500  = json.load(f)
    with open(AGG_N1000_JSON) as f: agg1000 = json.load(f)

    labels  = ["n = 10", "n = 500\n(default)", "n = 1 000"]
    auc_prs = [agg10["auc_pr"]["mean"],  agg500["auc_pr"]["mean"],  agg1000["auc_pr"]["mean"]]
    auc_stds= [agg10["auc_pr"]["std"],   agg500["auc_pr"]["std"],   agg1000["auc_pr"]["std"]]
    lifts   = [agg10["lift_top10"]["mean"], agg500["lift_top10"]["mean"], agg1000["lift_top10"]["mean"]]
    l_stds  = [agg10["lift_top10"]["std"],  agg500["lift_top10"]["std"],  agg1000["lift_top10"]["std"]]

    x     = np.arange(3)
    # native width = \linewidth = 5.9 in; two panels stacked vertically for readability
    fig, axes = plt.subplots(2, 1, figsize=(5.9, 5.0))

    for ax, vals, errs, ylabel, title in [
        (axes[0], auc_prs, auc_stds, "AUC-PR (mean ± std)", "AUC-PR by tree count"),
        (axes[1], lifts,   l_stds,   "Lift@10 % (mean ± std)", "Lift@10 % by tree count"),
    ]:
        bars = ax.bar(x, vals, width=0.5, yerr=errs, capsize=4,
                      color=["#DD8452", "#4C72B0", "#55A868"],
                      alpha=0.85, error_kw=dict(linewidth=1.2))
        # Place value label above the error-bar cap: val + err + small gap
        GAP = 0.01 * (max(vals) + max(errs))
        for bar, v, e in zip(bars, vals, errs):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    v + e + GAP,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        # Enough headroom for value labels
        top = max(v + e for v, e in zip(vals, errs))
        ax.set_ylim(0, top + 0.08 * top)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

    fig.tight_layout()
    _save(fig, "fig_tree_count_robustness")


# ─────────────────────────────────────────────────────────────────────────────
# 9. FEATURE IMPORTANCE WITH PERFORMANCE SCORE (21 features)
# ─────────────────────────────────────────────────────────────────────────────
def plot_feature_importance_with_perf() -> None:
    """Horizontal bar for the 21-feature run (pit_performance_score added)."""
    df = pd.read_csv(FEAT_PERF_CSV)
    perf_cat = {**FEATURE_CATEGORY, "pit_performance_score": "Historical"}
    perf_lbl = {**FEATURE_LABELS,   "pit_performance_score": "Performance score (PIT)"}
    df["category"] = df["feature"].map(perf_cat)
    df["label"]    = df["feature"].map(perf_lbl)
    df = df.sort_values("mean_importance", ascending=False).reset_index(drop=True)
    colours = [CAT_COLOURS[df.loc[i, "category"]] for i in df.index]

    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.barh(df["label"], df["mean_importance"], xerr=df["std_importance"],
            color=colours, alpha=0.85, capsize=3,
            error_kw=dict(linewidth=1.0), height=0.7)
    ax.invert_yaxis()
    ax.set_xlabel("Mean MDI importance")
    ax.xaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    legend_patches = [mpatches.Patch(color=c, label=k, alpha=0.85)
                      for k, c in CAT_COLOURS.items()]
    ax.legend(handles=legend_patches, loc="lower right")
    fig.tight_layout()
    _save(fig, "fig_feature_importance_with_perf")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating metrics plots …")
    plot_cv_diagram()
    plot_baseline_auc_box()
    plot_fold_auc_line()
    plot_model_bar()
    plot_feature_importance_bar()
    plot_category_importance_bar()
    plot_person_survey_share()
    plot_tree_count_robustness()
    plot_feature_importance_with_perf()
    print(f"\nDone — output in {OUT}/")
