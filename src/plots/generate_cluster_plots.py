"""
generate_cluster_plots.py
=========================
Standalone regeneration of the two clustering-result figures for the thesis.
Reads from saved parquet files — no pipeline re-run required.

Figures produced
----------------
  fig_cluster_model_comparison.pdf/png  — downstream validation (2 panels)
  fig_cluster_consistency_dist.pdf/png  — per-survey consistency histogram

Run from repo root:
    python src/plots/generate_cluster_plots.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.parent
OUT  = ROOT / "Plots" / "final_plots"
OUT.mkdir(parents=True, exist_ok=True)

PROC = ROOT / "data" / "processed"

# Thresholds from config (hard-coded here for standalone use)
CONSISTENCY_GOOD    = 0.75
CONSISTENCY_CAUTION = 0.60
CV_FOLDS = 5

plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.size":         9,
    "axes.labelsize":    9,
    "axes.titlesize":    10,
    "legend.fontsize":   8,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


def _save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  saved {name}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. CLUSTER MODEL COMPARISON  (2 panels, full 15 cm width)
# ─────────────────────────────────────────────────────────────────────────────
def plot_cluster_model_comparison() -> None:
    df = pd.read_parquet(PROC / "phase5_user_validation_results.parquet")

    metrics = ["R²", "RMSE", "MAE"]
    metric_keys = {"R²": "R2", "RMSE": "RMSE", "MAE": "MAE"}

    baseline_vals, baseline_stds = [], []
    cluster_vals, cluster_stds  = [], []
    for m in metrics:
        key = metric_keys[m]
        sub = df[df["metric"] == key]
        baseline_vals.append(sub["baseline"].mean())
        baseline_stds.append(sub["baseline"].std())
        cluster_vals.append(sub["cluster_model"].mean())
        cluster_stds.append(sub["cluster_model"].std())

    # Improvement percentages (same formula as pipeline code)
    baseline_r2   = baseline_vals[0]
    baseline_rmse = baseline_vals[1]
    baseline_mae  = baseline_vals[2]
    cluster_r2    = cluster_vals[0]
    cluster_rmse  = cluster_vals[1]
    cluster_mae   = cluster_vals[2]

    imp_r2   = (cluster_r2   - baseline_r2)   / (abs(baseline_r2)   + 1e-6) * 100
    imp_rmse_pct = (baseline_rmse - cluster_rmse) / (abs(baseline_rmse) + 1e-6) * 100
    imp_mae_pct  = (baseline_mae  - cluster_mae)  / (abs(baseline_mae)  + 1e-6) * 100
    improvements = [imp_r2, -imp_rmse_pct, -imp_mae_pct]
    colors_imp   = ["green" if v > 0 else "red" for v in improvements]

    x     = np.arange(len(metrics))
    width = 0.32

    # figsize = final print size: \linewidth = 15 cm = 5.91 in
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.8))

    # Panel 1: grouped bars
    axes[0].bar(x - width/2, baseline_vals, width, label="Baseline",
                alpha=0.85, color="#A23B72",
                yerr=baseline_stds, capsize=4,
                error_kw=dict(linewidth=1.0))
    axes[0].bar(x + width/2, cluster_vals, width, label="+ Clusters",
                alpha=0.85, color="#2E86AB",
                yerr=cluster_stds, capsize=4,
                error_kw=dict(linewidth=1.0))
    axes[0].set_ylabel("Score")
    axes[0].set_title(f"Model Comparison ({CV_FOLDS}-Fold CV)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="y")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel 2: improvement bars
    bars = axes[1].bar(metrics, improvements, color=colors_imp,
                       alpha=0.75, edgecolor="black", linewidth=1.0)
    axes[1].axhline(y=0, color="black", linestyle="-", linewidth=0.8)
    axes[1].set_ylabel("Improvement (%)")
    axes[1].set_title("Cluster Model Improvement")
    axes[1].grid(True, alpha=0.3, axis="y")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    for bar, imp in zip(bars, improvements):
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0, h,
            f"{imp:+.1f}%",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8,
            fontweight="bold",
        )

    fig.tight_layout(pad=0.8)
    _save(fig, "fig_cluster_model_comparison")


# ─────────────────────────────────────────────────────────────────────────────
# 2. CONSISTENCY DISTRIBUTION  (single panel, 0.85 × 15 cm = 5.0 in wide)
# ─────────────────────────────────────────────────────────────────────────────
def plot_cluster_consistency_dist() -> None:
    df = pd.read_parquet(PROC / "phase3_user_consistency_scores.parquet")
    scores = df["consistency_score"].dropna().values
    mean_val = scores.mean()

    # figsize = 0.85 * 15 cm = 12.75 cm = 5.02 in
    fig, ax = plt.subplots(figsize=(5.0, 3.0))

    ax.hist(scores, bins=20, alpha=0.7, color="#2E86AB", edgecolor="black", linewidth=0.4)
    ax.axvline(CONSISTENCY_GOOD,    color="green",  linestyle="--", linewidth=1.5,
               label=f"Good threshold ({CONSISTENCY_GOOD})")
    ax.axvline(CONSISTENCY_CAUTION, color="orange", linestyle="--", linewidth=1.5,
               label=f"Caution threshold ({CONSISTENCY_CAUTION})")
    ax.axvline(mean_val,            color="red",    linestyle="-",  linewidth=1.5,
               label=f"Mean ({mean_val:.3f})")

    ax.set_xlabel("Consistency Score")
    ax.set_ylabel("Count")
    ax.set_title("Per-User Assignment Consistency")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    _save(fig, "fig_cluster_consistency_dist")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating cluster result plots …")
    plot_cluster_model_comparison()
    plot_cluster_consistency_dist()
    print(f"\nDone — output in {OUT}/")
