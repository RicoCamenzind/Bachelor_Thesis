"""
generate_curve_plots.py
=======================
Generates 3 figures that require re-running the stored Random Forest models
on their original test splits to obtain probability predictions.

Figures produced
----------------
  fig_roc_curve.pdf/png   — mean ROC curve ±std band across 25 folds
  fig_pr_curve.pdf/png    — mean PR curve ±std band across 25 folds
  fig_lift_curve.pdf/png  — mean cumulative lift curve across 25 folds

Runtime: ~5-10 minutes (loads 1.8M-row dataset + 25 model pickles).

Run from repo root:
    python src/plots/generate_curve_plots.py
"""

import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, auc

# Add repo root to path so project modules are importable
ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.features_combined import build_full_dataset
import config.settings as settings

OUT = ROOT / "Plots" / "final_plots"
OUT.mkdir(parents=True, exist_ok=True)

FOLD_JSON   = ROOT / "Results/response_prediction/fold_results.json"
RESULTS_DIR = ROOT / "Results/response_prediction"
FH_TABLE    = ROOT / "data/raw/filled_history.parquet"

RAMP_UP          = settings.RAMP_UP_THRESHOLD      # 3
INACTIVITY_MAX   = settings.INACTIVITY_THRESHOLD   # 547 days
APPLY_INACTIVITY = settings.APPLY_INACTIVITY_FILTER

# ── style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.size":         10,
    "axes.labelsize":    10,
    "axes.titlesize":    11,
    "legend.fontsize":   9,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

BLUE   = "#4C72B0"
ORANGE = "#DD8452"
RED    = "#C44E52"


def _save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  saved {name}")


def _add_pre_window_features(
    df_fold: pd.DataFrame,
    fh_raw: pd.DataFrame,
    train_start: pd.Timestamp,
) -> pd.DataFrame:
    prior = fh_raw[fh_raw["invitedate"] < train_start]
    stats = (
        prior.groupby("sendyid")
        .agg(
            pre_window_invitations=("completed", "count"),
            pre_window_completions=("completed", lambda x: (x == 2).sum()),
        )
        .reset_index()
    )
    return df_fold.merge(stats, on="sendyid", how="left").fillna(
        {"pre_window_invitations": 0, "pre_window_completions": 0}
    )


def _compute_lift(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 100) -> tuple:
    """Cumulative lift curve.  Returns (fraction_targeted, lift_ratio)."""
    order     = np.argsort(y_prob)[::-1]
    y_sorted  = y_true[order]
    baseline  = y_true.mean()
    fracs     = np.linspace(0, 1, n_bins + 1)[1:]
    lifts     = []
    for frac in fracs:
        top_n       = max(1, int(np.ceil(frac * len(y_sorted))))
        hit_rate    = y_sorted[:top_n].mean()
        lifts.append(hit_rate / baseline if baseline > 0 else 0.0)
    return fracs, np.array(lifts)


def collect_fold_predictions() -> list:
    """
    For each fold: filter dataset to test window → add pre-window features →
    apply ramp-up filter → impute → load stored RF → predict probabilities.

    Returns list of (y_true, y_prob) arrays.
    """
    with open(FOLD_JSON) as f:
        data = json.load(f)
    folds = data["folds"] if isinstance(data, dict) else data

    print("Loading full feature dataset …")
    dataset, _ = build_full_dataset()
    dataset["invitedate"] = pd.to_datetime(dataset["invitedate"])

    print("Loading raw filled_history for pre-window features …")
    fh_raw = pd.read_parquet(
        FH_TABLE,
        columns=["sendyid", "invitedate", "completed"],
        filters=[("generated", "==", False)],
    )
    fh_raw["invitedate"] = pd.to_datetime(fh_raw["invitedate"])
    fh_raw = fh_raw.dropna(subset=["completed"])

    results = []

    for fold_info in folds:
        fold_n      = fold_info["fold"]
        train_start = pd.Timestamp(fold_info["train_start"])
        test_start  = pd.Timestamp(fold_info["test_start"])
        test_end    = pd.Timestamp(fold_info["test_end"])

        meta_path  = RESULTS_DIR / f"fold_{fold_n}_meta.json"
        model_path = RESULTS_DIR / f"rf_fold_{fold_n}.pkl"

        if not model_path.exists():
            print(f"  [skip] fold {fold_n}: model file not found")
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        feature_cols = meta["feature_cols"]
        fill_values  = meta["fill_values"]

        # Test split
        test_mask = (
            (dataset["invitedate"] >= test_start) &
            (dataset["invitedate"] <  test_end)
        )
        test_df = dataset[test_mask].copy()

        if len(test_df) == 0:
            print(f"  [skip] fold {fold_n}: empty test window")
            continue

        # Ramp-up filter (same as training pipeline)
        if "pit_prior_invitations" in test_df.columns:
            test_df = test_df[test_df["pit_prior_invitations"] >= RAMP_UP]

        # PIT inactivity filter (same as training pipeline)
        if APPLY_INACTIVITY and "pit_days_since_last" in test_df.columns:
            test_df = test_df[test_df["pit_days_since_last"] <= INACTIVITY_MAX]

        # Pre-window features
        test_df = _add_pre_window_features(test_df, fh_raw, train_start)

        # Select + order features; fill missing with stored fill values
        X_test = test_df[feature_cols].copy()
        # Cast nullable-integer columns to float64 before filling
        for col in X_test.columns:
            if pd.api.types.is_extension_array_dtype(X_test[col]) and pd.api.types.is_integer_dtype(X_test[col]):
                X_test[col] = X_test[col].astype("float64")
        X_test.fillna(fill_values, inplace=True)

        # Load model and predict
        with open(model_path, "rb") as f:
            model = pickle.load(f)

        y_true = test_df["y"].values
        y_prob = model.predict_proba(X_test.values)[:, 1]

        results.append((y_true, y_prob))
        print(f"  fold {fold_n}: n_test={len(y_true)}, "
              f"pos={y_true.mean():.3f}, "
              f"auc_roc≈{_quick_auc(y_true, y_prob):.3f}")

    return results


def _quick_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    try:
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return float("nan")


# ─────────────────────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_curve(fold_preds: list) -> None:
    common_fpr = np.linspace(0, 1, 200)
    tprs = []
    aucs = []

    for y_true, y_prob in fold_preds:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        tpr_interp = np.interp(common_fpr, fpr, tpr)
        tpr_interp[0] = 0.0
        tprs.append(tpr_interp)
        aucs.append(auc(fpr, tpr))

    mean_tpr = np.mean(tprs, axis=0)
    std_tpr  = np.std(tprs, axis=0)
    mean_auc = np.mean(aucs)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(common_fpr, mean_tpr, color=BLUE, linewidth=2,
            label=f"Mean ROC  (AUC = {mean_auc:.3f})")
    ax.fill_between(common_fpr,
                    np.clip(mean_tpr - std_tpr, 0, 1),
                    np.clip(mean_tpr + std_tpr, 0, 1),
                    color=BLUE, alpha=0.2, label="±1 std (across folds)")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5, label="Chance")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    _save(fig, "fig_roc_curve")


def plot_pr_curve(fold_preds: list) -> None:
    baseline_precision = np.mean([y_true.mean() for y_true, _ in fold_preds])
    common_recall = np.linspace(0, 1, 200)
    precisions = []
    auc_prs    = []

    for y_true, y_prob in fold_preds:
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        # precision_recall_curve returns decreasing recall; flip for interpolation
        prec_interp = np.interp(common_recall, rec[::-1], prec[::-1])
        precisions.append(prec_interp)
        auc_prs.append(auc(rec[::-1], prec[::-1]))

    mean_prec  = np.mean(precisions, axis=0)
    std_prec   = np.std(precisions,  axis=0)
    mean_auc_pr = np.mean(auc_prs)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(common_recall, mean_prec, color=BLUE, linewidth=2,
            label=f"Mean PR  (AUC-PR = {mean_auc_pr:.3f})")
    ax.fill_between(common_recall,
                    np.clip(mean_prec - std_prec, 0, 1),
                    np.clip(mean_prec + std_prec, 0, 1),
                    color=BLUE, alpha=0.2, label="±1 std (across folds)")
    ax.axhline(baseline_precision, color=ORANGE, linewidth=1.2, linestyle="--",
               label=f"Random baseline ({baseline_precision:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    _save(fig, "fig_pr_curve")


def plot_lift_curve(fold_preds: list) -> None:
    n_bins = 100
    common_fracs = np.linspace(0, 1, n_bins + 1)[1:]
    all_lifts = []

    for y_true, y_prob in fold_preds:
        fracs, lifts = _compute_lift(y_true, y_prob, n_bins=n_bins)
        all_lifts.append(lifts)

    mean_lift = np.mean(all_lifts, axis=0)
    std_lift  = np.std(all_lifts,  axis=0)

    # Top-decile point
    decile_idx = int(np.searchsorted(common_fracs, 0.10))
    decile_lift = mean_lift[decile_idx]

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(common_fracs * 100, mean_lift, color=BLUE, linewidth=2, label="Mean lift")
    ax.fill_between(common_fracs * 100,
                    np.clip(mean_lift - std_lift, 0, None),
                    mean_lift + std_lift,
                    color=BLUE, alpha=0.2, label="±1 std (across folds)")
    ax.axhline(1.0, color="gray", linewidth=0.8, linestyle="--", label="Random (lift = 1)")
    ax.scatter([10], [decile_lift], color=RED, s=60, zorder=5,
               label=f"Top 10 %: lift = {decile_lift:.2f}")

    ax.set_xlabel("Fraction of invitations targeted (%, ranked by score)")
    ax.set_ylabel("Lift over random selection")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, max(mean_lift) * 1.15)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    _save(fig, "fig_lift_curve")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating ROC / PR / Lift curve plots …")
    print("(This may take 5-10 minutes — loading dataset and running 25 models)\n")

    fold_preds = collect_fold_predictions()

    if not fold_preds:
        print("ERROR: no fold predictions collected. Check model files and data paths.")
        sys.exit(1)

    print(f"\nCollected predictions for {len(fold_preds)} folds.")
    print("Plotting …")

    plot_roc_curve(fold_preds)
    plot_pr_curve(fold_preds)
    plot_lift_curve(fold_preds)

    print(f"\nDone — output in {OUT}/")
