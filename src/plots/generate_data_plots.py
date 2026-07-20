"""
generate_data_plots.py
======================
Generates 6 figures that require loading raw data files (parquet / CSV).
Runtime: ~1-2 minutes (selective parquet column reads).

Figures produced
----------------
  fig_invite_timeline.pdf/png     — invitations per month 2018-08 → 2026-01
  fig_class_dist.pdf/png          — class imbalance bar chart
  fig_survey_rr_hist.pdf/png      — per-survey response rate histogram
  fig_label_coverage.pdf/png      — survey category label coverage
  fig_person_rr_hist.pdf/png      — per-person response rate histogram
  fig_person_vs_survey_rr.pdf/png — 2D density: per-person vs per-survey RR

Run from repo root:
    python src/plots/generate_data_plots.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ── paths ────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).parent.parent.parent
OUT      = ROOT / "Plots" / "final_plots"
OUT.mkdir(parents=True, exist_ok=True)

FH_TABLE      = ROOT / "data/raw/filled_history.parquet"
LOOKUP_TABLE  = ROOT / "data/raw/lookup_surveys_complete.parquet"
CATS_TABLE    = ROOT / "data/raw/categorized_surveys.csv"
DS_STATS      = ROOT / "Results/response_prediction/dataset_stats.json"

# Survey filter thresholds (same as pipeline settings)
RR_MIN      = 0.10
RR_MAX      = 0.80
MIN_INVITES = 100


def _survey_stats_from_fh() -> pd.DataFrame:
    """
    Compute per-survey response rate and invitation count directly from
    filled_history (generated==False) — the same source as the prediction
    pipeline.  Returns a DataFrame with columns:
        sid, db, invite_count, survey_rr, kept (bool)
    covering all 373 surveys that have real invitation records.
    """
    fh = pd.read_parquet(
        FH_TABLE,
        filters=[("generated", "==", False)],
        columns=["sid", "db", "completed"],
    )
    stats = (
        fh.groupby(["sid", "db"])
        .agg(
            invite_count=("completed", "count"),
            survey_rr=("completed", lambda x: (x == 2).mean()),
        )
        .reset_index()
    )
    stats["kept"] = (
        (stats["survey_rr"] >= RR_MIN)
        & (stats["survey_rr"] <= RR_MAX)
        & (stats["invite_count"] >= MIN_INVITES)
    )
    return stats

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
GREEN  = "#55A868"
RED    = "#C44E52"


def _save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  saved {name}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. INVITE TIMELINE
# ─────────────────────────────────────────────────────────────────────────────
def plot_invite_timeline() -> None:
    print("  loading filled_history (invitedate column) …")
    fh = pd.read_parquet(
        FH_TABLE,
        columns=["invitedate"],
        filters=[("generated", "==", False)],
    )
    fh["invitedate"] = pd.to_datetime(fh["invitedate"])
    fh = fh[fh["invitedate"] >= "2018-08-01"]

    monthly = (
        fh.set_index("invitedate")
        .resample("MS")
        .size()
        .rename("count")
    )

    # native width = \linewidth = 5.9 in
    fig, ax = plt.subplots(figsize=(5.9, 2.8))
    ax.bar(monthly.index, monthly.values / 1_000, width=20, color=BLUE, alpha=0.8)
    ax.set_xlabel("Month", fontsize=9)
    ax.set_ylabel("Invitations sent (thousands)", fontsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    # Rotate x-ticks and show year labels only
    year_starts = monthly.index[monthly.index.month == 1]
    ax.set_xticks(year_starts)
    ax.set_xticklabels([d.strftime("%Y") for d in year_starts], rotation=0, fontsize=9)
    ax.tick_params(axis='y', labelsize=9)

    fig.tight_layout()
    _save(fig, "fig_invite_timeline")


# ─────────────────────────────────────────────────────────────────────────────
# 2. CLASS DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
def plot_class_dist() -> None:
    with open(DS_STATS) as f:
        stats = json.load(f)

    rr   = stats["response_rate"]          # 0.211
    n    = stats["n_rows"]                 # 1 810 116
    pos  = round(rr * n)
    neg  = n - pos

    labels  = ["Not completed", "Completed"]
    values  = [neg / n, rr]
    colours = [ORANGE, BLUE]

    fig, ax = plt.subplots(figsize=(4, 4))
    bars = ax.bar(labels, [v * 100 for v in values], color=colours, alpha=0.85, width=0.5)

    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{v:.1%}", ha="center", va="bottom", fontsize=10)

    ax.set_ylabel("Percentage of invitations (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.text(0.98, 0.97, f"n = {n:,}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color="gray")

    fig.tight_layout()
    _save(fig, "fig_class_dist")


# ─────────────────────────────────────────────────────────────────────────────
# 3. SURVEY RESPONSE-RATE HISTOGRAM  (source: filled_history — 373 surveys)
# ─────────────────────────────────────────────────────────────────────────────
def plot_survey_rr_hist() -> None:
    stats = _survey_stats_from_fh()
    rr    = stats["survey_rr"]
    n_total = len(stats)          # 373
    n_kept  = stats["kept"].sum() # 192

    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    ax.axvspan(RR_MIN, RR_MAX, color=BLUE, alpha=0.08,
               label=f"Kept band [{RR_MIN}–{RR_MAX}]  (n={n_kept})")

    n, bins, patches = ax.hist(rr, bins=30, range=(0, 1),
                                color=BLUE, alpha=0.75, edgecolor="white")

    for patch, left in zip(patches, bins[:-1]):
        if left < RR_MIN or left >= RR_MAX:
            patch.set_facecolor("#AAAAAA")
            patch.set_alpha(0.6)

    ax.axvline(RR_MIN, color=RED, linewidth=1.5, linestyle="--",
               label=f"Lower threshold ({RR_MIN})")
    ax.axvline(RR_MAX, color=RED, linewidth=1.5, linestyle=":",
               label=f"Upper threshold ({RR_MAX})")

    ax.set_xlabel("Per-survey response rate")
    ax.set_ylabel("Number of surveys")
    ax.set_xlim(0, 1)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8)
    ax.text(0.98, 0.97, f"Total: {n_total} surveys", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color="gray")

    fig.tight_layout()
    _save(fig, "fig_survey_rr_hist")


# ─────────────────────────────────────────────────────────────────────────────
# 4. LABEL COVERAGE  (denominator = 192 modelling surveys from filled_history)
# ─────────────────────────────────────────────────────────────────────────────
def plot_label_coverage() -> None:
    # The 192 modelling surveys (unique sid+db pairs)
    stats   = _survey_stats_from_fh()
    modelling = stats[stats["kept"]][["sid", "db"]].drop_duplicates()
    n_total = len(modelling)   # 192

    cats = pd.read_csv(CATS_TABLE, sep=";", usecols=["sid", "cat1", "cat2", "cat3"])

    # cats has no db column; deduplicate on sid first so each survey gets at
    # most one category row, then join.  Drop-duplicates on (sid, db) after
    # the merge guards against any residual fan-out.
    cats_dedup = cats.drop_duplicates(subset=["sid"], keep="first")
    merged = modelling.merge(cats_dedup, on="sid", how="left")
    merged = merged.drop_duplicates(subset=["sid", "db"])

    def _filled(col: pd.Series) -> int:
        return int((col.notna() & (col != "")).sum())

    has_cat1 = _filled(merged["cat1"])
    has_cat2 = _filled(merged["cat2"])
    has_cat3 = _filled(merged["cat3"])
    # surveys with no cat1 at all (truly unlabelled in the model)
    has_none = int((merged["cat1"].isna() | (merged["cat1"] == "")).sum())

    labels = ["Category 1\n(primary)", "Category 2\n(secondary)", "Category 3\n(tertiary)", "No label\nassigned"]
    counts = [has_cat1, has_cat2, has_cat3, has_none]
    colours = [BLUE, GREEN, ORANGE, "#AAAAAA"]

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    bars = ax.bar(labels, counts, color=colours, alpha=0.85, width=0.55)

    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{cnt}\n({cnt/n_total:.0%})", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Number of surveys")
    ax.set_ylim(0, n_total * 1.25)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.text(0.98, 0.97, f"Base: {n_total} modelling surveys", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color="gray")

    fig.tight_layout()
    _save(fig, "fig_label_coverage")


# ─────────────────────────────────────────────────────────────────────────────
# 5. PER-PERSON RESPONSE-RATE HISTOGRAM
# ─────────────────────────────────────────────────────────────────────────────
def plot_person_rr_hist() -> None:
    print("  loading filled_history (sendyid, completed) …")
    fh = pd.read_parquet(
        FH_TABLE,
        columns=["sendyid", "completed"],
        filters=[("generated", "==", False)],
    )
    fh = fh.dropna(subset=["completed"])
    fh["is_completed"] = fh["completed"] == 2

    person_rr = fh.groupby("sendyid")["is_completed"].mean()
    mean_rr   = person_rr.mean()
    median_rr = person_rr.median()

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.hist(person_rr, bins=50, range=(0, 1), color=BLUE, alpha=0.75, edgecolor="white")
    ax.axvline(mean_rr,   color=RED,    linewidth=1.5, linestyle="--",
               label=f"Mean = {mean_rr:.2f}")
    ax.axvline(median_rr, color=ORANGE, linewidth=1.5, linestyle=":",
               label=f"Median = {median_rr:.2f}")

    ax.set_xlabel("Per-panellist response rate")
    ax.set_ylabel("Number of panellists")
    ax.set_xlim(0, 1)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()
    _save(fig, "fig_person_rr_hist")

    return fh  # reuse in next plot


# ─────────────────────────────────────────────────────────────────────────────
# 6. PERSON vs SURVEY RR (2D density)
# ─────────────────────────────────────────────────────────────────────────────
def plot_person_vs_survey_rr(fh: pd.DataFrame | None = None) -> None:
    if fh is None:
        print("  loading filled_history (sid, sendyid, completed) …")
        fh = pd.read_parquet(
            FH_TABLE,
            columns=["sid", "sendyid", "completed"],
            filters=[("generated", "==", False)],
        )
        fh = fh.dropna(subset=["completed"])
        fh["is_completed"] = fh["completed"] == 2

    # Per-survey and per-person RR
    survey_rr = fh.groupby("sid")["is_completed"].mean().rename("survey_rr")
    person_rr = fh.groupby("sendyid")["is_completed"].mean().rename("person_rr")

    # Join back at invitation level
    merged = fh[["sid", "sendyid"]].join(survey_rr, on="sid").join(person_rr, on="sendyid")
    # Sample to keep plot manageable
    if len(merged) > 200_000:
        merged = merged.sample(200_000, random_state=42)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    h = ax.hexbin(
        merged["survey_rr"],
        merged["person_rr"],
        gridsize=60,
        cmap="Blues",
        mincnt=1,
        bins="log",
    )
    cb = fig.colorbar(h, ax=ax, label="log₁₀(count)")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.4, label="Diagonal (equal RR)")

    ax.set_xlabel("Per-survey mean response rate")
    ax.set_ylabel("Per-panellist mean response rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)

    fig.tight_layout()
    _save(fig, "fig_person_vs_survey_rr")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating data plots …")

    plot_invite_timeline()
    plot_class_dist()
    plot_survey_rr_hist()
    plot_label_coverage()

    print("  loading filled_history for person RR plots …")
    fh = pd.read_parquet(
        FH_TABLE,
        columns=["sid", "sendyid", "completed"],
        filters=[("generated", "==", False)],
    )
    fh = fh.dropna(subset=["completed"])
    fh["is_completed"] = fh["completed"] == 2

    # Compute and plot per-person RR
    person_rr = fh.groupby("sendyid")["is_completed"].mean()
    mean_rr   = person_rr.mean()
    median_rr = person_rr.median()

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.hist(person_rr, bins=50, range=(0, 1), color=BLUE, alpha=0.75, edgecolor="white")
    ax.axvline(mean_rr,   color=RED,    linewidth=1.5, linestyle="--",
               label=f"Mean = {mean_rr:.2f}")
    ax.axvline(median_rr, color=ORANGE, linewidth=1.5, linestyle=":",
               label=f"Median = {median_rr:.2f}")
    ax.set_xlabel("Per-panellist response rate")
    ax.set_ylabel("Number of panellists")
    ax.set_xlim(0, 1)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig.tight_layout()
    _save(fig, "fig_person_rr_hist")

    plot_person_vs_survey_rr(fh)

    print(f"\nDone — output in {OUT}/")
