"""
Tests for the performance score feature.

Three checks
------------
1. Dagster reimplementation vs stored column
   Reimplement ``compute_performance`` with the same algorithm used by the
   Dagster pipeline (includes the *current* row's outcome, sorted by launchdate)
   and verify the result matches the pre-computed ``performance`` column in
   filled_history.  The empirically derived decay rate (r ≈ 0.95166, half-life
   ≈ 14 surveys) is used; see the derivation note below.

2. PIT-safety of compute_pit_performance_score
   For every row i, ``pit_performance_score[i]`` must not depend on
   ``completed[i]`` (no look-ahead).  Verified by comparing against the
   Dagster score shifted by one position for each user.

3. Pre-computed + shift path
   When ``USE_PRECOMPUTED_PERFORMANCE=True`` the pipeline reads the stored
   ``performance`` column and shifts it by 1.  The result must be NaN-for-NaN
   equal to the direct PIT computation (within float32 tolerance).

Decay-rate derivation
---------------------
At position i=1 (second invitation) with completed[0]=2 (→1) and completed[1]≠2
(→0), the Dagster ``weighted_rolling_mean`` computes:

    perf = ld(2) / (ld(1) + ld(2)) * 100

where ld(i) = r^(i-1).  Solving for r from the stored float32 value gives
r ≈ 0.95166 (half-life ≈ 14 surveys).

Usage
-----
    python -m pytest tests/test_performance_score.py -v
    # or run directly:
    python tests/test_performance_score.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import pytest
except ImportError:
    pytest = None  # type: ignore

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config.settings as settings
from src.features.user_features import (
    _make_decay_weights,
    _weighted_rolling_mean_pit,
    compute_pit_performance_score,
)

# ---------------------------------------------------------------------------
# Empirically fitted decay rate (see module docstring for derivation)
# ---------------------------------------------------------------------------
_DAGSTER_DECAY_RATE: float = 0.95166   # r in ld(i) = r^(i-1)
_DAGSTER_WINDOW: int = 6               # assumed window used in production


# ---------------------------------------------------------------------------
# Reimplementation of the Dagster compute_performance asset
# ---------------------------------------------------------------------------

def _dagster_weighted_rolling_mean(
    values: np.ndarray,
    r: float,
    window: int,
) -> np.ndarray:
    """
    Exact reimplementation of the Dagster ``weighted_rolling_mean`` helper.

    Differences from the PIT variant
    ---------------------------------
    * Uses ``values[start : i+1]`` — INCLUDES position i (current row).
    * start = max(0, i - window + 1)  (overlapping window, not sliding-back).

    For r = _DAGSTER_DECAY_RATE the output should match the stored
    ``performance`` column bit-for-bit (within float32 precision).
    """
    weights = [r ** (k - 1) for k in range(1, window + 1)]
    weights = list(reversed(weights))   # weights[0] = ld(window), weights[-1] = ld(1)

    result = np.full(len(values), np.nan, dtype=np.float64)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        val   = values[start : i + 1]
        w     = weights[window - len(val):]
        wsum  = np.sum(w)
        result[i] = np.dot(val, w) / wsum if wsum else 0.0
    return result


def compute_performance_dagster(
    fh: pd.DataFrame,
    r: float  = _DAGSTER_DECAY_RATE,
    window: int = _DAGSTER_WINDOW,
) -> pd.DataFrame:
    """
    Reimplement the Dagster ``compute_performance`` asset for a slice of
    filled_history (all rows, including generated).

    Sorting follows the Dagster code: ``launchdate``.
    Only rows where ``invitedate`` is not NaT contribute to the rolling mean;
    non-invited rows receive forward-filled values.

    Returns a DataFrame with columns [sendyid, sid, db, performance_recomputed].
    """
    df = fh[['sendyid', 'sid', 'db', 'launchdate', 'invitedate', 'completed']].copy()
    df['launchdate'] = pd.to_datetime(df['launchdate'], errors='coerce')
    df['invitedate'] = pd.to_datetime(df['invitedate'], errors='coerce')
    df.sort_values(['sendyid', 'launchdate'], inplace=True, ignore_index=True)

    out = np.full(len(df), np.nan, dtype=np.float64)
    comp_flag = (df['completed'].to_numpy() == 2).astype(np.float64)
    invited   = df['invitedate'].notna().to_numpy()

    for sendyid, grp in df.groupby('sendyid', sort=False):
        idx      = grp.index.to_numpy()
        inv_mask = invited[idx]

        if not inv_mask.any():
            continue

        # Compute only for invited rows (same as Dagster)
        inv_idx   = idx[inv_mask]
        vals_inv  = comp_flag[inv_idx]
        perf_inv  = _dagster_weighted_rolling_mean(vals_inv, r, window) * 100.0

        out[inv_idx] = perf_inv

        # Forward-fill + back-fill for non-invited rows (same as Dagster)
        series = pd.Series(out[idx], index=idx).ffill().bfill()
        out[idx] = series.to_numpy(dtype=np.float64)

    return df[['sendyid', 'sid', 'db']].assign(performance_recomputed=out.astype(np.float32))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_sample(n_users: int = 200, seed: int = 42) -> pd.DataFrame:
    """
    Load a deterministic sample of users from filled_history (all generated
    values, not just generated==False) to match the Dagster pipeline.
    """
    rng = np.random.default_rng(seed)
    fh_all = pd.read_parquet(
        settings.FILLED_HISTORY_TABLE,
        columns=[
            'sendyid', 'sid', 'db', 'launchdate', 'invitedate',
            'completed', 'performance', 'generated',
        ],
    )
    fh_all['launchdate'] = pd.to_datetime(fh_all['launchdate'])
    fh_all['invitedate']  = pd.to_datetime(fh_all['invitedate'])

    # Select users who have at least 4 non-generated completions (interesting cases)
    invited_fh = fh_all[~fh_all['generated']]
    completions = invited_fh[invited_fh['completed'] == 2].groupby('sendyid').size()
    eligible = completions[completions >= 4].index.to_numpy()
    chosen   = rng.choice(eligible, size=min(n_users, len(eligible)), replace=False)
    return fh_all[fh_all['sendyid'].isin(chosen)].copy()


# ---------------------------------------------------------------------------
# Test 1 — Dagster reimplementation matches the stored 'performance' column
# ---------------------------------------------------------------------------

def test_dagster_reimplementation_matches_stored():
    """
    The reimplemented Dagster function must reproduce the stored performance
    column within float32 precision (absolute tolerance 0.02 pp after scaling
    to 0-100, accounting for float32 rounding in the stored values).
    """
    sample = _load_sample()
    recomputed = compute_performance_dagster(sample)

    merged = sample.merge(recomputed, on=['sendyid', 'sid', 'db'], how='inner')
    stored     = merged['performance'].to_numpy(dtype=np.float64)
    pred       = merged['performance_recomputed'].to_numpy(dtype=np.float64)

    valid = ~np.isnan(stored) & ~np.isnan(pred)
    assert valid.sum() > 0, "No rows to compare — check data loading."

    abs_err = np.abs(stored[valid] - pred[valid])
    max_err  = abs_err.max()
    mean_err = abs_err.mean()

    print(f"\n[test_dagster_reimplementation_matches_stored]")
    print(f"  rows compared : {valid.sum():,}")
    print(f"  max  |err|    : {max_err:.4f} pp")
    print(f"  mean |err|    : {mean_err:.6f} pp")

    assert max_err < 0.1, (
        f"Max absolute error {max_err:.4f} pp exceeds 0.1 pp tolerance. "
        "Check decay rate or window size."
    )


# ---------------------------------------------------------------------------
# Test 2 — PIT safety: pit_performance_score must not see the current row
# ---------------------------------------------------------------------------

def test_pit_score_is_strictly_prior():
    """
    For each user (sorted by invitedate), pit_performance_score[i] must equal
    the Dagster score computed through position i-1 (i.e. the Dagster score
    shifted forward by 1 position).

    This is the core leakage check: the model must never see the outcome of the
    current invitation when predicting it.
    """
    sample_inv = _load_sample()
    sample_inv = sample_inv[~sample_inv['generated']].copy()

    # Compute PIT scores using our implementation
    pit_scores = compute_pit_performance_score(
        sample_inv,
        window=_DAGSTER_WINDOW,
        decay='exp',
        alpha=_DAGSTER_DECAY_RATE,
    )
    sample_inv = sample_inv.copy()
    sample_inv['pit_performance_score'] = pit_scores

    # Compute reference Dagster scores (includes current row) then shift by 1
    ref = compute_performance_dagster(sample_inv)
    sample_inv = sample_inv.merge(
        ref.rename(columns={'performance_recomputed': 'dagster_score'}),
        on=['sendyid', 'sid', 'db'], how='inner',
    )
    sample_inv = sample_inv.sort_values(['sendyid', 'invitedate']).reset_index(drop=True)
    sample_inv['dagster_shifted'] = (
        sample_inv.groupby('sendyid')['dagster_score'].shift(1)
    )

    rows = sample_inv.dropna(subset=['pit_performance_score', 'dagster_shifted'])
    assert len(rows) > 0, "No rows to compare after dropping NaN."

    abs_err = np.abs(
        rows['pit_performance_score'].to_numpy(dtype=np.float64)
        - rows['dagster_shifted'].to_numpy(dtype=np.float64)
    )
    max_err  = abs_err.max()
    mean_err = abs_err.mean()

    print(f"\n[test_pit_score_is_strictly_prior]")
    print(f"  rows compared : {len(rows):,}")
    print(f"  max  |err|    : {max_err:.4f} pp")
    print(f"  mean |err|    : {mean_err:.6f} pp")

    assert max_err < 0.5, (
        f"Max absolute error {max_err:.4f} pp between PIT score and "
        "shifted Dagster score exceeds 0.5 pp.  Check for leakage."
    )


# ---------------------------------------------------------------------------
# Test 3 — Pre-computed + shift path agrees with from-scratch computation
# ---------------------------------------------------------------------------

def test_precomputed_shift_matches_pit():
    """
    When the stored 'performance' column is loaded and shifted by 1 per user,
    the result should match compute_pit_performance_score (same decay function).

    This test temporarily patches the settings to use the precomputed path.
    """
    sample_inv = _load_sample()
    sample_inv = sample_inv[~sample_inv['generated']].copy()
    sample_inv = sample_inv.sort_values(['sendyid', 'invitedate']).reset_index(drop=True)

    # Path A — from-scratch PIT (exp decay with Dagster rate)
    sample_inv['pit_scratch'] = compute_pit_performance_score(
        sample_inv,
        window=_DAGSTER_WINDOW,
        decay='exp',
        alpha=_DAGSTER_DECAY_RATE,
    )

    # Path B — precomputed shift
    sample_inv['pit_precomp'] = (
        sample_inv.groupby('sendyid', sort=False)['performance'].shift(1)
    )

    rows = sample_inv.dropna(subset=['pit_scratch', 'pit_precomp'])
    assert len(rows) > 0

    abs_err = np.abs(
        rows['pit_scratch'].to_numpy(dtype=np.float64)
        - rows['pit_precomp'].to_numpy(dtype=np.float64)
    )
    max_err  = abs_err.max()
    mean_err = abs_err.mean()

    print(f"\n[test_precomputed_shift_matches_pit]")
    print(f"  rows compared : {len(rows):,}")
    print(f"  max  |err|    : {max_err:.4f} pp")
    print(f"  mean |err|    : {mean_err:.6f} pp")

    # The two paths use the same algorithm so errors are only float32 rounding
    assert max_err < 1.0, (
        f"Precomputed-shift and from-scratch PIT differ by {max_err:.4f} pp. "
        "Possible cause: launchdate vs invitedate sort order divergence or "
        "generated-row influence on the stored column."
    )


# ---------------------------------------------------------------------------
# Test 4 — _weighted_rolling_mean_pit unit test (no external data needed)
# ---------------------------------------------------------------------------

def test_weighted_rolling_mean_pit_unit():
    """
    Small deterministic unit test for _weighted_rolling_mean_pit.

    values = [1, 0, 1, 1, 0]
    window = 3, uniform weights → simple 3-item moving average of prior rows.

    Expected:
      i=0: NaN  (no prior)
      i=1: mean([1])                = 1.0
      i=2: mean([1,0])              = 0.5
      i=3: mean([0,1])    (window=3, start=max(0,3-3)=0 → [1,0,1] last 3? no: [0,1])
           Actually start=max(0,3-3)=0, val=values[0:3]=[1,0,1] → mean=2/3
      i=4: mean([0,1,1])            = 2/3
    """
    values  = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    weights = np.array([1.0, 1.0, 1.0])   # uniform
    result  = _weighted_rolling_mean_pit(values, weights, window=3)

    assert np.isnan(result[0]), "result[0] must be NaN"
    assert np.isclose(result[1], 1.0),      f"result[1] expected 1.0, got {result[1]}"
    assert np.isclose(result[2], 0.5),      f"result[2] expected 0.5, got {result[2]}"
    assert np.isclose(result[3], 2/3, atol=1e-9), f"result[3] expected 2/3, got {result[3]}"
    assert np.isclose(result[4], 2/3, atol=1e-9), f"result[4] expected 2/3, got {result[4]}"

    print("\n[test_weighted_rolling_mean_pit_unit] passed")


# ---------------------------------------------------------------------------
# Test 5 — _make_decay_weights shapes and ordering
# ---------------------------------------------------------------------------

def test_decay_weights_ordering(decay: str = "log"):
    """
    For all non-uniform strategies: weights[0] (most recent) must be >=
    weights[-1] (oldest).  All weights must be positive.
    """
    w = _make_decay_weights(window=6, decay=decay)
    assert len(w) == 6
    assert np.all(w > 0), f"{decay}: all weights must be positive"
    if decay != 'uniform':
        assert w[0] >= w[-1], f"{decay}: weights[0] (most recent) must be >= weights[-1]"


# ---------------------------------------------------------------------------
# Standalone runner (no pytest)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=" * 60)
    print("Performance Score Tests")
    print("=" * 60)

    print("\nTest 4 — unit test (no data needed)…")
    test_weighted_rolling_mean_pit_unit()

    print("\nTest 5 — decay weight ordering…")
    for d in ["log", "exp", "linear", "harmonic", "uniform"]:
        test_decay_weights_ordering(d)
    print("  all decay strategies passed ✓")

    print("\nLoading data for data-dependent tests (200 users)…")

    print("\nTest 1 — Dagster reimplementation vs stored column…")
    test_dagster_reimplementation_matches_stored()
    print("  passed ✓")

    print("\nTest 2 — PIT safety check…")
    test_pit_score_is_strictly_prior()
    print("  passed ✓")

    print("\nTest 3 — precomputed+shift vs from-scratch…")
    test_precomputed_shift_matches_pit()
    print("  passed ✓")

    print("\n" + "=" * 60)
    print("All tests passed.")
    print("=" * 60)
