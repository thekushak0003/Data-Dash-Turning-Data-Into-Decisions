"""
analysis.py
===========
Data loading, cleaning, and feature engineering for the Elections Dashboard.

Run standalone to verify outputs:
    python analysis.py

Or import in the dashboard:
    from analysis import load_and_process
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────

def _compute_trend_slope(group: pd.DataFrame) -> float:
    """Return OLS slope of turnout_percentage ~ year for a constituency group.
    Returns NaN if fewer than 3 data points."""
    sub = group[["year", "turnout_percentage"]].dropna()
    if len(sub) < 3:
        return np.nan
    slope, _, _, _, _ = stats.linregress(sub["year"].astype(float), sub["turnout_percentage"])
    return round(float(slope), 4)


def _safe_reset_index(series: pd.Series, value_col: str) -> pd.DataFrame:
    """Reset index on a Series produced by groupby.apply and rename cleanly.
    Works on pandas >= 1.0 (Python 3.8 compatible)."""
    df = series.reset_index()
    # Last column is the computed value; rename it
    df.columns = list(df.columns[:-1]) + [value_col]
    return df


# ─────────────────────────────────────────────────────────────
# MAIN PROCESSING FUNCTION
# ─────────────────────────────────────────────────────────────

def load_and_process(csv_path: str = "data.csv") -> dict:
    """
    Load raw CSV, clean, engineer features, and return a dictionary of
    ready-to-use DataFrames for the dashboard.

    Returns
    -------
    dict with keys:
        raw          - original dataframe (post basic cleaning)
        const_df     - constituency-level (winner rows) with derived columns
        const_full   - per-constituency aggregated stats (avg, std, cv, slope)
        pf           - priority-scored constituency frame
        state_df     - state × year aggregated metrics
    """

    # ── 1. Load ───────────────────────────────────────────────
    df = pd.read_csv(csv_path)

    # ── 2. Column-level cleaning ──────────────────────────────

    # Turnout: physically impossible values → NaN
    df["turnout_percentage"] = np.where(
        (df["turnout_percentage"] > 0) & (df["turnout_percentage"] <= 100),
        df["turnout_percentage"],
        np.nan,
    )

    # Margin: clip negatives (data-entry artefacts)
    df["margin_percentage"] = df["margin_percentage"].clip(lower=0, upper=100)

    # Age: discard extreme outliers
    df["age"] = np.where((df["age"] > 18) & (df["age"] < 100), df["age"], np.nan)

    # Vote-share: cap at 100
    df["vote_share_percentage"] = df["vote_share_percentage"].clip(upper=100)

    # Winner flag
    df["is_winner"] = (df["position"] == 1).astype(int)

    # ── 3. Constituency-level frame (winner rows only) ────────
    winners = df[df["position"] == 1].copy()
    winners = winners.dropna(subset=["turnout_percentage"])

    # Derived categorical features on winner rows
    # Electorate size quartile bins (computed on the full winner set)
    elec_q = winners["total_electors"].quantile([0.25, 0.5, 0.75]).values
    winners["electorate_size_cat"] = pd.cut(
        winners["total_electors"],
        bins=[-np.inf, elec_q[0], elec_q[1], elec_q[2], np.inf],
        labels=["Small", "Medium", "Large", "Very Large"],
    )

    winners["candidate_cat"] = pd.cut(
        winners["ac_total_candidates"],
        bins=[0, 8, 15, 25, 1000],
        labels=["Low (2-8)", "Moderate (9-15)", "High (16-25)", "Very High (25+)"],
    )

    winners["competitiveness"] = pd.cut(
        winners["margin_percentage"],
        bins=[-0.01, 5, 15, 30, 100],
        labels=["Very Close (<5%)", "Close (5-15%)", "Moderate (15-30%)", "Safe (>30%)"],
    )

    const_df = winners.copy()

    # ── 4. Per-constituency aggregates ───────────────────────
    grp = const_df.groupby(["state_name", "ac_name"])

    # Basic stats
    agg_basic = grp["turnout_percentage"].agg(
        avg_turnout="mean",
        turnout_std="std",
        n_elections="count",
    ).reset_index()
    agg_basic["turnout_std"] = agg_basic["turnout_std"].fillna(0)
    agg_basic["cv"] = np.where(
        agg_basic["avg_turnout"] > 0,
        agg_basic["turnout_std"] / agg_basic["avg_turnout"] * 100,
        0,
    )

    # Trend slope
    slope_series = const_df.groupby(["state_name", "ac_name"]).apply(_compute_trend_slope)
    slope_df = _safe_reset_index(slope_series, "trend_slope")

    agg_basic = agg_basic.merge(slope_df, on=["state_name", "ac_name"], how="left")

    # Latest snapshot per constituency
    latest_cols = [
        "state_name", "ac_name", "year", "turnout_percentage",
        "total_electors", "ac_total_candidates", "margin_percentage", "ac_type", "party",
    ]
    latest = (
        const_df.sort_values("year")
        .groupby(["state_name", "ac_name"])[latest_cols]
        .last()
        .reset_index(drop=True)
        .rename(columns={
            "year":                 "latest_year",
            "turnout_percentage":   "latest_turnout",
            "ac_total_candidates":  "latest_candidates",
            "margin_percentage":    "latest_margin",
        })
    )

    const_full = agg_basic.merge(latest, on=["state_name", "ac_name"], how="left")

    # ── 5. Priority Scoring ───────────────────────────────────
    pf = const_full.dropna(subset=["avg_turnout", "cv", "trend_slope"]).copy()

    scaler = MinMaxScaler()

    pf["low_turnout_score"] = 1 - scaler.fit_transform(pf[["avg_turnout"]]).flatten()
    pf["volatility_score"]  = scaler.fit_transform(pf[["cv"]]).flatten()

    # Decline score: positive slope → 0 contribution; negative → scaled
    decline_input = np.clip(-pf["trend_slope"].values.reshape(-1, 1), 0, None)
    if decline_input.max() > 0:
        pf["decline_score"] = scaler.fit_transform(decline_input).flatten()
    else:
        pf["decline_score"] = 0.0

    pf["priority_score"] = (
        0.45 * pf["low_turnout_score"]
        + 0.30 * pf["decline_score"]
        + 0.25 * pf["volatility_score"]
    ) * 100
    pf["priority_score"] = pf["priority_score"].round(1)

    pf["risk_tier"] = pd.cut(
        pf["priority_score"],
        bins=[-0.1, 33.0, 66.0, 100.1],
        labels=["Low Risk", "Moderate Risk", "High Risk"],
    )

    # At-risk flag for early warning
    pf["at_risk"] = (pf["trend_slope"].fillna(0) < -1.0) & (pf["avg_turnout"] < 65)

    # ── 6. State × Year aggregates ────────────────────────────
    state_df = (
        const_df.groupby(["state_name", "year"])
        .agg(
            avg_turnout=("turnout_percentage", "mean"),
            constituencies=("ac_name", "nunique"),
            avg_candidates=("ac_total_candidates", "mean"),
            avg_margin=("margin_percentage", "mean"),
            avg_electors=("total_electors", "mean"),
        )
        .reset_index()
    )

    return {
        "raw":        df,
        "const_df":   const_df,
        "const_full": const_full,
        "pf":         pf,
        "state_df":   state_df,
    }


# ─────────────────────────────────────────────────────────────
# STANDALONE VERIFICATION
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    data = load_and_process("data.csv")

    for key, frame in data.items():
        print(f"\n{'='*50}")
        print(f"  {key}  —  shape: {frame.shape}")
        print(f"  columns: {frame.columns.tolist()}")
        print(frame.head(3).to_string())

    pf = data["pf"]
    print("\n=== Priority Score Summary ===")
    print(pf["priority_score"].describe())
    print("\n=== Risk Tier Counts ===")
    print(pf["risk_tier"].value_counts())

    print("\n✅  analysis.py ran without errors.")