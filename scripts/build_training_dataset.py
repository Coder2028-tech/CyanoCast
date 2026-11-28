"""
build_training_dataset.py
Turn cleaned lake readings + weather into one leakage-safe row per prediction event.

Each row predicts the chlorophyll-a (bloom) level of a reading using ONLY
information available before that reading:
  - the station's previous reading (prev_chl_a, prev_temp, prev_phos, gap_days)
  - rainfall and air temperature in the 7 and 14 days before the reading

Target: chl_a of the current reading (raw, log, and risk tier).
Persistence baseline for validation = prev_chl_a.

Inputs:  data/nj_clean.csv, data/nj_weather.csv
Output:  data/training_dataset.csv
"""
import sys
import numpy as np
import pandas as pd

CLEAN = "data/nj_clean.csv"
WEATHER = "data/nj_weather.csv"
OUT = "data/training_dataset.csv"

TIER_EDGES = [10, 20, 40]          # chl_a ug/L -> Safe/Watch/Warning/Danger
TIER_NAMES = ["Safe", "Watch", "Warning", "Danger"]
ROUND = 1
MIN_GAP, MAX_GAP = 1, 365          # days between consecutive readings to keep


def tier(vals):
    return np.digitize(np.asarray(vals, dtype=float), TIER_EDGES)


def weather_windows(df, wx):
    """Add preceding-window rainfall/air-temp features to each reading."""
    wx = wx.copy()
    wx["date"] = pd.to_datetime(wx["date"])
    by_coord = {}
    for key, g in wx.sort_values("date").groupby(["latr", "lonr"]):
        by_coord[key] = g.set_index("date")[["precip_mm", "airtemp_c", "airtemp_max_c"]]

    cols = ["precip_7d", "airtemp_7d_mean", "airtemp_7d_max",
            "precip_14d", "airtemp_14d_mean"]
    out = {c: [] for c in cols}
    for r in df.itertuples(index=False):
        g = by_coord.get((r.latr, r.lonr))
        t = pd.Timestamp(r.date)
        if g is None:
            for c in cols:
                out[c].append(np.nan)
            continue
        w7 = g.loc[t - pd.Timedelta(days=7): t - pd.Timedelta(days=1)]
        w14 = g.loc[t - pd.Timedelta(days=14): t - pd.Timedelta(days=1)]
        out["precip_7d"].append(w7["precip_mm"].sum() if len(w7) else np.nan)
        out["airtemp_7d_mean"].append(w7["airtemp_c"].mean() if len(w7) else np.nan)
        out["airtemp_7d_max"].append(w7["airtemp_max_c"].max() if len(w7) else np.nan)
        out["precip_14d"].append(w14["precip_mm"].sum() if len(w14) else np.nan)
        out["airtemp_14d_mean"].append(w14["airtemp_c"].mean() if len(w14) else np.nan)
    for c in cols:
        df[c] = out[c]
    return df


def main():
    df = pd.read_csv(CLEAN)
    try:
        wx = pd.read_csv(WEATHER)
    except FileNotFoundError:
        sys.exit("data/nj_weather.csv not found. Run scripts/pull_weather.py first "
                 "(it needs internet).")

    df = df.dropna(subset=["chl_a", "date", "lat", "lon"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["latr"] = df["lat"].round(ROUND)
    df["lonr"] = df["lon"].round(ROUND)
    df = df.sort_values(["station", "date"])

    # lag-1 features from the same station's previous reading
    g = df.groupby("station")
    df["prev_chl_a"] = g["chl_a"].shift(1)
    df["prev_temp"] = g["temp"].shift(1)
    df["prev_phos"] = g["phosphorus"].shift(1)
    df["prev_date"] = g["date"].shift(1)
    df = df.dropna(subset=["prev_chl_a", "prev_date"])
    df["gap_days"] = (df["date"] - df["prev_date"]).dt.days
    df = df[(df["gap_days"] >= MIN_GAP) & (df["gap_days"] <= MAX_GAP)]

    df = weather_windows(df, wx)

    df["chl_a_target"] = df["chl_a"]
    df["y_log"] = np.log1p(df["chl_a"])
    df["tier"] = tier(df["chl_a"])
    df["tier_name"] = df["tier"].map(dict(enumerate(TIER_NAMES)))

    keep = ["station", "name", "latr", "lonr", "date", "gap_days",
            "prev_chl_a", "prev_temp", "prev_phos",
            "precip_7d", "airtemp_7d_mean", "airtemp_7d_max",
            "precip_14d", "airtemp_14d_mean",
            "chl_a_target", "y_log", "tier", "tier_name"]
    out = df[keep].reset_index(drop=True)
    out.to_csv(OUT, index=False)

    print(f"rows: {len(out)}   stations: {out['station'].nunique()}")
    print(f"date range: {out['date'].min().date()} to {out['date'].max().date()}")
    wcov = out["precip_7d"].notna().mean()
    print(f"rows with 7-day weather coverage: {wcov:.1%}")
    print("tier distribution (target):")
    print(out["tier_name"].value_counts().reindex(TIER_NAMES).to_string())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
