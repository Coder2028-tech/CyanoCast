# Builds the table the model trains on. Each row is one lake reading, and the goal is to predict that reading's bloom level using only things known BEFORE it:
#   - the station's previous reading (last chl_a, temp, phosphorus, and the gap in days)
#   - rainfall and air temp in the week and two weeks leading up to it

import sys
import numpy as np
import pandas as pd

CLEAN = "data/nj_clean.csv"
WEATHER = "data/nj_weather.csv"
OUT = "data/training_dataset.csv"

# chl_a (ug/L) cutoffs for the four risk tiers
TIER_EDGES = [10, 20, 40]
TIER_NAMES = ["Safe", "Watch", "Warning", "Danger"]
ROUND = 1
MIN_GAP, MAX_GAP = 1, 365   # only pair readings 1-365 days apart
# longer gaps aren't useful


def tier(vals):
    return np.digitize(np.asarray(vals, dtype=float), TIER_EDGES)


def add_weather_windows(df, weather):
    # For each reading, sum/average the weather in the 7 and 14 days before it.
    # index the weather by date per coordinate.
    weather = weather.copy()
    weather["date"] = pd.to_datetime(weather["date"])

    by_coord = {}
    for key, g in weather.sort_values("date").groupby(["latr", "lonr"]):
        by_coord[key] = g.set_index("date")[["precip_mm", "airtemp_c", "airtemp_max_c"]]

    cols = ["precip_7d", "airtemp_7d_mean", "airtemp_7d_max", "precip_14d", "airtemp_14d_mean"]
    collected = {c: [] for c in cols}

    for row in df.itertuples(index=False):
        g = by_coord.get((row.latr, row.lonr))
        when = pd.Timestamp(row.date)
        if g is None:
            for c in cols:
                collected[c].append(np.nan)
            continue

        last7 = g.loc[when - pd.Timedelta(days=7): when - pd.Timedelta(days=1)]
        last14 = g.loc[when - pd.Timedelta(days=14): when - pd.Timedelta(days=1)]

        collected["precip_7d"].append(last7["precip_mm"].sum() if len(last7) else np.nan)
        collected["airtemp_7d_mean"].append(last7["airtemp_c"].mean() if len(last7) else np.nan)
        collected["airtemp_7d_max"].append(last7["airtemp_max_c"].max() if len(last7) else np.nan)
        collected["precip_14d"].append(last14["precip_mm"].sum() if len(last14) else np.nan)
        collected["airtemp_14d_mean"].append(last14["airtemp_c"].mean() if len(last14) else np.nan)

    for c in cols:
        df[c] = collected[c]
    return df


def main():
    df = pd.read_csv(CLEAN)
    try:
        weather = pd.read_csv(WEATHER)
    except FileNotFoundError:
        sys.exit("data/nj_weather.csv not found -- run scripts/pull_weather.py first.")

    df = df.dropna(subset=["chl_a", "date", "lat", "lon"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["latr"] = df["lat"].round(ROUND)
    df["lonr"] = df["lon"].round(ROUND)
    df = df.sort_values(["station", "date"])

    # Pull each station's previous reading forward with shift(1). 
    # Gap matters because readings aren't evenly spaced, so the model gets it as a feature.
    by_station = df.groupby("station")
    df["prev_chl_a"] = by_station["chl_a"].shift(1)
    df["prev_temp"] = by_station["temp"].shift(1)
    df["prev_phos"] = by_station["phosphorus"].shift(1)
    df["prev_date"] = by_station["date"].shift(1)

    df = df.dropna(subset=["prev_chl_a", "prev_date"])   # drops each station's first reading
    df["gap_days"] = (df["date"] - df["prev_date"]).dt.days
    df = df[(df["gap_days"] >= MIN_GAP) & (df["gap_days"] <= MAX_GAP)]

    df = add_weather_windows(df, weather)

    # target is the current reading's chl_a.
    # keep raw value, a log version (chl_a is really skewed), and the tier label.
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
    coverage = out["precip_7d"].notna().mean()
    print(f"rows with 7-day weather coverage: {coverage:.1%}")
    print("tier distribution (target):")
    print(out["tier_name"].value_counts().reindex(TIER_NAMES).to_string())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
