# Scores every lake's most recent reading and writes the JSON the website loads.
# The app itself has no backend, just reads this file

import json
import os
from collections import Counter
from datetime import date

import joblib
import numpy as np
import pandas as pd

CLEAN = "data/nj_clean.csv"
WEATHER = "data/nj_weather.csv"
OUT = "data/frontend/lakes.json"

ROUND = 1
NOMINAL_LEAD = 30     # we don't know the next sample date, so assume around 1 month out
MIN_READINGS = 3      # skip stations with barely any history
RECENT_YEARS = 5      # skip stations that haven't been sampled in years


def window_feats(g, asof):
    last7 = g.loc[asof - pd.Timedelta(days=7): asof - pd.Timedelta(days=1)]
    last14 = g.loc[asof - pd.Timedelta(days=14): asof - pd.Timedelta(days=1)]
    return {
        "precip_7d": last7["precip_mm"].sum() if len(last7) else np.nan,
        "airtemp_7d_mean": last7["airtemp_c"].mean() if len(last7) else np.nan,
        "airtemp_7d_max": last7["airtemp_max_c"].max() if len(last7) else np.nan,
        "precip_14d": last14["precip_mm"].sum() if len(last14) else np.nan,
        "airtemp_14d_mean": last14["airtemp_c"].mean() if len(last14) else np.nan,
    }


def risk_tier(p_high, p_danger, th):
    if p_danger >= th["danger"]:
        return 3
    if p_high >= th["warning"]:
        return 2
    if p_high >= th["watch"]:
        return 1
    return 0


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    bundle = joblib.load("models/model.pkl")
    clf_high = bundle["clf_high"]
    clf_danger = bundle["clf_danger"]
    feats = bundle["features"]
    thresholds = bundle["thresholds"]
    names = bundle["tier_names"]

    df = pd.read_csv(CLEAN).dropna(subset=["chl_a", "date", "lat", "lon"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["latr"] = df["lat"].round(ROUND)
    df["lonr"] = df["lon"].round(ROUND)

    weather = pd.read_csv(WEATHER)
    weather["date"] = pd.to_datetime(weather["date"])
    by_coord = {
        key: g.set_index("date")[["precip_mm", "airtemp_c", "airtemp_max_c"]]
        for key, g in weather.sort_values("date").groupby(["latr", "lonr"])
    }
    weather_asof = weather["date"].max()
    cutoff = pd.Timestamp(date.today()) - pd.DateOffset(years=RECENT_YEARS)

    lakes = []
    for station, g in df.sort_values("date").groupby("station"):
        if len(g) < MIN_READINGS:
            continue
        last = g.iloc[-1]
        if last["date"] < cutoff:
            continue

        coord_weather = by_coord.get((last["latr"], last["lonr"]))
        if coord_weather is not None:
            asof = min(weather_asof, last["date"] + pd.Timedelta(days=NOMINAL_LEAD))
            wf = window_feats(coord_weather, asof)
        else:
            wf = {k: np.nan for k in ["precip_7d", "airtemp_7d_mean", "airtemp_7d_max",
                                      "precip_14d", "airtemp_14d_mean"]}

        feat_row = {
            "prev_chl_a": last["chl_a"],
            "prev_temp": last["temp"],
            "prev_phos": last["phosphorus"],
            "gap_days": NOMINAL_LEAD,
            **wf,
        }
        X = pd.DataFrame([[feat_row[c] for c in feats]], columns=feats)
        p_high = float(clf_high.predict_proba(X)[0, 1])
        p_danger = float(clf_danger.predict_proba(X)[0, 1])
        tier = risk_tier(p_high, p_danger, thresholds)

        lakes.append({
            "station": station,
            "name": str(last["name"]) if pd.notna(last["name"]) else station,
            "lat": round(float(last["lat"]), 5),
            "lon": round(float(last["lon"]), 5),
            "latest_reading_date": last["date"].date().isoformat(),
            "latest_chl_a": round(float(last["chl_a"]), 1),
            "risk_tier": tier,
            "risk_name": names[tier],
            "risk_score": round(p_high * 100),
            "danger_prob": round(p_danger * 100),
            "drivers": {
                "precip_7d_mm": None if pd.isna(wf["precip_7d"]) else round(wf["precip_7d"], 1),
                "airtemp_7d_mean_c": None if pd.isna(wf["airtemp_7d_mean"]) else round(wf["airtemp_7d_mean"], 1),
            },
            "n_readings": int(len(g)),
        })

    # highest risk first so the app can show the worst lakes at the top
    lakes.sort(key=lambda r: (-r["risk_tier"], -r["risk_score"]))

    out = {
        "generated": date.today().isoformat(),
        "tier_names": names,
        "thresholds": thresholds,
        "n_lakes": len(lakes),
        "lakes": lakes,
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)

    print(f"wrote {OUT} with {len(lakes)} stations")
    print("tier counts:", dict(Counter(r["risk_name"] for r in lakes)))


if __name__ == "__main__":
    main()
