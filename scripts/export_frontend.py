"""
export_frontend.py
Score every lake's most recent reading with the trained classifiers and write
the JSON the CyanoCast frontend reads: current risk tier, a 0-100 bloom-risk
score, and the weather drivers behind it.

Inputs:  data/nj_clean.csv, data/nj_weather.csv, models/model.pkl
Output:  data/frontend/lakes.json
"""
import json
import os
from datetime import date

import joblib
import numpy as np
import pandas as pd

CLEAN = "data/nj_clean.csv"
WEATHER = "data/nj_weather.csv"
OUT = "data/frontend/lakes.json"

ROUND = 1
NOMINAL_LEAD = 30
MIN_READINGS = 3
RECENT_YEARS = 5


def window_feats(g, asof):
    w7 = g.loc[asof - pd.Timedelta(days=7): asof - pd.Timedelta(days=1)]
    w14 = g.loc[asof - pd.Timedelta(days=14): asof - pd.Timedelta(days=1)]
    return {
        "precip_7d": w7["precip_mm"].sum() if len(w7) else np.nan,
        "airtemp_7d_mean": w7["airtemp_c"].mean() if len(w7) else np.nan,
        "airtemp_7d_max": w7["airtemp_max_c"].max() if len(w7) else np.nan,
        "precip_14d": w14["precip_mm"].sum() if len(w14) else np.nan,
        "airtemp_14d_mean": w14["airtemp_c"].mean() if len(w14) else np.nan,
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
    clf_high, clf_danger = bundle["clf_high"], bundle["clf_danger"]
    feats, th, names = bundle["features"], bundle["thresholds"], bundle["tier_names"]

    df = pd.read_csv(CLEAN).dropna(subset=["chl_a", "date", "lat", "lon"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["latr"] = df["lat"].round(ROUND)
    df["lonr"] = df["lon"].round(ROUND)

    wx = pd.read_csv(WEATHER)
    wx["date"] = pd.to_datetime(wx["date"])
    by_coord = {k: g.set_index("date")[["precip_mm", "airtemp_c", "airtemp_max_c"]]
                for k, g in wx.sort_values("date").groupby(["latr", "lonr"])}
    wx_asof = wx["date"].max()
    cutoff = pd.Timestamp(date.today()) - pd.DateOffset(years=RECENT_YEARS)

    rows = []
    for station, g in df.sort_values("date").groupby("station"):
        if len(g) < MIN_READINGS:
            continue
        last = g.iloc[-1]
        if last["date"] < cutoff:
            continue
        wcoord = by_coord.get((last["latr"], last["lonr"]))
        asof = min(wx_asof, last["date"] + pd.Timedelta(days=NOMINAL_LEAD)) if wcoord is not None else last["date"]
        wf = window_feats(wcoord, asof) if wcoord is not None else {
            k: np.nan for k in ["precip_7d", "airtemp_7d_mean", "airtemp_7d_max", "precip_14d", "airtemp_14d_mean"]}

        feat_row = {"prev_chl_a": last["chl_a"], "prev_temp": last["temp"],
                    "prev_phos": last["phosphorus"], "gap_days": NOMINAL_LEAD, **wf}
        X = pd.DataFrame([[feat_row[c] for c in feats]], columns=feats)
        p_high = float(clf_high.predict_proba(X)[0, 1])
        p_danger = float(clf_danger.predict_proba(X)[0, 1])
        tier = risk_tier(p_high, p_danger, th)

        rows.append({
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

    rows.sort(key=lambda r: (-r["risk_tier"], -r["risk_score"]))
    out = {"generated": date.today().isoformat(), "tier_names": names,
           "thresholds": th, "n_lakes": len(rows), "lakes": rows}
    json.dump(out, open(OUT, "w"), indent=2)
    from collections import Counter
    print(f"wrote {OUT} with {len(rows)} stations")
    print("tier counts:", dict(Counter(r["risk_name"] for r in rows)))


if __name__ == "__main__":
    main()
