"""
validate_model.py
Honest leave-one-lake-out evaluation, two questions:

  A) Does weather help the learned model?
     Compare regression RMSE: persistence vs chemistry-only vs chemistry+weather.
  B) How does the deployed risk classifier compare to the persistence baseline
     at catching blooms? Precision / recall / F1 on high-bloom and Danger, at the
     app's safety-first thresholds.

Input:  data/training_dataset.csv
Output: results/validation_metrics.json, results/oof_predictions.csv
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline

DATA = "data/training_dataset.csv"
os.makedirs("results", exist_ok=True)

CHEM = ["prev_chl_a", "prev_temp", "prev_phos", "gap_days"]
WEATHER = CHEM + ["precip_7d", "airtemp_7d_mean", "airtemp_7d_max",
                  "precip_14d", "airtemp_14d_mean"]
EDGES = [10, 20, 40]
THRESHOLDS = {"danger": 0.30, "warning": 0.40, "watch": 0.20}
N_TREES = 200


def reg():
    return Pipeline([("i", SimpleImputer(strategy="median")),
                     ("m", RandomForestRegressor(n_estimators=N_TREES, min_samples_leaf=2,
                                                 n_jobs=-1, random_state=0))])


def clf():
    return Pipeline([("i", SimpleImputer(strategy="median")),
                     ("m", RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=2,
                                                  class_weight="balanced", n_jobs=-1, random_state=0))])


def tier(v):
    return np.digitize(np.asarray(v, float), EDGES)


def prf(yt, yp):
    tp = int((yt & yp).sum()); fp = int((~yt & yp).sum()); fn = int((yt & ~yp).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)}


def main():
    df = pd.read_csv(DATA).reset_index(drop=True)
    df["lake_key"] = df["latr"].round(1).astype(str) + "_" + df["lonr"].round(1).astype(str)
    g = df["lake_key"].values
    y = df["chl_a_target"].to_numpy(float)
    y_high = (df["chl_a_target"] >= 20).astype(int).to_numpy()
    y_danger = (df["chl_a_target"] >= 40).astype(int).to_numpy()

    reg_pred = {"persistence": df["prev_chl_a"].to_numpy(float),
                "chemistry": np.full(len(df), np.nan),
                "weather": np.full(len(df), np.nan)}
    p_high = np.full(len(df), np.nan)
    p_danger = np.full(len(df), np.nan)

    logo = LeaveOneGroupOut()
    n = df["lake_key"].nunique()
    print(f"leave-one-lake-out over {n} lakes, {len(df)} rows")
    for i, (tr, te) in enumerate(logo.split(df, groups=g), 1):
        for name, feats in [("chemistry", CHEM), ("weather", WEATHER)]:
            m = reg(); m.fit(df.iloc[tr][feats], df.iloc[tr]["y_log"])
            reg_pred[name][te] = np.expm1(m.predict(df.iloc[te][feats]))
        if len(np.unique(y_high[tr])) == 2:
            ch = clf(); ch.fit(df.iloc[tr][WEATHER], y_high[tr])
            p_high[te] = ch.predict_proba(df.iloc[te][WEATHER])[:, 1]
        if len(np.unique(y_danger[tr])) == 2:
            cd = clf(); cd.fit(df.iloc[tr][WEATHER], y_danger[tr])
            p_danger[te] = cd.predict_proba(df.iloc[te][WEATHER])[:, 1]
        if i % 30 == 0:
            print(f"  fold {i}/{n}")

    # deployed tier from classifier probabilities
    pred_tier = np.where(p_danger >= THRESHOLDS["danger"], 3,
                np.where(p_high >= THRESHOLDS["warning"], 2,
                np.where(p_high >= THRESHOLDS["watch"], 1, 0)))
    tt = tier(y)

    def rmse_log(pred):
        return round(float(np.sqrt(np.mean(
            (np.log1p(np.clip(y, 0, None)) - np.log1p(np.clip(pred, 0, None))) ** 2))), 3)

    results = {
        "A_does_weather_help_regression_rmse_log": {
            "persistence": rmse_log(reg_pred["persistence"]),
            "chemistry_only": rmse_log(reg_pred["chemistry"]),
            "chemistry_plus_weather": rmse_log(reg_pred["weather"]),
        },
        "B_deployed_classifier_vs_persistence": {
            "high_bloom": {
                "classifier": prf(tt >= 2, pred_tier >= 2),
                "persistence": prf(tt >= 2, tier(df["prev_chl_a"]) >= 2),
            },
            "danger": {
                "classifier": prf(tt == 3, pred_tier == 3),
                "persistence": prf(tt == 3, tier(df["prev_chl_a"]) == 3),
            },
        },
        "counts": {"rows": int(len(df)), "high_bloom": int((tt >= 2).sum()),
                   "danger": int((tt == 3).sum())},
        "thresholds": THRESHOLDS,
    }
    json.dump(results, open("results/validation_metrics.json", "w"), indent=2)

    out = df[["station", "name", "lake_key", "date", "chl_a_target", "tier_name"]].copy()
    out["pred_tier"] = pred_tier
    out["p_high"] = p_high.round(3)
    out["p_danger"] = p_danger.round(3)
    out.to_csv("results/oof_predictions.csv", index=False)

    A = results["A_does_weather_help_regression_rmse_log"]
    print("\nA) Does weather help? (RMSE in log space, lower = better)")
    print(f"   persistence            {A['persistence']}")
    print(f"   chemistry only         {A['chemistry_only']}")
    print(f"   chemistry + weather    {A['chemistry_plus_weather']}")
    B = results["B_deployed_classifier_vs_persistence"]
    print("\nB) Deployed classifier vs persistence (precision/recall/F1)")
    for lvl in ["high_bloom", "danger"]:
        c, p = B[lvl]["classifier"], B[lvl]["persistence"]
        print(f"   {lvl:11s} classifier {c['precision']:.2f}/{c['recall']:.2f}/{c['f1']:.2f}"
              f"   persistence {p['precision']:.2f}/{p['recall']:.2f}/{p['f1']:.2f}")


if __name__ == "__main__":
    main()
