"""
train_model.py
Train the production CyanoCast risk model: two weather-aware random forest
classifiers, one for high-bloom risk (chl_a >= 20) and one for danger (chl_a >= 40).
Classification (not regression) is used on purpose, so the model commits to
flagging rare dangerous blooms instead of regressing toward the average.

Input:  data/training_dataset.csv
Output: models/model.pkl, models/model_meta.json
"""
import json
import os
from datetime import date

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

DATA = "data/training_dataset.csv"
MODEL = "models/model.pkl"
META = "models/model_meta.json"

CHEM = ["prev_chl_a", "prev_temp", "prev_phos", "gap_days"]
FEATURES = CHEM + ["precip_7d", "airtemp_7d_mean", "airtemp_7d_max",
                   "precip_14d", "airtemp_14d_mean"]
TIER_NAMES = ["Safe", "Watch", "Warning", "Danger"]
# Safety-first probability thresholds mapping model output to the 4 risk tiers.
# Deliberately low: for a swim-safety tool we prefer catching blooms over avoiding
# false alarms. Documented and tunable.
THRESHOLDS = {"danger": 0.30, "warning": 0.40, "watch": 0.20}


def clf():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                      class_weight="balanced", n_jobs=-1,
                                      random_state=0)),
    ])


def main():
    os.makedirs("models", exist_ok=True)
    df = pd.read_csv(DATA)
    X = df[FEATURES]
    y_high = (df["chl_a_target"] >= 20).astype(int)
    y_danger = (df["chl_a_target"] >= 40).astype(int)

    m_high = clf().fit(X, y_high)
    m_danger = clf().fit(X, y_danger)
    joblib.dump({"clf_high": m_high, "clf_danger": m_danger, "features": FEATURES,
                 "thresholds": THRESHOLDS, "tier_names": TIER_NAMES}, MODEL)

    imp = dict(sorted(zip(FEATURES, m_high.named_steps["rf"].feature_importances_.round(4)),
                      key=lambda kv: kv[1], reverse=True))
    meta = {
        "trained": date.today().isoformat(),
        "n_rows": int(len(df)),
        "features": FEATURES,
        "model": "two weather-aware RandomForest classifiers: P(chl_a>=20) and P(chl_a>=40), class_weight=balanced",
        "thresholds": THRESHOLDS,
        "tier_names": TIER_NAMES,
        "high_bloom_positives": int(y_high.sum()),
        "danger_positives": int(y_danger.sum()),
        "feature_importances_high": imp,
    }
    json.dump(meta, open(META, "w"), indent=2)
    print(f"trained classifiers on {len(df)} rows -> {MODEL}")
    print(f"high-bloom positives: {int(y_high.sum())}  danger positives: {int(y_danger.sum())}")
    print("top features (high-bloom classifier):")
    for k, v in list(imp.items())[:6]:
        print(f"  {k:18s}{v}")


if __name__ == "__main__":
    main()
