# Trains the model the app actually uses. Instead of predicting the exact chl_a number (a regression that quietly plays it safe and misses the big spikes)
# We train two classifiers: one for "is this a high bloom" (chl_a >= 20) and one for "is this dangerous" (chl_a >= 40). 
# class_weight="balanced" makes classifiers also care about the rare bloom cases instead of ignoring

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

# tiers are set low because for a swim-safety tool we would rather over-warn than miss a real bloom
THRESHOLDS = {"danger": 0.30, "warning": 0.40, "watch": 0.20}


def make_classifier():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=0,
        )),
    ])


def main():
    os.makedirs("models", exist_ok=True)
    df = pd.read_csv(DATA)
    X = df[FEATURES]

    y_high = (df["chl_a_target"] >= 20).astype(int)
    y_danger = (df["chl_a_target"] >= 40).astype(int)

    high_model = make_classifier().fit(X, y_high)
    danger_model = make_classifier().fit(X, y_danger)

    joblib.dump(
        {
            "clf_high": high_model,
            "clf_danger": danger_model,
            "features": FEATURES,
            "thresholds": THRESHOLDS,
            "tier_names": TIER_NAMES,
        },
        MODEL,
    )

    # Save which sorted features mattered most so we can check the model
    importances = high_model.named_steps["rf"].feature_importances_.round(4)
    ranked = dict(sorted(zip(FEATURES, importances), key=lambda kv: kv[1], reverse=True))

    meta = {
        "trained": date.today().isoformat(),
        "n_rows": int(len(df)),
        "features": FEATURES,
        "model": "two weather-aware RandomForest classifiers: P(chl_a>=20) and P(chl_a>=40), class_weight=balanced",
        "thresholds": THRESHOLDS,
        "tier_names": TIER_NAMES,
        "high_bloom_positives": int(y_high.sum()),
        "danger_positives": int(y_danger.sum()),
        "feature_importances_high": ranked,
    }
    with open(META, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"trained classifiers on {len(df)} rows -> {MODEL}")
    print(f"high-bloom positives: {int(y_high.sum())}  danger positives: {int(y_danger.sum())}")
    print("top features (high-bloom classifier):")
    for name, score in list(ranked.items())[:6]:
        print(f"  {name:18s}{score}")


if __name__ == "__main__":
    main()
