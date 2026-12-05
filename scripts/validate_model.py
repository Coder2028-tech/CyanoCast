# Honest test of the model with leave-one-lake-out: train on every lake but one, predict the held-out lake, repeat
# Model never sees lake it is graded on, so this measures whether it generalizes instead of just memorizing.
# Two questions are answered:
#   A) Does weather help?  Compare regression error with and without weather + persistence baseline (guess last reading).
#   B) How does the deployed classifier do against baseline at catching blooms?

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
N_TREES = 200   #lighter than the final model since this trains around 95 times


def make_regressor():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(n_estimators=N_TREES, min_samples_leaf=2,
                                     n_jobs=-1, random_state=0)),
    ])


def make_classifier():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=2,
                                      class_weight="balanced", n_jobs=-1, random_state=0)),
    ])


def tier(v):
    return np.digitize(np.asarray(v, float), EDGES)


def precision_recall_f1(actual, predicted):
    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def main():
    df = pd.read_csv(DATA).reset_index(drop=True)

    # Group by rounded coordinate so one lake is held out at once
    df["lake_key"] = df["latr"].round(1).astype(str) + "_" + df["lonr"].round(1).astype(str)
    groups = df["lake_key"].values

    y = df["chl_a_target"].to_numpy(float)
    y_high = (df["chl_a_target"] >= 20).astype(int).to_numpy()
    y_danger = (df["chl_a_target"] >= 40).astype(int).to_numpy()

    # Collect out-of-fold predictions for each approach.
    reg_pred = {
        "persistence": df["prev_chl_a"].to_numpy(float),   # baseline needs no training
        "chemistry": np.full(len(df), np.nan),
        "weather": np.full(len(df), np.nan),
    }
    p_high = np.full(len(df), np.nan)
    p_danger = np.full(len(df), np.nan)

    logo = LeaveOneGroupOut()
    n_lakes = df["lake_key"].nunique()
    print(f"leave-one-lake-out over {n_lakes} lakes, {len(df)} rows")

    for i, (train_idx, test_idx) in enumerate(logo.split(df, groups=groups), 1):
        # regression: chem only vs chem+weather
        for name, feats in [("chemistry", CHEM), ("weather", WEATHER)]:
            model = make_regressor()
            model.fit(df.iloc[train_idx][feats], df.iloc[train_idx]["y_log"])
            reg_pred[name][test_idx] = np.expm1(model.predict(df.iloc[test_idx][feats]))

        # the deployed classifiers (only fit if both classes are present in the fold)
        if len(np.unique(y_high[train_idx])) == 2:
            ch = make_classifier()
            ch.fit(df.iloc[train_idx][WEATHER], y_high[train_idx])
            p_high[test_idx] = ch.predict_proba(df.iloc[test_idx][WEATHER])[:, 1]

        if len(np.unique(y_danger[train_idx])) == 2:
            cd = make_classifier()
            cd.fit(df.iloc[train_idx][WEATHER], y_danger[train_idx])
            p_danger[test_idx] = cd.predict_proba(df.iloc[test_idx][WEATHER])[:, 1]

        if i % 30 == 0:
            print(f"  fold {i}/{n_lakes}")

    # turn two probabilities into a predicted tier using the app's thresholds
    pred_tier = np.where(
        p_danger >= THRESHOLDS["danger"], 3,
        np.where(p_high >= THRESHOLDS["warning"], 2,
                 np.where(p_high >= THRESHOLDS["watch"], 1, 0)))
    true_tier = tier(y)

    def rmse_log(pred):
        a = np.log1p(np.clip(y, 0, None))
        b = np.log1p(np.clip(pred, 0, None))
        return round(float(np.sqrt(np.mean((a - b) ** 2))), 3)

    results = {
        "A_does_weather_help_regression_rmse_log": {
            "persistence": rmse_log(reg_pred["persistence"]),
            "chemistry_only": rmse_log(reg_pred["chemistry"]),
            "chemistry_plus_weather": rmse_log(reg_pred["weather"]),
        },
        "B_deployed_classifier_vs_persistence": {
            "high_bloom": {
                "classifier": precision_recall_f1(true_tier >= 2, pred_tier >= 2),
                "persistence": precision_recall_f1(true_tier >= 2, tier(df["prev_chl_a"]) >= 2),
            },
            "danger": {
                "classifier": precision_recall_f1(true_tier == 3, pred_tier == 3),
                "persistence": precision_recall_f1(true_tier == 3, tier(df["prev_chl_a"]) == 3),
            },
        },
        "counts": {
            "rows": int(len(df)),
            "high_bloom": int((true_tier >= 2).sum()),
            "danger": int((true_tier == 3).sum()),
        },
        "thresholds": THRESHOLDS,
    }

    with open("results/validation_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    oof = df[["station", "name", "lake_key", "date", "chl_a_target", "tier_name"]].copy()
    oof["pred_tier"] = pred_tier
    oof["p_high"] = p_high.round(3)
    oof["p_danger"] = p_danger.round(3)
    oof.to_csv("results/oof_predictions.csv", index=False)

    A = results["A_does_weather_help_regression_rmse_log"]
    print("\nA) Does weather help? (RMSE in log space, lower = better)")
    print(f"   persistence            {A['persistence']}")
    print(f"   chemistry only         {A['chemistry_only']}")
    print(f"   chemistry + weather    {A['chemistry_plus_weather']}")

    B = results["B_deployed_classifier_vs_persistence"]
    print("\nB) Deployed classifier vs persistence (precision/recall/F1)")
    for level in ["high_bloom", "danger"]:
        c = B[level]["classifier"]
        p = B[level]["persistence"]
        print(f"   {level:11s} classifier {c['precision']:.2f}/{c['recall']:.2f}/{c['f1']:.2f}"
              f"   persistence {p['precision']:.2f}/{p['recall']:.2f}/{p['f1']:.2f}")


if __name__ == "__main__":
    main()
