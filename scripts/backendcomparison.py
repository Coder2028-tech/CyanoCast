import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score, precision_recall_curve,
)

DATA_PATH = "data/training_dataset.csv"
FEATURES = [
    "prev_chl_a", "prev_temp",
    "gap_days",
    "precip_7d", "airtemp_7d_mean", "airtemp_7d_max",
    "precip_14d", "airtemp_14d_mean",
]
LAKE_COL = "station"
TARGET_COL = "chl_a_target"
DANGER = 40
MIN_ROWS = 5
SEED = 42

os.makedirs("results", exist_ok=True)

df = pd.read_csv(DATA_PATH).dropna(subset=FEATURES + [TARGET_COL, LAKE_COL])
df["is_danger"] = (df[TARGET_COL] >= DANGER).astype(int)
print(f"loaded {len(df)} rows, {df[LAKE_COL].nunique()} lakes, "
      f"{df['is_danger'].mean():.2%} danger prevalence\n")

def lolo(model_fn):
    counts = df.groupby(LAKE_COL).size()
    viable = counts[counts >= MIN_ROWS].index
    yt, yprob = [], []
    for lake in viable:
        te = df[df[LAKE_COL] == lake]
        tr = df[df[LAKE_COL] != lake]
        m = model_fn()
        m.fit(tr[FEATURES], tr["is_danger"])
        probs = m.predict_proba(te[FEATURES])
        if probs.shape[1] == 1:
            probs = np.zeros(len(te))
        else:
            probs = probs[:, 1]
        yprob.extend(probs)
        yt.extend(te["is_danger"])
    return np.array(yt), np.array(yprob)

def rf_fn():
    return RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced",
        random_state=SEED, n_jobs=-1,
    )

def lr_fn():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
    )

# logistic regression vs random forest using leave-one-lake-out cross-validation
yt_rf, p_rf = lolo(rf_fn)
yt_lr, p_lr = lolo(lr_fn)
with open("results/lr_vs_rf.txt", "w") as f:
    def rep(name, yt, prob):
        pred = (prob >= 0.5).astype(int)
        line = (f"  {name:<25} precision={precision_score(yt, pred, zero_division=0):.2f}  "
                f"recall={recall_score(yt, pred, zero_division=0):.2f}  "
                f"F1={f1_score(yt, pred, zero_division=0):.2f}")
        print(line); f.write(line + "\n")
    rep("Random Forest", yt_rf, p_rf)
    rep("Logistic Regression", yt_lr, p_lr)
    #persistance baseline numbers
    counts = df.groupby(LAKE_COL).size()
    viable = counts[counts >= MIN_ROWS].index
    sub = df[df[LAKE_COL].isin(viable)]
    pers_pred = (sub["prev_chl_a"] >= DANGER).astype(int).values
    pers_true = sub["is_danger"].values
    rep("Persistence", pers_true, pers_pred)

#Feature importance (RF on all data)
rf_full = rf_fn().fit(df[FEATURES], df["is_danger"])
imp = rf_full.feature_importances_
order = np.argsort(imp)
for i in order[::-1]:
    print(f"  {FEATURES[i]:<25} {imp[i]:.3f}")

plt.figure(figsize=(8, 5))
plt.barh([FEATURES[i] for i in order], imp[order], color="#0f766e")
plt.xlabel("Feature importance")
plt.title("What CyanoCast relies on (Random Forest)")
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

#Precision-recall curve
prec, rec, _ = precision_recall_curve(yt_rf, p_rf)
pred_default = (p_rf >= 0.5).astype(int)
r_d = recall_score(yt_rf, pred_default)
p_d = precision_score(yt_rf, pred_default)

plt.figure(figsize=(7, 5))
plt.plot(rec, prec, color="#0f766e", linewidth=2)
plt.scatter([r_d], [p_d], color="#dc2626", zorder=5, s=80,
            label=f"Default threshold 0.5 (recall {r_d:.2f}, precision {p_d:.2f})")
plt.xlabel("Recall (Danger tier)")
plt.ylabel("Precision (Danger tier)")
plt.title("Precision-Recall tradeoff on held-out NJ lakes")
plt.xlim(0, 1); plt.ylim(0, 1)
plt.grid(alpha=0.3); plt.legend()
plt.tight_layout()
plt.savefig("results/pr_curve.png", dpi=150, bbox_inches="tight")
plt.close()