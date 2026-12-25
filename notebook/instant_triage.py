"""Instant in-browser triage score: a distilled logistic model.

The shelter form previously previewed every new listing at a hard-coded
55% lag-risk. This trains a small logistic regression on ONLY the fields
the shelter form collects (species, age, sex, neutered, vaccinated,
animals in listing, photos ready, description length, has a name), so the
exact same arithmetic can run in the browser with no server and no API
key: a rescuer gets an instant, explainable first score the moment they
list a pet, before the full v5 ensemble (photos + text + breed/state)
scores it for the fund-first queue.

Honest framing: this is a preview/distilled model, deliberately weaker
than v5. Its job is day-one feedback ("this listing looks high-risk;
here is why"), not queue ranking. 5-fold CV (seed 42, same folds as the
v5 evaluation) reports AUC/AP/logloss against the v1 baseline (0.702)
and v5 (0.746), plus top-20% queue precision if it were (mis)used alone.

Reproduce: .venv/bin/python notebook/instant_triage.py
Inputs:  data/train/train.csv
Outputs: model/instant_triage.json (coefficients + scaler + metrics,
         the exact constants embedded in app/index.html)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data/train/train.csv")
y = (df["AdoptionSpeed"] >= 3).astype(int).to_numpy()  # waits 31+ days


def features(d: pd.DataFrame) -> pd.DataFrame:
    """Form-available fields only; every transform is browser-replicable."""
    age = d["Age"].clip(0, 240).astype(float)
    log_age = np.log1p(age)
    desc_len = d["Description"].fillna("").str.len().astype(float)
    photo = d["PhotoAmt"].fillna(0).clip(0, 3)  # form buckets: 0/1/2/3+
    return pd.DataFrame({
        "is_cat": (d["Type"] == 2).astype(float),
        "log_age": log_age,
        "log_age_sq": log_age ** 2,
        "female": (d["Gender"] == 2).astype(float),
        "mixed_sex": (d["Gender"] == 3).astype(float),
        "neutered_yes": (d["Sterilized"] == 1).astype(float),
        "neutered_unsure": (d["Sterilized"] == 3).astype(float),
        "vaccinated_yes": (d["Vaccinated"] == 1).astype(float),
        "vaccinated_unsure": (d["Vaccinated"] == 3).astype(float),
        "log_qty": np.log1p(d["Quantity"].clip(1, 20).astype(float)),
        "no_photo": (photo == 0).astype(float),
        "photo_bucket": photo.astype(float),
        "log_desc_len": np.log1p(desc_len.clip(0, 2000)),
        "short_desc": (desc_len < 100).astype(float),
        "has_name": (d["Name"].fillna("").astype(str).str.strip() != "").astype(float),
        "cat_x_log_age": (d["Type"] == 2).astype(float) * log_age,
    })


X = features(df)
names = list(X.columns)
Xv = X.to_numpy()

# 5-fold CV, seed 42 (same protocol as v1/v5); scaler fit inside folds.
oof = np.zeros(len(df))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for tr, va in skf.split(Xv, y):
    m = make_pipeline(StandardScaler(),
                      LogisticRegression(C=1.0, max_iter=1000))
    m.fit(Xv[tr], y[tr])
    oof[va] = m.predict_proba(Xv[va])[:, 1]

auc = roc_auc_score(y, oof)
ap = average_precision_score(y, oof)
ll = log_loss(y, oof)
k = int(round(0.20 * len(df)))
top = np.argsort(-oof)[:k]
queue_precision = float(y[top].mean())
capture_100 = float((df["AdoptionSpeed"].to_numpy()[top] == 4).sum()
                    / (df["AdoptionSpeed"] == 4).sum())

# Final model on all rows; export raw-space constants for the browser:
# logit = intercept + sum(coef_i * (x_i - mean_i) / scale_i)
scaler = StandardScaler().fit(Xv)
lr = LogisticRegression(C=1.0, max_iter=1000).fit(scaler.transform(Xv), y)

out = {
    "model": "logistic regression on shelter-form fields only (distilled preview)",
    "n_train": int(len(df)),
    "target": "AdoptionSpeed>=3 (waits 31+ days)",
    "cv_5fold_seed42": {
        "auc": round(float(auc), 4),
        "ap": round(float(ap), 4),
        "logloss": round(float(ll), 4),
        "top20_precision_if_used_alone": round(queue_precision, 4),
        "capture_100plus_day_if_used_alone": round(capture_100, 4),
        "mean_oof_score": round(float(oof.mean()), 4),
        "base_rate": round(float(y.mean()), 4),
    },
    "reference": {"v1_baseline_auc": 0.702, "v5_ensemble_auc": 0.7458},
    "intercept": round(float(lr.intercept_[0]), 6),
    "features": [
        {"name": n, "coef": round(float(c), 6),
         "mean": round(float(mu), 6), "scale": round(float(sd), 6)}
        for n, c, mu, sd in zip(names, lr.coef_[0], scaler.mean_, scaler.scale_)
    ],
}
(ROOT / "model/instant_triage.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out["cv_5fold_seed42"], indent=2))
for f in out["features"]:
    print(f"{f['name']:20s} coef={f['coef']:+.3f}")
print("intercept", out["intercept"])
