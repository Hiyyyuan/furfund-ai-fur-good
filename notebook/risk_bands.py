"""Risk-band operating playbook: what a score should trigger.

A probability alone does not tell a rescuer what to do on listing day.
This cuts both scores FurFund shows -- the distilled in-browser instant
score (form fields only, AUC 0.653) and the v5 ensemble that ranks the
fund-first queue (AUC 0.746) -- into four fixed bands (<35%, 35-50%,
50-65%, 65%+) and reports, on the same out-of-fold predictions, each
band's share of listings, realised lag rate (31+ days), 100+-day share
and mean wait (band midpoints, 100+-day floored at 100: a lower bound,
same convention as shelter_days.py). The shelter form maps its instant
score to the matching band, its historical outcomes and a concrete next
action, so the day-one feedback is a playbook, not just a number.

Actions are operating policy, not measured effects: the band outcomes
are historical associations, and no claim is made that an action moves
a pet between bands. Instant-score bands are deliberately less sharp
than v5 bands (top band 68.9% vs 78.8% realised lag) -- that gap is
exactly why v5, not the preview score, ranks the queue.

Reproduce: .venv/bin/python notebook/risk_bands.py
Inputs:  data/train/train.csv, model/oof/oof_v5.npz
Outputs: model/risk_bands.json + printed summary
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data/train/train.csv")
speed = df["AdoptionSpeed"].to_numpy()
y = (speed >= 3).astype(int)              # lag = 31+ days / not adopted
days = np.array([0, 4, 19, 60.5, 100])[speed]   # lower-bound wait
assert len(y) == 14993

BANDS = [
    (0.00, 0.35, "Standard",
     "Complete the listing checklist and list normally; re-check if "
     "still waiting at day 14."),
    (0.35, 0.50, "Watch",
     "Fix every checklist gap now (photos, description, name, care "
     "status) and refresh the story/photo at day 14 if unadopted."),
    (0.50, 0.65, "Fund-first candidate",
     "Lead with a food/monthly tier and push the AI story; expect a "
     "long wait and budget for it from day one."),
    (0.65, 1.01, "Long-wait plan",
     "Monthly food + boarding tier, foster/fee-waiver conversation "
     "with the shelter, and a story refresh cadence -- plan for "
     "100+ days, do not wait to discover it."),
]


def band_stats(scores):
    out = []
    for lo, hi, name, action in BANDS:
        m = (scores >= lo) & (scores < hi)
        out.append({
            "band": name,
            "score_range": [lo, min(hi, 1.0)],
            "action": action,
            "n": int(m.sum()),
            "share_of_listings": round(float(m.mean()), 4),
            "mean_score": round(float(scores[m].mean()), 4),
            "realised_lag_rate": round(float(y[m].mean()), 4),
            "share_waiting_100plus_days": round(float((speed[m] == 4).mean()), 4),
            "mean_wait_days_lower_bound": round(float(days[m].mean()), 1),
        })
    return out


# Instant (distilled) score OOF: same features/folds as instant_triage.py.
def instant_features(d):
    age = d["Age"].clip(0, 240).astype(float)
    log_age = np.log1p(age)
    desc_len = d["Description"].fillna("").str.len().astype(float)
    photo = d["PhotoAmt"].fillna(0).clip(0, 3)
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
    }).to_numpy()


Xv = instant_features(df)
oof_instant = np.zeros(len(df))
for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(Xv, y):
    m = make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=1000))
    m.fit(Xv[tr], y[tr])
    oof_instant[va] = m.predict_proba(Xv[va])[:, 1]

oof_v5 = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(oof_v5) == len(y)

result = {
    "n_listings": int(len(y)),
    "base_lag_rate": round(float(y.mean()), 4),
    "wait_convention": "band midpoints 0/4/19/60.5, 100+-day floored "
                       "at 100 (lower bound)",
    "instant_score_bands": band_stats(oof_instant),
    "v5_ensemble_bands": band_stats(oof_v5),
    "note": "Band outcomes are historical out-of-fold associations; "
            "actions are operating policy, not measured effects.",
}
(ROOT / "model/risk_bands.json").write_text(
    json.dumps(result, indent=2) + "\n")
for label, bands in [("instant", result["instant_score_bands"]),
                     ("v5", result["v5_ensemble_bands"])]:
    for b in bands:
        print(f"{label:8s} {b['band']:22s} n={b['n']:5d} "
              f"share={b['share_of_listings']:.1%} "
              f"lag={b['realised_lag_rate']:.1%} "
              f"100+d={b['share_waiting_100plus_days']:.1%} "
              f"mean_wait>={b['mean_wait_days_lower_bound']:.1f}d")
