"""Shelter-days burden covered by the v5 fund-first queue.

Precision says how many queued pets lag; shelters feel the wait in days
of food and boarding. This converts realised AdoptionSpeed bands to a
conservative lower-bound wait (band midpoints, and 100 days for the
censored 100+-day band, so the true burden is higher) and asks what
share of all shelter-days the production queue (60/40 dog/cat guardrail
+ urgent-need bypass, top 20%) covers, versus the same-size queue under
random or youngest-first ordering. A 130-day sensitivity for the
censored band is reported alongside. Food-cost translation uses
FurFund's own demo tier (RM20 food/week), labelled as an assumption,
not a market price.

Reproduce: python3 notebook/shelter_days.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/shelter_days_v5.json + printed summary
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
speed = np.array([int(r["AdoptionSpeed"]) for r in rows])
typ = np.array([int(r["Type"]) for r in rows])
health = np.array([int(r["Health"]) for r in rows])
age = np.array([float(r["Age"]) for r in rows])
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(speed) == len(s) == 14993

# AdoptionSpeed bands: 0 same day, 1 = 1-7d, 2 = 8-30d, 3 = 31-90d,
# 4 = still waiting after 100d (censored). Midpoints + censored floor.
BAND_DAYS = {0: 0.0, 1: 4.0, 2: 19.0, 3: 60.5}


def days(censored_floor):
    d = np.array([BAND_DAYS.get(int(v), censored_floor) for v in speed])
    return d


def top_idx(mask, k):
    idx = np.where(mask)[0]
    return idx[np.argsort(-s[idx])[:k]]


def production_queue(k):
    n_dog = int(round(0.6 * k))
    queue = np.concatenate([top_idx(typ == 1, n_dog),
                            top_idx(typ == 2, k - n_dog)])
    serious = np.where(health == 3)[0]
    urgent_out = np.array([i for i in serious
                           if i not in set(queue.tolist())])
    displaced = [i for i in queue[np.argsort(s[queue])]
                 if health[i] != 3][:len(urgent_out)]
    return np.array([i for i in queue if i not in set(displaced)]
                    + urgent_out.tolist())


k = int(round(0.20 * len(speed)))
queue = production_queue(k)
global_q = np.argsort(-s)[:k]
young_q = np.argsort(age)[:k]          # youngest-first ordering
old_q = np.argsort(-age)[:k]           # oldest-first ordering

result = {"n": int(len(speed)), "queue_size": k,
          "policy": "top 20%, 60/40 dog/cat guardrail + urgent bypass",
          "band_days_assumption": "midpoints 0/4/19/60.5; censored band "
                                  "at floor (lower bound)"}
for floor in (100.0, 130.0):
    d = days(floor)
    total = float(d.sum())
    entry = {
        "total_shelter_days": int(round(total)),
        "mean_days_per_listing": round(total / len(d), 1),
        "production_queue_days": int(round(float(d[queue].sum()))),
        "production_queue_share_of_all_days":
            round(float(d[queue].sum() / total), 4),
        "production_queue_mean_days": round(float(d[queue].mean()), 1),
        "global_top20_share": round(float(d[global_q].sum() / total), 4),
        "youngest_first_share": round(float(d[young_q].sum() / total), 4),
        "oldest_first_share": round(float(d[old_q].sum() / total), 4),
        "random_expected_share": 0.20,
        "queue_vs_youngest_days_ratio":
            round(float(d[queue].sum() / d[young_q].sum()), 2),
    }
    result[f"censored_floor_{int(floor)}d"] = entry

# Food-only translation at FurFund's own RM20/week tier (assumption).
d100 = days(100.0)
result["food_cost_translation"] = {
    "assumption": "RM20 food/week (FurFund demo tier), food only",
    "production_queue_food_rm_lower_bound":
        int(round(float(d100[queue].sum()) / 7 * 20)),
    "youngest_first_food_rm_lower_bound":
        int(round(float(d100[young_q].sum()) / 7 * 20)),
    "note": "Historical 14,993-listing cohort, not a forecast; "
            "boarding/vet excluded, censored band floored at 100d.",
}
(ROOT / "model/shelter_days_v5.json").write_text(
    json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
