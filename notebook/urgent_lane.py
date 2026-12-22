"""Urgent-need bypass lane simulation for the v5 fund-first queue.

The allocation audit found serious-injury pets (Health=3, n=34) are the
one group the model under-predicts (mean prediction 0.599 vs 73.5%
actually lagging), and only about half reach the fund-first queue.
FurFund's policy: a shelter-verified urgent medical need bypasses the
ranking entirely (receipt-verified before payout). This script prices
that policy on the same v5 out-of-fold scores: swap every serious-injury
pet outside the 60/40 guardrail queue in, displacing the lowest-scored
non-urgent queue members, queue size unchanged.

Reproduce: python3 notebook/urgent_lane.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/urgent_lane_v5.json + printed summary
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
speed = np.array([int(r["AdoptionSpeed"]) for r in rows])
y = (speed >= 3).astype(int)              # lag = 31+ days / not adopted
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
typ = np.array([int(r["Type"]) for r in rows])
health = np.array([int(r["Health"]) for r in rows])
assert len(y) == len(s) == 14993
K = int(round(0.20 * len(y)))             # funded-first queue size


def top_idx(mask, k):
    idx = np.where(mask)[0]
    return idx[np.argsort(-s[idx])[:k]]


# 60/40 dog/cat guardrail queue (see allocation_audit.py)
n_dog = int(round(0.6 * K))
queue = np.concatenate([top_idx(typ == 1, n_dog), top_idx(typ == 2, K - n_dog)])


def queue_stats(q):
    return {
        "precision": round(float(y[q].mean()), 4),
        "truly_lagging_reached": int(y[q].sum()),
        "capture_100plus_day": round(float((speed[q] == 4).sum() / (speed == 4).sum()), 4),
    }


serious = np.where(health == 3)[0]
urgent_out = np.array([i for i in serious if i not in set(queue.tolist())])
# Displace the lowest-scored non-urgent members, same count.
displaced = [i for i in queue[np.argsort(s[queue])] if health[i] != 3][: len(urgent_out)]
queue_urgent = np.array([i for i in queue if i not in set(displaced)] + urgent_out.tolist())

result = {
    "n": int(len(y)),
    "queue_size_top20": K,
    "serious_injury": {
        "n": int(len(serious)),
        "actual_lag_rate": round(float(y[serious].mean()), 4),
        "mean_prediction": round(float(s[serious].mean()), 4),
        "in_guardrail_queue": int(len(serious) - len(urgent_out)),
        "swapped_in_by_bypass": int(len(urgent_out)),
        "lag_rate_of_swapped_in": round(float(y[urgent_out].mean()), 4),
        "lag_rate_of_displaced": round(float(y[displaced].mean()), 4),
    },
    "guardrail_60_40": queue_stats(queue),
    "guardrail_plus_urgent_bypass": queue_stats(queue_urgent),
    "note": "Small-sample caution: only 34 serious-injury listings. "
            "In production the bypass requires shelter verification and "
            "receipt-checked payout, so it cannot be gamed by editing a field.",
}
(ROOT / "model/urgent_lane_v5.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
