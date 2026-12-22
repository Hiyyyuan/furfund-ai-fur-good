"""Queue-size (budget) sensitivity for the v5 fund-first queue.

Shelters will not all fund the same share of listings. This prices the
operating knob on the same v5 out-of-fold scores, with the production
policy applied at every size: within-species ranking mixed 60/40
dog/cat (allocation_audit.py) plus the shelter-verified urgent-need
bypass (urgent_lane.py). Reports precision, lagging-pet and 100+-day
capture, lagging-cat coverage, and the marginal truly-lagging pets
reached per 100 extra queue slots, so the diminishing return past
the default 20% queue is explicit rather than assumed.

Reproduce: python3 notebook/queue_budget.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/queue_budget_v5.json + printed summary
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
SHARES = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]


def top_idx(mask, k):
    idx = np.where(mask)[0]
    return idx[np.argsort(-s[idx])[:k]]


def production_queue(k):
    n_dog = int(round(0.6 * k))
    queue = np.concatenate([top_idx(typ == 1, n_dog), top_idx(typ == 2, k - n_dog)])
    serious = np.where(health == 3)[0]
    urgent_out = np.array([i for i in serious if i not in set(queue.tolist())])
    displaced = [i for i in queue[np.argsort(s[queue])] if health[i] != 3][: len(urgent_out)]
    return np.array([i for i in queue if i not in set(displaced)] + urgent_out.tolist())


lagging_cats = int(y[typ == 2].sum())
sizes = {}
prev = None
for share in SHARES:
    k = int(round(share * len(y)))
    q = production_queue(k)
    reached = int(y[q].sum())
    entry = {
        "queue_size": k,
        "precision": round(float(y[q].mean()), 4),
        "truly_lagging_reached": reached,
        "share_of_all_lagging_captured": round(reached / int(y.sum()), 4),
        "capture_100plus_day": round(float((speed[q] == 4).sum() / (speed == 4).sum()), 4),
        "lagging_cat_coverage": round(float(y[q][typ[q] == 2].sum() / lagging_cats), 4),
        "serious_injury_coverage": round(
            float((health[q] == 3).sum() / (health == 3).sum()), 4),
        "marginal_lagging_per_100_extra_slots": None,
    }
    if prev is not None:
        entry["marginal_lagging_per_100_extra_slots"] = round(
            100 * (reached - prev[1]) / (k - prev[0]), 1)
    sizes[f"top_{int(share * 100)}pct"] = entry
    prev = (k, reached)

result = {
    "n": int(len(y)),
    "policy": "60/40 dog/cat guardrail + urgent-need bypass at every queue size",
    "queue_sizes": sizes,
    "note": "Out-of-fold simulation on historical listings; precision is the "
            "share of queued pets that actually lagged (31+ days / not adopted). "
            "Marginal return is truly-lagging pets added per 100 extra slots "
            "versus the next-smaller queue shown.",
}
(ROOT / "model/queue_budget_v5.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
