"""Rescuer concentration: does the fund-first queue get captured by
large shelters, and what would a per-rescuer cap cost?

RescuerID is excluded from the model (train/test rescuers do not
overlap, so it would leak), but it is the right unit for an allocation
audit: payouts go to rescuers, so concentration decides both fairness
(small rescuers crowded out?) and operations (how many payees must be
verified per queue). Computed on the production top-20% queue
(60/40 dog/cat guardrail + urgent-need bypass, same policy as
need_sizing.py) from v5 out-of-fold scores.

Cap simulation: greedy by score subject to the 60/40 species quotas
and a per-rescuer slot cap, then the urgent bypass is applied on top
(bypass pets may exceed the cap by design, as in production).

Reproduce: python3 notebook/rescuer_concentration.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/rescuer_concentration_v5.json + printed summary
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
speed = np.array([int(r["AdoptionSpeed"]) for r in rows])
y = (speed >= 3).astype(int)
typ = np.array([int(r["Type"]) for r in rows])
health = np.array([int(r["Health"]) for r in rows])
resc = [r["RescuerID"] for r in rows]
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(rows) == len(s) == 14993
K = int(round(0.20 * len(rows)))


def apply_bypass(queue):
    queue = list(queue)
    serious_out = [i for i in np.where(health == 3)[0]
                   if i not in set(queue)]
    displaced = [i for i in sorted(queue, key=lambda i: s[i])
                 if health[i] != 3][:len(serious_out)]
    return np.array([i for i in queue if i not in set(displaced)]
                    + serious_out)


def production_queue(cap=None):
    quotas = {1: int(round(0.6 * K)), 2: K - int(round(0.6 * K))}
    taken, per_rescuer = [], Counter()
    for i in np.argsort(-s):
        if len(taken) >= K:
            break
        if quotas[typ[i]] <= 0:
            continue
        if cap is not None and per_rescuer[resc[i]] >= cap:
            continue
        taken.append(int(i))
        per_rescuer[resc[i]] += 1
        quotas[typ[i]] -= 1
    return apply_bypass(taken)


queue = production_queue()
in_q = np.zeros(len(rows), dtype=bool)
in_q[queue] = True
listing_counts = Counter(resc)
queue_counts = Counter(resc[i] for i in queue)
size = np.array([listing_counts[r] for r in resc])


def bucket(mask):
    return {
        "listings": int(mask.sum()),
        "listing_share": round(float(mask.mean()), 4),
        "actual_lag_rate": round(float(y[mask].mean()), 4),
        "mean_prediction": round(float(s[mask].mean()), 4),
        "in_queue_rate": round(float(in_q[mask].mean()), 4),
        "queue_slot_share": round(float(in_q[mask].sum() / K), 4),
        "queue_precision": round(float(y[mask & in_q].mean()), 4),
        "lag_recall_within_bucket": round(
            float(y[mask & in_q].sum() / y[mask].sum()), 4),
    }


buckets = {
    "rescuer_1_listing": bucket(size == 1),
    "rescuer_2_5_listings": bucket((size >= 2) & (size <= 5)),
    "rescuer_6_20_listings": bucket((size >= 6) & (size <= 20)),
    "rescuer_21_50_listings": bucket((size >= 21) & (size <= 50)),
    "rescuer_51plus_listings": bucket(size > 50),
}

concentration = {}
for top_n in (1, 5, 10, 20, 50, 100):
    concentration[f"top_{top_n}_rescuers"] = {
        "queue_slot_share": round(
            sum(v for _, v in queue_counts.most_common(top_n)) / K, 4),
        "listing_share": round(
            sum(v for _, v in listing_counts.most_common(top_n))
            / len(rows), 4),
    }

caps = {}
for cap in (3, 5, 10, 20, 50):
    capped = production_queue(cap=cap)
    caps[f"cap_{cap}_slots_per_rescuer"] = {
        "queue_precision": round(float(y[capped].mean()), 4),
        "truly_lagging_reached": int(y[capped].sum()),
        "share_of_100plus_day_pets": round(
            float((speed[capped] == 4).sum() / (speed == 4).sum()), 4),
        "distinct_rescuers": len({resc[i] for i in capped}),
    }

result = {
    "n": int(len(rows)),
    "policy": "production top-20% queue: 60/40 dog/cat guardrail + "
              "urgent-need bypass, v5 OOF scores",
    "queue_size": int(K),
    "queue_precision": round(float(y[queue].mean()), 4),
    "rescuers_total": len(listing_counts),
    "rescuers_in_queue": len(queue_counts),
    "queue_rescuers_with_one_slot": sum(
        1 for v in queue_counts.values() if v == 1),
    "queue_rescuers_with_one_slot_share": round(
        sum(1 for v in queue_counts.values() if v == 1)
        / len(queue_counts), 4),
    "slots_per_queue_rescuer_mean": round(K / len(queue_counts), 2),
    "max_slots_one_rescuer": max(queue_counts.values()),
    "concentration": concentration,
    "by_rescuer_size": buckets,
    "per_rescuer_cap_simulation": caps,
    "note": "RescuerID is an audit unit only, never a model feature "
            "(train/test rescuers do not overlap). Cap simulation is "
            "greedy by score under the 60/40 quotas; the urgent bypass "
            "is applied afterwards and may exceed the cap by design.",
}
(ROOT / "model/rescuer_concentration_v5.json").write_text(
    json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
