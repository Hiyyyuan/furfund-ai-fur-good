"""Verification tiers sized to the queue's payee distribution.

The rescuer-concentration audit showed most fund-first payees hold a
single queue slot, so heavy up-front verification would tax exactly
the small rescuers the queue is meant to reach. This script sizes a
three-tier policy on the production top-20% queue (60/40 dog/cat
guardrail + urgent-need bypass, v5 OOF scores, same policy as
rescuer_concentration.py):

  Light    cumulative payout <= RM250   phone + bank-name match + receipt
  Standard cumulative payout <= RM1,000 + ID check, second receipt review
  Enhanced cumulative payout >  RM1,000 + org/registration docs or
                                          site visit, dual approval

Cumulative payout per rescuer is proxied by queue slots x a per-slot
funded-need scenario (RM150 food-and-care tier and the RM250 top
tier from the demo), because historical listings carry no payout
amounts. That makes the tier shares a sizing estimate for operations
planning, not a fraud model: thresholds are policy, and receipt
checks apply at every tier before money moves.

Reproduce: python3 notebook/verification_tiers.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/verification_tiers_v5.json + printed summary
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
typ = np.array([int(r["Type"]) for r in rows])
health = np.array([int(r["Health"]) for r in rows])
resc = [r["RescuerID"] for r in rows]
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(rows) == len(s) == 14993
K = int(round(0.20 * len(rows)))


def production_queue():
    quotas = {1: int(round(0.6 * K)), 2: K - int(round(0.6 * K))}
    taken = []
    for i in np.argsort(-s):
        if len(taken) >= K:
            break
        if quotas[typ[i]] <= 0:
            continue
        taken.append(int(i))
        quotas[typ[i]] -= 1
    serious_out = [i for i in np.where(health == 3)[0] if i not in set(taken)]
    displaced = [i for i in sorted(taken, key=lambda i: s[i])
                 if health[i] != 3][:len(serious_out)]
    return [i for i in taken if i not in set(displaced)] + serious_out


queue = production_queue()
slots = Counter(resc[i] for i in queue)
slot_counts = np.array(sorted(slots.values()))
assert len(queue) == K and slot_counts.sum() == K

TIERS = [("light", 250), ("standard", 1000), ("enhanced", float("inf"))]


def tier_of(amount):
    for name, cap in TIERS:
        if amount <= cap:
            return name
    raise AssertionError


def scenario(per_slot_rm):
    out = {}
    for name, _ in TIERS:
        members = [c for c in slot_counts if tier_of(c * per_slot_rm) == name]
        out[name] = {
            "rescuers": len(members),
            "rescuer_share": round(len(members) / len(slot_counts), 4),
            "queue_slots": int(sum(members)),
            "slot_share": round(sum(members) / K, 4),
            "payout_rm_proxy": int(sum(members) * per_slot_rm),
        }
    return out


result = {
    "policy": "production top-20% queue: 60/40 dog/cat guardrail + urgent-need bypass, v5 OOF scores",
    "queue_size": K,
    "rescuers_in_queue": int(len(slot_counts)),
    "slots_per_rescuer": {
        "one_slot_share": round(float((slot_counts == 1).mean()), 4),
        "median": float(np.median(slot_counts)),
        "p90": float(np.percentile(slot_counts, 90)),
        "max": int(slot_counts.max()),
    },
    "tier_caps_cumulative_rm": {"light": 250, "standard": 1000, "enhanced": ">1000"},
    "scenarios": {
        "rm150_per_slot": scenario(150),
        "rm250_per_slot": scenario(250),
    },
    "note": "Per-slot amounts are demo tier scenarios, not observed payouts; "
            "tier shares size the verification workload, receipt checks apply at every tier.",
}
out = ROOT / "model/verification_tiers_v5.json"
out.write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
