"""Adoption-fee sponsorship: a cheap lever that only touches a minority.

The risk-band playbook mentions a fee-waiver conversation for the
long-wait band, but nobody had priced it. This script does, on the
production queue (top 20% by v5 OOF score, 60/40 dog/cat guardrail,
urgent-need bypass — same construction as subgroup_audit.py):

- What share of queue listings charge an adoption fee at all, and how
  large is it when they do?
- What would it cost, per 100 queue listings, for donors to sponsor
  (cover) the fee — uncapped, or capped at RM50/RM100/RM200 — held in
  escrow and released to the rescuer only on adoption?
- How does lag vary by fee band, raw and standardised for species x
  age mix (association only: fee is chosen by the rescuer and tracks
  breed/age/care already done, so this is NOT evidence that waiving a
  fee shortens the wait)?

Headline honesty check: most queue listings are already free, so fee
sponsorship cannot be the main lever — food over the realised wait
(model/need_sizing_v5.json, ~RM35.6k per 100 queue listings) dwarfs
the entire fee bill. The product consequence is a small optional
add-on at checkout, not a headline tier.

Reproduce: python3 notebook/adoption_fee.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/adoption_fee_v5.json + printed summary
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
typ = np.array([int(r["Type"]) for r in rows])
health = np.array([int(r["Health"]) for r in rows])
age = np.array([int(r["Age"]) for r in rows])
fee = np.array([float(r["Fee"] or 0) for r in rows])
speed = np.array([int(r["AdoptionSpeed"]) for r in rows])
y = (speed >= 3).astype(int)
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


in_queue = np.zeros(len(rows), dtype=bool)
in_queue[production_queue()] = True
assert in_queue.sum() == K


def auc(yy, ss):
    order = np.argsort(ss, kind="stable")
    ranks = np.empty(len(ss), dtype=float)
    sorted_s = ss[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos, neg = yy.sum(), len(yy) - yy.sum()
    return float((ranks[yy == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def fee_stats(mask):
    f = fee[mask]
    paid = f[f > 0]
    return {
        "n": int(mask.sum()),
        "free_share": round(float((f == 0).mean()), 4),
        "mean_fee_rm": round(float(f.mean()), 2),
        "median_fee_paid_rm": round(float(np.median(paid)), 2) if len(paid) else None,
        "mean_fee_paid_rm": round(float(paid.mean()), 2) if len(paid) else None,
        "share_fee_le_50": round(float((f <= 50).mean()), 4),
        "share_fee_le_100": round(float((f <= 100).mean()), 4),
        "total_fee_rm_per_100_listings": round(float(f.mean() * 100), 2),
        "lag_rate": round(float(y[mask].mean()), 4),
    }


def age_band(a):
    return 0 if a < 3 else 1 if a < 6 else 2 if a < 12 else 3 if a < 24 else 4


strata = {}
for i in range(len(rows)):
    strata.setdefault((int(typ[i]), age_band(int(age[i]))), []).append(i)
weights = {k: len(v) / len(rows) for k, v in strata.items()}


def standardised_lag(mask):
    num = den = 0.0
    for k, idx in strata.items():
        sub = [i for i in idx if mask[i]]
        if sub:
            num += weights[k] * float(y[sub].mean())
            den += weights[k]
    return round(num / den, 4)


bands = {}
for label, lo, hi in [("free", 0, 0), ("rm1_50", 1, 50), ("rm51_100", 51, 100),
                      ("rm101_200", 101, 200), ("rm201_500", 201, 500),
                      ("rm501_plus", 501, float("inf"))]:
    m = (fee >= lo) & (fee <= hi)
    bands[label] = {
        "n": int(m.sum()),
        "listing_share": round(float(m.mean()), 4),
        "lag_rate": round(float(y[m].mean()), 4),
        "lag_rate_standardised_species_age": standardised_lag(m),
        "wait_100plus_rate": round(float((speed[m] == 4).mean()), 4),
        "mean_prediction": round(float(s[m].mean()), 4),
        "queue_share": round(float((m & in_queue).sum() / K), 4),
        "in_queue_rate": round(float(in_queue[m].mean()), 4),
    }

caps = {}
for cap in (50, 100, 200):
    f = fee[in_queue]
    caps[f"cap_rm{cap}"] = {
        "cost_rm_per_100_queue_listings": round(float(np.minimum(f, cap).mean() * 100), 2),
        "share_of_queue_fully_covered": round(float((f <= cap).mean()), 4),
    }
caps["uncapped"] = {
    "cost_rm_per_100_queue_listings": round(float(fee[in_queue].mean() * 100), 2),
    "share_of_queue_fully_covered": 1.0,
}

result = {
    "policy": "production top-20% queue: 60/40 dog/cat guardrail + urgent-need bypass, v5 OOF scores",
    "queue_size": K,
    "oof_auc_check": round(auc(y, s), 4),
    "queue_precision": round(float(y[in_queue].mean()), 4),
    "fee_by_group": {
        "all_listings": fee_stats(np.ones(len(rows), dtype=bool)),
        "production_queue": fee_stats(in_queue),
        "non_queue": fee_stats(~in_queue),
        "queue_dogs": fee_stats(in_queue & (typ == 1)),
        "queue_cats": fee_stats(in_queue & (typ == 2)),
    },
    "fee_bands": bands,
    "sponsorship_cost_queue": caps,
    "note": "Fee is the rescuer-set adoption fee at listing time (RM). "
            "Sponsorship = donor covers the fee, held and released to the "
            "rescuer only on adoption (pooled to the next fund-first pet "
            "if never adopted). Band lag rates are associations, "
            "standardised for species x age mix only; fee tracks breed "
            "and care already done, so this does not show waiving a fee "
            "shortens waits. Compare food over the realised wait "
            "(model/need_sizing_v5.json): RM35,611 per 100 queue listings.",
}
out = ROOT / "model/adoption_fee_v5.json"
out.write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
