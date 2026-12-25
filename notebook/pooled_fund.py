"""Earmarked vs pooled giving: what happens when the pet goes home early.

FurFund asks donors to fund a named pet, but a one-time food grant can
outlive the wait it was meant to cover: if the pet is adopted quickly,
the unspent remainder is stranded on that listing while queue-mates
still wait. This prices that leakage on the production queue (top 20%,
60/40 dog/cat guardrail + urgent bypass, v5 OOF) and compares three
policies at the same donor spend:

  earmarked   fixed grant G to one listing, food-only, leftover stranded
  pooled      same grants pooled across the queue and reallocated to
              listings still waiting (leftover only if the whole queue
              is covered)
  monthly     RM50/month that stops at adoption (payments for each
              started 30-day month, capped at realised food need)

Food need uses the site's own tier, RM20/week/animal, scaled by the
listing's Quantity, over realised wait (AdoptionSpeed midpoints,
100+-day floored at 100 days: a lower bound, so stranded shares are
upper bounds). Retrospective simulation on historical waits, not a
forecast of donor behaviour.

Reproduce: python3 notebook/pooled_fund.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/pooled_fund_v5.json + printed summary
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
speed = np.array([int(r["AdoptionSpeed"]) for r in rows])
y = (speed >= 3).astype(int)
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
typ = np.array([int(r["Type"]) for r in rows])
health = np.array([int(r["Health"]) for r in rows])
qty = np.array([max(1, int(r["Quantity"])) for r in rows], dtype=float)
assert len(y) == len(s) == 14993


def production_queue(k):
    def top_idx(mask, n):
        idx = np.where(mask)[0]
        return idx[np.argsort(-s[idx])[:n]]
    n_dog = int(round(0.6 * k))
    queue = np.concatenate([top_idx(typ == 1, n_dog),
                            top_idx(typ == 2, k - n_dog)])
    serious = np.where(health == 3)[0]
    urgent_out = np.array([i for i in serious if i not in set(queue.tolist())])
    displaced = [i for i in queue[np.argsort(s[queue])] if health[i] != 3][:len(urgent_out)]
    return np.array([i for i in queue if i not in set(displaced)]
                    + urgent_out.tolist())


q = production_queue(int(round(0.20 * len(y))))
assert len(q) == 2999

FOOD_RM_PER_WEEK = 20.0
GRANTS = [50, 120, 250]


def scenario(wait_100plus):
    days = np.array([0, 4, 19, 60.5, wait_100plus])[speed]
    need = FOOD_RM_PER_WEEK / 7.0 * days[q] * qty[q]  # RM of food over the wait
    out = {
        "queue_listings": int(len(q)),
        "queue_precision": round(float(y[q].mean()), 4),
        "mean_food_need_rm_per_listing": round(float(need.mean()), 1),
        "median_food_need_rm_per_listing": round(float(np.median(need)), 1),
        "share_queue_adopted_within_30d": round(float((speed[q] <= 2).mean()), 4),
        "grants": {},
    }
    for g in GRANTS:
        stranded = np.maximum(0.0, g - need)
        pooled_stranded_total = max(0.0, g * len(q) - need.sum())
        out["grants"][f"rm{g}"] = {
            "earmarked_stranded_share_of_spend": round(float(stranded.mean() / g), 4),
            "earmarked_listings_grant_exceeds_need_share":
                round(float((need < g).mean()), 4),
            "earmarked_effective_rm_per_rm50": round(float(50 * (1 - stranded.mean() / g)), 1),
            "pooled_stranded_share_of_spend":
                round(float(pooled_stranded_total / (g * len(q))), 4),
            "pooled_food_need_coverage_share":
                round(float(min(1.0, g * len(q) / need.sum())), 4),
        }
    # Monthly RM50 stopping at adoption: pay for each started month,
    # never more than realised need (final month pro-rated by receipt).
    months = np.ceil(np.maximum(days[q], 1) / 30.0)
    paid = np.minimum(months * 50.0, np.maximum(need, 0.0))
    out["monthly_rm50_stops_at_adoption"] = {
        "mean_total_paid_rm_per_listing": round(float(paid.mean()), 1),
        "stranded_share_of_spend": 0.0,
        "note": "receipt-capped, so no stranded remainder by construction; "
                "the cost is donor commitment, not leakage",
    }
    return out


result = {
    "policy": "production queue top20% (60/40 dog/cat + urgent bypass), "
              "food RM20/week/animal x Quantity over realised wait",
    "wait_100plus_floored_100d": scenario(100),
    "sensitivity_wait_100plus_130d": scenario(130),
    "note": "Retrospective OOF simulation. Waits are lower bounds "
            "(100+-day floored), so earmarked stranded shares are upper "
            "bounds. Pooled = donor opts in at checkout to reallocate "
            "any remainder to the next fund-first listing; the named "
            "pet is funded first either way.",
}
(ROOT / "model/pooled_fund_v5.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
