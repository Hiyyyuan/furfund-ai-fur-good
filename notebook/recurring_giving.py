"""Recurring-giving scale bridge: food is a monthly bill, so price it monthly.

Need sizing (need_sizing.py) showed the production queue's bill is mostly
food over the wait, not one-off vet care. This script converts that burden
into the donor base required to sustain it, so the product's monthly-giving
tiers are sized against a real number instead of a hope:

- monthly food burn per 100 queue listings (animals quantity-weighted,
  RM20/week tier, 52/12 weeks per month) and for the full 2,999-listing queue
- monthly donors needed at RM20/50/120 tiers, gross and net of Stripe MY
  fees (3% + RM1, COST.md [S4]), with and without Stripe Billing (+0.7%)
- one-off donors needed for the confirmed-care bill per 100 listings
- what the COST.md base scenario (0.5% of 1,000 MAU giving RM50) actually
  covers, and the MAU required at each conversion scenario to cover the
  monthly food burn of 100 queue listings
- donor lifetime value under explicit lifetime assumptions [A]

All queue figures use the production policy (top-20%, 60/40 dog/cat
guardrail + urgent bypass) on v5 OOF scores, same as need_sizing.py.
Retrospective burden pricing, lower bound (100+-day waits floored at 100).

Reproduce: python3 notebook/recurring_giving.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv, model/need_sizing_v5.json
Outputs: model/recurring_giving_v5.json + printed summary
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
speed = np.array([int(r["AdoptionSpeed"]) for r in rows])
typ = np.array([int(r["Type"]) for r in rows])
health = np.array([int(r["Health"]) for r in rows])
qty = np.array([int(r["Quantity"]) for r in rows], dtype=float)
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(rows) == len(s) == 14993
need = json.loads((ROOT / "model/need_sizing_v5.json").read_text())
care_per_100 = need["production_queue"][
    "confirmed_care_rm_per_100_listings_qty_weighted"]

DAYS = np.array([0.0, 4.0, 19.0, 60.5, 100.0])[speed]  # lower bound
FOOD_RM_PER_WEEK = 20.0
WEEKS_PER_MONTH = 52 / 12


def top_idx(mask, k):
    idx = np.where(mask)[0]
    return idx[np.argsort(-s[idx])[:k]]


k = int(round(0.20 * len(rows)))
queue = np.concatenate([top_idx(typ == 1, int(round(0.6 * k))),
                        top_idx(typ == 2, k - int(round(0.6 * k)))])
serious_out = [i for i in np.where(health == 3)[0]
               if i not in set(queue.tolist())]
displaced = [i for i in queue[np.argsort(s[queue])]
             if health[i] != 3][:len(serious_out)]
queue = np.array([i for i in queue if i not in set(displaced)] + serious_out)
assert len(queue) == 2999

animals = float(qty[queue].sum())
animals_per_100 = 100 * animals / len(queue)
animal_days = float((DAYS[queue] * qty[queue]).sum())
mean_wait_per_animal = animal_days / animals
food_month_per_animal = FOOD_RM_PER_WEEK * WEEKS_PER_MONTH
burn_100 = animals_per_100 * food_month_per_animal
burn_queue = animals * food_month_per_animal


def net(gift, billing=False):
    """Stripe MY domestic: 3% + RM1; Billing adds 0.7% (COST.md [S4])."""
    return gift - (0.03 * gift + 1.0) - (0.007 * gift if billing else 0.0)


tiers = {}
for gift in (20, 50, 120):
    tiers[f"rm{gift}_monthly"] = {
        "net_per_donor_rm": round(net(gift), 2),
        "net_per_donor_with_billing_rm": round(net(gift, billing=True), 2),
        "donors_to_cover_food_100_listings": math.ceil(burn_100 / net(gift)),
        "donors_with_billing": math.ceil(burn_100 / net(gift, billing=True)),
        "donors_to_cover_full_queue_food": math.ceil(burn_queue / net(gift)),
    }

# COST.md scenarios: conversion of MAU donating RM50 [A]
scenarios = {}
for name, conv in (("low_0.2pct", 0.002), ("base_0.5pct", 0.005),
                   ("high_1.6pct", 0.016)):
    donors_needed = tiers["rm50_monthly"]["donors_to_cover_food_100_listings"]
    scenarios[name] = {
        "conversion": conv,
        "net_per_1000_mau_rm": round(1000 * conv * net(50), 2),
        "mau_to_cover_food_100_listings": math.ceil(donors_needed / conv),
    }

base_net_1000 = scenarios["base_0.5pct"]["net_per_1000_mau_rm"]
out = {
    "policy": "production top-20% queue: 60/40 dog/cat guardrail + "
              "urgent-need bypass, v5 OOF scores",
    "note": "Food burn assumes every queue animal is waiting at once at the "
            "RM20/week tier -- a run-rate, not a forecast. Waits floored at "
            "100 days, so durations are lower bounds. Fees: Stripe MY "
            "3% + RM1, Billing +0.7% (COST.md). Conversion and donor "
            "lifetime are labelled assumptions, not measured FurFund data.",
    "queue": {
        "listings": int(len(queue)),
        "animals_quantity_weighted": int(animals),
        "animals_per_100_listings": round(animals_per_100, 1),
        "mean_wait_days_per_animal_lower_bound": round(mean_wait_per_animal, 1),
        "food_rm_per_animal_month": round(food_month_per_animal, 2),
        "food_burn_rm_per_month_per_100_listings": round(burn_100),
        "food_burn_rm_per_month_full_queue": round(burn_queue),
    },
    "monthly_tiers": tiers,
    "one_off_care_per_100_listings": {
        "confirmed_care_rm": care_per_100,
        "rm50_gifts_net_of_fees": math.ceil(care_per_100 / net(50)),
    },
    "mau_scenarios_rm50_monthly": scenarios,
    "base_scenario_coverage": {
        "net_rm_per_1000_mau_month": base_net_1000,
        "share_of_food_burn_100_listings": round(base_net_1000 / burn_100, 4),
        "animals_food_covered_per_month": round(
            base_net_1000 / food_month_per_animal, 2),
    },
    "donor_lifetime_value_rm50_monthly_assumption": {
        f"{m}_months_net_rm": round(m * net(50), 2) for m in (6, 12, 24)
    },
}
(ROOT / "model/recurring_giving_v5.json").write_text(
    json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
