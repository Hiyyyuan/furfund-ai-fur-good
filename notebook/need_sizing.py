"""Need sizing: what the fund-first queue actually needs money for.

Prices the production top-20% queue (60/40 dog/cat guardrail +
urgent-need bypass, same policy as queue_budget.py) against FurFund's
own donation tiers, using the care-status fields recorded at listing
time (1=yes, 2=no, 3=not sure):

- vaccination + deworming bundle RM120 if either is a confirmed "no"
- neutering RM250 if sterilised is a confirmed "no"
- "not sure" is NOT counted as a confirmed need; an upper bound that
  treats every "not sure" as a need is reported alongside
- food at the RM20/week tier over the realised wait (AdoptionSpeed
  band midpoints 0/4/19/60.5, 100+-day band floored at 100, so a
  lower bound, same convention as shelter_days.py)

Listings can cover litters (Quantity > 1), and food/vet care is per
animal, so totals are reported both per listing and quantity-weighted
(per animal). Retrospective sizing: it prices the burden the queue
carried, it is not a prospective ask -- in production the shelter
confirms the need and the weeks of food, and the target scales with
Quantity (see the shelter form in app/index.html).

Reproduce: python3 notebook/need_sizing.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/need_sizing_v5.json + printed summary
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
qty = np.array([int(r["Quantity"]) for r in rows], dtype=float)
vacc = np.array([int(r["Vaccinated"]) for r in rows])
deworm = np.array([int(r["Dewormed"]) for r in rows])
ster = np.array([int(r["Sterilized"]) for r in rows])
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(rows) == len(s) == 14993

DAYS = np.array([0.0, 4.0, 19.0, 60.5, 100.0])[speed]  # lower bound
FOOD_RM_PER_WEEK = 20.0
VACC_BUNDLE_RM = 120.0
NEUTER_RM = 250.0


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
in_q = np.zeros(len(rows), dtype=bool)
in_q[queue] = True


def summarise(mask):
    vacc_need = (vacc == 2) | (deworm == 2)          # confirmed "no"
    ster_need = ster == 2
    vacc_upper = (vacc != 1) | (deworm != 1)         # incl. "not sure"
    ster_upper = ster != 1
    care = vacc_need * VACC_BUNDLE_RM + ster_need * NEUTER_RM
    care_upper = vacc_upper * VACC_BUNDLE_RM + ster_upper * NEUTER_RM
    food = DAYS / 7.0 * FOOD_RM_PER_WEEK              # per animal
    m = mask
    care_q = float((care[m] * qty[m]).sum())
    food_q = float((food[m] * qty[m]).sum())
    return {
        "listings": int(m.sum()),
        "animals_quantity_weighted": int(qty[m].sum()),
        "animals_per_100_listings": round(100 * float(qty[m].mean()), 1),
        "share_quantity_gt1": round(float((qty[m] > 1).mean()), 4),
        "vacc_deworm_confirmed_need_share": round(float(vacc_need[m].mean()), 4),
        "neutering_confirmed_need_share": round(float(ster_need[m].mean()), 4),
        "neither_confirmed_need_share": round(
            float((~vacc_need[m] & ~ster_need[m]).mean()), 4),
        "any_care_status_unsure_share": round(float(
            ((vacc[m] == 3) | (deworm[m] == 3) | (ster[m] == 3)).mean()), 4),
        "confirmed_care_rm_per_listing": round(float(care[m].mean()), 1),
        "confirmed_care_rm_per_100_listings_qty_weighted": round(
            100 * care_q / int(m.sum())),
        "care_upper_rm_per_100_listings_qty_weighted": round(
            100 * float((care_upper[m] * qty[m]).sum()) / int(m.sum())),
        "food_rm_per_listing_lower_bound": round(float(food[m].mean()), 1),
        "food_rm_per_100_listings_qty_weighted": round(
            100 * food_q / int(m.sum())),
        "food_share_of_care_plus_food_qty_weighted": round(
            food_q / (care_q + food_q), 4),
        "care_plus_food_rm_per_100_listings_qty_weighted": round(
            100 * (care_q + food_q) / int(m.sum())),
        "rm50_gifts_per_100_listings_care_plus_food": round(
            100 * (care_q + food_q) / int(m.sum()) / 50),
    }


result = {
    "n": int(len(rows)),
    "policy": "production top-20% queue: 60/40 dog/cat guardrail + "
              "urgent-need bypass, v5 OOF scores",
    "tiers_rm": {"vaccination_deworming_bundle": VACC_BUNDLE_RM,
                 "neutering": NEUTER_RM, "food_per_week": FOOD_RM_PER_WEEK},
    "note": "Care status 1=yes/2=no/3=not sure at listing time; confirmed "
            "need counts only 'no', upper bound also counts 'not sure'. "
            "Food prices the realised wait (band midpoints, 100+ floored "
            "at 100) so it is a lower bound. Quantity-weighted totals "
            "price litters per animal. Retrospective burden sizing, not "
            "a prospective fundraising ask.",
    "production_queue": summarise(in_q),
    "queue_dogs": summarise(in_q & (typ == 1)),
    "queue_cats": summarise(in_q & (typ == 2)),
    "non_queue": summarise(~in_q),
    "all_listings": summarise(np.ones(len(rows), dtype=bool)),
}
(ROOT / "model/need_sizing_v5.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
