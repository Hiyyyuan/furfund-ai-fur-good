"""Operating workload: how much human review does FurFund actually create?

Every policy adopted so far creates a human task somewhere: checklist
fixes, urgent-bypass verification, model-disagreement review, the day-30
second look, queue backfill. This counts those tasks per 100 listings
entering the system on the production queue (top 20%, 60/40 dog/cat +
urgent bypass, v5 OOF), so the cost story includes staff time, not just
hosting. Task counts are measured on historical listings; minutes per
task are labelled planning assumptions, with a sensitivity range, not
measured times. A listing can generate several tasks; overlaps are
reported so the total is not double-read as unique pets.

Reproduce: python3 notebook/ops_workload.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/ops_workload_v5.json + printed summary
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
speed = np.array([int(r["AdoptionSpeed"]) for r in rows])
y = (speed >= 3).astype(int)
oof = np.load(ROOT / "model/oof/oof_v5.npz")
s = oof["ens"]
typ = np.array([int(r["Type"]) for r in rows])
health = np.array([int(r["Health"]) for r in rows])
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
in_q = np.zeros(len(y), bool)
in_q[q] = True
per100 = 100.0 / len(y)

# Checklist gaps (same 4 items as the shelter form): photo, 100+ char
# description, a name, known vacc/deworm/ster status.
photo = np.array([int(float(r["PhotoAmt"])) for r in rows])
desc_len = np.array([len((r["Description"] or "").strip()) for r in rows])
named = np.array([bool((r["Name"] or "").strip()) for r in rows])
care_known = np.array([all(int(float(r[c])) != 3 for c in
                           ("Vaccinated", "Dewormed", "Sterilized"))
                       for r in rows])
checklist = ((photo >= 1).astype(int) + (desc_len >= 100).astype(int)
             + named.astype(int) + care_known.astype(int))
gap = checklist < 4

# Model disagreement: SD across the four GBM members, top decile flagged.
sd = np.std(np.vstack([oof[k] for k in ("hgb", "lgb", "xgb", "cat")]), axis=0)
flag = sd >= np.quantile(sd, 0.90)

# Day-30 second look: non-queue listings still waiting at day 30
# (AdoptionSpeed >= 3 means 31+ days), top quartile by score promoted.
waiting30 = (~in_q) & (speed >= 3)
promote_n = int(round(0.25 * waiting30.sum()))
promoted = np.zeros(len(y), bool)
w_idx = np.where(waiting30)[0]
promoted[w_idx[np.argsort(-s[w_idx])[:promote_n]]] = True

# Queue backfill by day 30: queue slots freed (adopted within 30 days,
# AdoptionSpeed <= 2) refilled from highest-score still-waiting non-queue.
freed = int((speed[q] <= 2).sum())

tasks = {
    "checklist_gap_fix_all_listings": int(gap.sum()),
    "checklist_gap_fix_in_queue": int((gap & in_q).sum()),
    "urgent_bypass_verification": int((health == 3).sum()),
    "disagreement_review_top_decile": int(flag.sum()),
    "disagreement_review_in_queue": int((flag & in_q).sum()),
    "day30_second_look_promotions": int(promoted.sum()),
    "queue_backfill_by_day30": freed,
}
# Human-review tasks FurFund staff/shelter actually touches (checklist
# fixes are rescuer-side nudges, counted separately below).
review_tasks = (tasks["urgent_bypass_verification"]
                + tasks["disagreement_review_in_queue"]
                + tasks["day30_second_look_promotions"]
                + tasks["queue_backfill_by_day30"])
touched = np.zeros(len(y), bool)
touched |= (health == 3) | (flag & in_q) | promoted
# Backfill pets are drawn from still-waiting non-queue; approximate the
# touched set with the top-`freed` of those not already promoted.
rest = np.where(waiting30 & ~promoted)[0]
backfill_idx = rest[np.argsort(-s[rest])[:freed]]
touched[backfill_idx] = True

# Planning assumptions (minutes per task), labelled, with range.
MINUTES = {"urgent_bypass_verification": (10, 5, 20),
           "disagreement_review_in_queue": (10, 5, 15),
           "day30_second_look_promotions": (5, 3, 10),
           "queue_backfill_by_day30": (3, 2, 5)}
hours = {}
for label, pos in (("low", 1), ("base", 0), ("high", 2)):
    mins = sum(tasks[k] * v[pos] for k, v in MINUTES.items())
    hours[label] = round(mins * per100 / 60.0, 2)

result = {
    "policy": "production queue top20% (60/40 dog/cat + urgent bypass), v5 OOF",
    "queue_precision": round(float(y[q].mean()), 4),
    "tasks_total_in_cohort": tasks,
    "tasks_per_100_listings": {k: round(v * per100, 2)
                               for k, v in tasks.items()},
    "human_review_tasks_per_100_listings": round(review_tasks * per100, 2),
    "unique_listings_touched_by_review_per_100": round(
        float(touched.sum()) * per100, 2),
    "share_listings_needing_no_review": round(1 - float(touched.mean()), 4),
    "review_hours_per_100_listings_assumed_minutes": hours,
    "minutes_per_task_assumptions_base_low_high": MINUTES,
    "review_everything_comparison_hours_per_100_at_10min": round(100 * 10 / 60, 2),
    "note": "Task counts measured on 14,993 historical listings; minutes "
            "per task are planning assumptions (base/low/high), not timed "
            "observations. Checklist fixes are rescuer-side nudges shown "
            "in the form, excluded from staff review hours. Backfill "
            "count = queue slots freed by day 30; weekly refresh batches "
            "them. Day-30 promotions use realised waits, so in production "
            "the same count is listings still listed at day 30.",
}
(ROOT / "model/ops_workload_v5.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
