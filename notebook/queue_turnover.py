"""Queue turnover: fund-first slots recycle as pets get adopted.

The production queue (top 20%, 60/40 dog/cat guardrail + urgent bypass,
v5 OOF) is usually quoted as a fixed 2,999-slot cohort. In operation it
is a flow: queue members adopted by day 7 / 30 / 90 free their slots,
which refill from the highest-scored listings still waiting outside.
This prices that flow -- how many slots recycle, how good the refills
are, and how much of the 100+-day pool a recycling queue ever touches
versus a frozen one -- so shelters can staff a refresh cadence.

AdoptionSpeed bands: 0 same day, 1 = 1-7d, 2 = 8-30d, 3 = 31-90d,
4 = 100+d. "Adopted by day 7" = speed <= 1, by day 30 = speed <= 2,
by day 90 = speed <= 3. Refills at each checkpoint are drawn from
non-queue listings still waiting then (speed above the checkpoint),
ranked by the original score, up to the number of freed slots.
Historical associations on out-of-fold scores; refresh is operating
policy, not a claim that exposure shortens waits.

Reproduce: python3 notebook/queue_turnover.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/queue_turnover_v5.json + printed summary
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
long_wait = speed == 4

result = {
    "policy": "production queue top20% (60/40 dog/cat + urgent bypass), "
              "v5 OOF; freed slots refill at day 7/30/90 from highest-"
              "scored non-queue listings still waiting",
    "queue_size": int(len(q)),
    "frozen_queue_capture_of_100plus":
        round(float(long_wait[q].sum() / long_wait.sum()), 4),
    "checkpoints": {},
    "note": "Historical conditional rates on out-of-fold scores. "
            "Refill quality is measured on realised outcomes of the "
            "refilled listings; no claim that queue exposure itself "
            "shortens waits. Workload per 100 original listings.",
}

ever_in = set(q.tolist())
current = set(q.tolist())
for day, adopted_max in [(7, 1), (30, 2), (90, 3)]:
    freed = [i for i in current if speed[i] <= adopted_max]
    current -= set(freed)
    pool = np.array([i for i in range(len(y))
                     if i not in ever_in and speed[i] > adopted_max])
    ranked = pool[np.argsort(-s[pool])]
    refill = ranked[:len(freed)]
    ever_in |= set(refill.tolist())
    current |= set(refill.tolist())
    result["checkpoints"][f"day{day}"] = {
        "slots_freed": int(len(freed)),
        "slots_freed_share_of_queue": round(len(freed) / len(q), 4),
        "refills": int(len(refill)),
        "refills_per_100_listings": round(100 * len(refill) / len(y), 1),
        "refill_p_wait_100plus":
            round(float(long_wait[refill].mean()), 4) if len(refill) else None,
        "refill_p_lag":
            round(float(y[refill].mean()), 4) if len(refill) else None,
        "cumulative_unique_ever_in_queue": int(len(ever_in)),
        "cumulative_capture_of_100plus":
            round(float(long_wait[list(ever_in)].sum() / long_wait.sum()), 4),
    }

(ROOT / "model/queue_turnover_v5.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
