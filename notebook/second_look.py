"""Day-30 second look: the queue is a first pass, not a verdict.

The production queue (top 20%, 60/40 dog/cat guardrail + urgent bypass,
v5 OOF) captures 44.0% of pets that wait 100+ days -- which means 56.0%
of the longest waits start outside it. A listing-day score cannot see
the one signal that arrives for free: still being there. This prices a
scheduled re-review of non-queue listings that are still waiting at
day 30 (AdoptionSpeed >= 3), and how much of the missed long-wait pool
promoting the highest-scored fraction of them recovers.

AdoptionSpeed bands: 0 same day, 1 = 1-7d, 2 = 8-30d, 3 = 31-90d,
4 = 100+d. "Still waiting at day 7" = speed >= 2; "at day 30" =
speed >= 3. Conditional rates are historical associations on the same
out-of-fold scores; promotion is an operating policy, and no claim is
made that promotion itself shortens a wait.

Reproduce: python3 notebook/second_look.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/second_look_v5.json + printed summary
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
inq = np.zeros(len(y), bool)
inq[q] = True
long_wait = speed == 4


def conditional(mask, still):
    m = mask & still
    return {
        "n": int(m.sum()),
        "share_of_group": round(float(m.sum() / mask.sum()), 4),
        "p_wait_100plus_given_still_waiting":
            round(float(long_wait[m].mean()), 4) if m.sum() else None,
    }


result = {
    "policy": "production queue top20% (60/40 dog/cat + urgent bypass), "
              "v5 OOF; day-30 second look promotes highest-scored "
              "non-queue listings still waiting at day 30",
    "queue_capture_of_100plus": round(float(long_wait[q].sum() / long_wait.sum()), 4),
    "missed_100plus_outside_queue_share":
        round(float(long_wait[~inq].sum() / long_wait.sum()), 4),
    "still_waiting": {
        "day7_all": conditional(np.ones(len(y), bool), speed >= 2),
        "day30_queue": conditional(inq, speed >= 3),
        "day30_non_queue": conditional(~inq, speed >= 3),
    },
    "day30_non_queue_by_score_band": {},
    "promotion_tiers": {},
    "note": "Historical conditional rates on out-of-fold scores. The "
            "second look is scheduled re-review (refresh listing, "
            "monthly food tier, story push), not a claim that "
            "promotion shortens waits. Workload is stated per 100 "
            "original listings so shelters can staff it.",
}

still30 = np.where((~inq) & (speed >= 3))[0]
for lo, hi, label in [(0, .35, "<35%"), (.35, .5, "35-50%"),
                      (.5, .65, "50-65%"), (.65, 1.01, "65%+")]:
    m = still30[(s[still30] >= lo) & (s[still30] < hi)]
    result["day30_non_queue_by_score_band"][label] = {
        "n": int(len(m)),
        "p_wait_100plus": round(float(long_wait[m].mean()), 4) if len(m) else None,
    }

ranked = still30[np.argsort(-s[still30])]
missed = int(long_wait[still30].sum())
for frac in (0.10, 0.25, 0.50, 1.00):
    sel = ranked[:int(round(frac * len(ranked)))]
    result["promotion_tiers"][f"top_{int(frac * 100)}pct_of_still_waiting"] = {
        "promoted": int(len(sel)),
        "promoted_per_100_listings": round(float(100 * len(sel) / len(y)), 1),
        "p_wait_100plus_precision": round(float(long_wait[sel].mean()), 4),
        "capture_of_missed_100plus":
            round(float(long_wait[sel].sum() / missed), 4),
    }

(ROOT / "model/second_look_v5.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
