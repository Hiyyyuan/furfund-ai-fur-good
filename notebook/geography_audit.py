"""Geography allocation audit: is the fund-first queue a Klang Valley queue?

Listings are heavily concentrated (Selangor + Kuala Lumpur = 83.8% of
the cohort), so the production queue (top-20%, 60/40 dog/cat guardrail
+ urgent bypass, v5 OOF scores) was audited by state/region:

- listing share vs queue share, lag rate vs mean prediction
  (calibration), lagging-pet coverage and queue precision per region
- a state-proportional quota counterfactual (slots allocated by each
  state's listing share, within species, urgent bypass on top) priced
  against the production queue

Finding: the queue is already *less* Klang-Valley-concentrated than
the listings, because lag rates are higher elsewhere; a proportional
quota would push slots back into the Klang Valley and cost precision.
The product consequence is a donor-side state filter (fund near home)
that does not distort the ranking, plus monitoring of the tiny,
under-predicted East Malaysia slice. Small states (n<100) are pooled
into regions; per-state numbers are in the JSON with their n.

Reproduce: python3 notebook/geography_audit.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv, data/StateLabels.csv
Outputs: model/geography_audit_v5.json + printed summary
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
state = np.array([int(r["State"]) for r in rows])
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(rows) == len(s) == 14993
y = (speed >= 3).astype(int)
names = {int(r["StateID"]): r["StateName"]
         for r in csv.DictReader(open(ROOT / "data/StateLabels.csv"))}

REGIONS = {
    "Klang Valley (Kuala Lumpur + Selangor)": [41401, 41326],
    "North (Pulau Pinang, Kedah, Perlis)": [41327, 41325, 41380],
    "Perak": [41330],
    "South (Johor, Melaka, Negeri Sembilan)": [41336, 41324, 41332],
    "East coast (Pahang, Terengganu, Kelantan)": [41335, 41361, 41367],
    "East Malaysia (Sabah, Sarawak, Labuan)": [41345, 41342, 41415],
}


def finish(queue):
    """Apply the urgent-need bypass on top of a candidate queue."""
    queue = np.array(queue)
    serious_out = [i for i in np.where(health == 3)[0]
                   if i not in set(queue.tolist())]
    displaced = [i for i in queue[np.argsort(s[queue])]
                 if health[i] != 3][:len(serious_out)]
    return np.array([i for i in queue if i not in set(displaced)]
                    + serious_out)


def top_idx(mask, k):
    idx = np.where(mask)[0]
    return idx[np.argsort(-s[idx])[:k]]


k = int(round(0.20 * len(rows)))  # 2999
queue = finish(np.concatenate([top_idx(typ == 1, int(round(0.6 * k))),
                               top_idx(typ == 2, k - int(round(0.6 * k)))]))
assert len(queue) == 2999
in_q = np.zeros(len(rows), bool)
in_q[queue] = True


def queue_stats(q):
    return {
        "precision": round(float(y[q].mean()), 4),
        "truly_lagging": int(y[q].sum()),
        "capture_100plus": round(float((speed[q] == 4).sum()
                                       / (speed == 4).sum()), 4),
        "klang_valley_share": round(float(
            np.isin(state[q], REGIONS["Klang Valley (Kuala Lumpur + Selangor)"]).mean()), 4),
    }


def slice_stats(mask):
    q = mask & in_q
    return {
        "listings": int(mask.sum()),
        "listing_share": round(float(mask.mean()), 4),
        "lag_rate": round(float(y[mask].mean()), 4),
        "mean_prediction": round(float(s[mask].mean()), 4),
        "queue_slots": int(q.sum()),
        "queue_share": round(float(q.sum() / len(queue)), 4),
        "lagging_coverage": round(float(q[y == 1].sum()
                                        / max(y[mask].sum(), 1)), 4)
        if y[mask].sum() else None,
        "queue_precision": round(float(y[q].mean()), 4) if q.sum() else None,
    }


regions = {name: slice_stats(np.isin(state, codes))
           for name, codes in REGIONS.items()}
states = {names[c]: slice_stats(state == c)
          for c in sorted(set(state.tolist()),
                          key=lambda c: -(state == c).sum())}

# State-proportional quota, within species (largest-remainder rounding)
quota = []
for t, kt in ((1, int(round(0.6 * k))), (2, k - int(round(0.6 * k)))):
    codes, counts = np.unique(state[typ == t], return_counts=True)
    raw = kt * counts / (typ == t).sum()
    alloc = np.floor(raw).astype(int)
    alloc[np.argsort(-(raw - alloc))[:kt - alloc.sum()]] += 1
    for c, a in zip(codes, alloc):
        quota.extend(top_idx((state == c) & (typ == t), int(a)).tolist())
quota_q = finish(quota)

out = {
    "policy": "production top-20% queue: 60/40 dog/cat guardrail + "
              "urgent-need bypass, v5 OOF scores",
    "note": "States with n<100 are pooled into regions in the writeup; "
            "per-state figures here carry their listing count. "
            "East Malaysia n=38: calibration gap is indicative only.",
    "production_queue": queue_stats(queue),
    "state_proportional_quota_queue": queue_stats(quota_q),
    "regions": regions,
    "states": states,
}
(ROOT / "model/geography_audit_v5.json").write_text(
    json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
