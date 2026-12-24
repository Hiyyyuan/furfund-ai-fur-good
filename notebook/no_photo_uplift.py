"""Price the no-photo uplift the writeup promised.

v5 under-predicts no-photo pets (mean OOF prediction 0.712 vs 72.4%
actually lagging, n=341). The writeup said production would add a
no-photo uplift; this script simulates it on the production queue
(top-20%, 60/40 guardrail + urgent bypass, same OOF scores):

- principled delta = the calibration gap itself (+0.0128), not tuned
  on queue outcomes
- sensitivity at +0.005/+0.01/+0.02/+0.03/+0.05 for context

Finding: the uplift is calibration-correct but queue impact is
negligible (+1 truly-lagging pet per 2,999 at the principled delta),
because 216 of 341 no-photo pets already reach the queue. The
listing-checklist photo prompt is the intervention that matters;
the uplift is kept as a calibration correction, not a ranking lever.
Note the delta is estimated on the same OOF scores it is applied to,
so even the +1 should be read as "no material change", not a gain.

Reproduce: python3 notebook/no_photo_uplift.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/no_photo_uplift_v5.json + printed summary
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
no_photo = np.array([float(r["PhotoAmt"]) == 0 for r in rows])
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(rows) == len(s) == 14993
y = (speed >= 3).astype(int)


def queue(scores):
    k = int(round(0.20 * len(rows)))

    def top(mask, n):
        idx = np.where(mask)[0]
        return idx[np.argsort(-scores[idx])[:n]]

    q = np.concatenate([top(typ == 1, int(round(0.6 * k))),
                        top(typ == 2, k - int(round(0.6 * k)))])
    serious_out = [i for i in np.where(health == 3)[0]
                   if i not in set(q.tolist())]
    displaced = [i for i in q[np.argsort(scores[q])]
                 if health[i] != 3][:len(serious_out)]
    return np.array([i for i in q if i not in set(displaced)]
                    + serious_out)


def stats(q):
    return {
        "precision": round(float(y[q].mean()), 4),
        "truly_lagging": int(y[q].sum()),
        "capture_100plus": round(float((speed[q] == 4).sum()
                                       / (speed == 4).sum()), 4),
        "no_photo_in_queue": int(no_photo[q].sum()),
    }


gap = float(y[no_photo].mean() - s[no_photo].mean())
base_q = queue(s)
out = {
    "no_photo_listings": int(no_photo.sum()),
    "no_photo_lag_rate": round(float(y[no_photo].mean()), 4),
    "no_photo_mean_prediction": round(float(s[no_photo].mean()), 4),
    "calibration_gap_principled_delta": round(gap, 4),
    "note": "Delta estimated on the same OOF scores it is applied to; "
            "read queue changes as no-material-change, not a gain.",
    "production_queue_no_uplift": stats(base_q),
    "uplift_sensitivity": {},
}
for delta in (0.005, 0.01, gap, 0.02, 0.03, 0.05):
    s2 = s.copy()
    s2[no_photo] = np.minimum(s2[no_photo] + delta, 0.999)
    q = queue(s2)
    entry = stats(q)
    entry["slots_changed_vs_no_uplift"] = len(set(q.tolist())
                                              - set(base_q.tolist()))
    out["uplift_sensitivity"][f"+{delta:.4f}"] = entry

(ROOT / "model/no_photo_uplift_v5.json").write_text(
    json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
