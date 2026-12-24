"""Production-drift stress test: how fast does the queue decay if scores get noisier?

The v5 OOF AUC (0.7458) is measured on the historical cohort. In
production the ranking will face drift — different listing mix, photo
quality, rescuer behaviour — which shows up as rank noise in the score.
This prices that decay before it happens:

- Add Gaussian noise of sigma in {0, .05, .10, .15, .20, .30} to the v5
  OOF scores (score SD is ~0.19, so sigma=.10 is already large), rebuild
  the production queue (top-20%, 60/40 dog/cat guardrail + urgent bypass)
  from the noisy scores, 200 repetitions per sigma, fixed seed.
- Report noisy AUC, queue precision, 100+-day capture and overlap with
  the clean queue, each as mean +/- SD across repetitions.
- Also verify the analytic point: any strictly monotone transform of the
  score (e.g. systematic miscalibration / shrinkage toward the mean)
  leaves the queue byte-identical — only rank noise can hurt triage, so
  production monitoring should watch ranking quality, not calibration
  drift alone.

Reproduce: python3 notebook/robustness_stress.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/robustness_v5.json + printed summary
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
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(rows) == len(s) == 14993
y = (speed >= 3).astype(int)
K = int(round(0.20 * len(rows)))  # 2999
REPS = 200


def auc(scores):
    r = np.empty(len(scores))
    r[np.argsort(scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return float((r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2)
                 / (y.sum() * (len(y) - y.sum())))


def build_queue(scores):
    parts = []
    for t, kt in ((1, int(round(0.6 * K))), (2, K - int(round(0.6 * K)))):
        idx = np.where(typ == t)[0]
        parts.append(idx[np.argsort(-scores[idx])[:kt]])
    queue = np.concatenate(parts)
    in_q = set(queue.tolist())
    serious_out = [i for i in np.where(health == 3)[0] if i not in in_q]
    displaced = [i for i in queue[np.argsort(scores[queue])]
                 if health[i] != 3][:len(serious_out)]
    return np.array([i for i in queue if i not in set(displaced)]
                    + serious_out)


clean_q = build_queue(s)
assert len(clean_q) == K
clean_set = set(clean_q.tolist())


def stats(q):
    return (float(y[q].mean()),
            float((speed[q] == 4).sum() / (speed == 4).sum()),
            len(set(q.tolist()) & clean_set) / K)


# Monotone-transform invariance check (shrinkage + shift + power)
for name, t in [("shrink_to_mean_50pct", 0.5 * s + 0.5 * s.mean()),
                ("shift_plus_0.1", s + 0.1),
                ("power_2", s ** 2)]:
    assert set(build_queue(t).tolist()) == clean_set, name

rng = np.random.default_rng(42)
out = {"n": len(rows), "queue_n": K, "reps_per_sigma": REPS,
       "score_sd": round(float(s.std()), 4),
       "clean": {"auc": round(auc(s), 4),
                 "queue_precision": round(stats(clean_q)[0], 4),
                 "capture_100plus": round(stats(clean_q)[1], 4)},
       "monotone_transforms_leave_queue_identical": True,
       "noise": {}}
for sigma in (0.05, 0.10, 0.15, 0.20, 0.30):
    aucs, precs, caps, overs = [], [], [], []
    for _ in range(REPS):
        noisy = s + rng.normal(0, sigma, len(s))
        p, c, o = stats(build_queue(noisy))
        aucs.append(auc(noisy)); precs.append(p); caps.append(c); overs.append(o)
    out["noise"][f"sigma_{sigma:.2f}"] = {
        k: {"mean": round(float(np.mean(v)), 4),
            "sd": round(float(np.std(v)), 4)}
        for k, v in [("auc", aucs), ("queue_precision", precs),
                     ("capture_100plus", caps), ("overlap_with_clean", overs)]}

(ROOT / "model/robustness_v5.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
