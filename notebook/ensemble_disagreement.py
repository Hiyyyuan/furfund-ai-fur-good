"""Ensemble disagreement: a human-review flag, never a demotion.

The v5 score averages four gradient-boosted members (HGB/LGB/XGB/Cat)
plus two linear heads. Their spread on a listing is a free uncertainty
signal. This checks, on out-of-fold scores, whether member disagreement
(SD across the four GBMs) predicts weaker ranking, whether calibration
survives it, and what happens if high-disagreement queue members are
demoted for the next-best listings -- to decide how the product should
use the signal (review flag vs re-ranking).

Reproduce: .venv/bin/python notebook/ensemble_disagreement.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/ensemble_disagreement_v5.json + printed summary
"""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
speed = np.array([int(r["AdoptionSpeed"]) for r in rows])
y = (speed >= 3).astype(int)
typ = np.array([int(r["Type"]) for r in rows])
health = np.array([int(r["Health"]) for r in rows])
d = np.load(ROOT / "model/oof/oof_v5.npz")
s = d["ens"]
sd = np.vstack([d[k] for k in ("hgb", "lgb", "xgb", "cat")]).std(0)
assert len(y) == len(s) == 14993


def production_queue(k):
    def top_idx(mask, n):
        idx = np.where(mask)[0]
        return idx[np.argsort(-s[idx])[:n]]
    n_dog = int(round(0.6 * k))
    queue = np.concatenate([top_idx(typ == 1, n_dog),
                            top_idx(typ == 2, k - n_dog)])
    urgent_out = [i for i in np.where(health == 3)[0]
                  if i not in set(queue.tolist())]
    displaced = [i for i in queue[np.argsort(s[queue])]
                 if health[i] != 3][:len(urgent_out)]
    return np.array([i for i in queue if i not in set(displaced)]
                    + urgent_out)


q = production_queue(int(round(0.20 * len(y))))
assert len(q) == 2999
long_wait = speed == 4

quintiles = []
edges = np.quantile(sd, [0, .2, .4, .6, .8, 1])
for i in range(5):
    m = (sd >= edges[i]) & ((sd <= edges[i + 1]) if i == 4
                            else (sd < edges[i + 1]))
    quintiles.append({
        "sd_range": [round(float(edges[i]), 4), round(float(edges[i + 1]), 4)],
        "n": int(m.sum()),
        "lag_rate": round(float(y[m].mean()), 4),
        "mean_pred": round(float(s[m].mean()), 4),
        "auc": round(float(roc_auc_score(y[m], s[m])), 4),
        "brier": round(float(((s[m] - y[m]) ** 2).mean()), 4),
        "share_100plus": round(float(long_wait[m].mean()), 4),
    })

thr_q80 = float(np.quantile(sd[q], 0.8))
hi_q = q[sd[q] >= thr_q80]
lo_q = q[sd[q] < thr_q80]

# Demotion simulation: swap high-disagreement queue members for the
# highest-scored non-queue listings of the same species.
keep = np.array([i for i in q if i not in set(hi_q.tolist())])
refill = []
for t in (1, 2):
    need = int((typ[hi_q] == t).sum())
    pool = np.array([i for i in range(len(y))
                     if typ[i] == t and i not in set(q.tolist())])
    refill += pool[np.argsort(-s[pool])[:need]].tolist()
q_demoted = np.concatenate([keep, np.array(refill)])

flag_thr = float(np.quantile(sd, 0.9))
flagged = sd >= flag_thr

result = {
    "policy": "production queue top20% (60/40 dog/cat + urgent bypass), "
              "v5 OOF; disagreement = SD across HGB/LGB/XGB/Cat members",
    "ensemble_auc": round(float(roc_auc_score(y, s)), 4),
    "sd_mean": round(float(sd.mean()), 4),
    "sd_median": round(float(np.median(sd)), 4),
    "disagreement_quintiles": quintiles,
    "queue": {
        "precision": round(float(y[q].mean()), 4),
        "sd_mean": round(float(sd[q].mean()), 4),
        "high_disagreement_top_quintile": {
            "sd_threshold": round(thr_q80, 4),
            "n": int(len(hi_q)),
            "precision": round(float(y[hi_q].mean()), 4),
            "share_100plus": round(float(long_wait[hi_q].mean()), 4),
        },
        "rest": {
            "n": int(len(lo_q)),
            "precision": round(float(y[lo_q].mean()), 4),
            "share_100plus": round(float(long_wait[lo_q].mean()), 4),
        },
    },
    "demotion_simulation": {
        "precision_before": round(float(y[q].mean()), 4),
        "precision_after": round(float(y[q_demoted].mean()), 4),
        "capture_100plus_before":
            round(float(long_wait[q].sum() / long_wait.sum()), 4),
        "capture_100plus_after":
            round(float(long_wait[q_demoted].sum() / long_wait.sum()), 4),
        "refill_precision": round(float(y[refill].mean()), 4),
    },
    "review_flag_top_decile": {
        "sd_threshold": round(flag_thr, 4),
        "flagged_per_100_listings": round(float(100 * flagged.mean()), 1),
        "flagged_in_queue": int(np.isin(np.where(flagged)[0], q).sum()),
        "flagged_share_of_queue":
            round(float(flagged[q].mean()), 4),
        "flagged_auc": round(float(roc_auc_score(y[flagged], s[flagged])), 4),
    },
    "note": "Disagreement predicts weaker ranking (quintile AUC falls) "
            "but not miscalibration (lag rate tracks mean prediction). "
            "Demoting high-disagreement queue members hurts precision "
            "and 100+-day capture, so the product uses disagreement "
            "only as a human second-look flag on listing quality, "
            "never to re-rank. Historical OOF associations.",
}

out = ROOT / "model/ensemble_disagreement_v5.json"
out.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
