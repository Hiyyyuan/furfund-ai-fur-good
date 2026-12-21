"""Subgroup allocation audit for the v5 lag-risk ranking.

Question: if FurFund funds the top 20% by predicted lag-risk first, which
groups does that queue actually reach, and what would an exposure guardrail
cost? Computed from the same v5 out-of-fold scores as impact_analysis.py
(5 folds, seed 42) against realised AdoptionSpeed. No fabricated numbers.

Reproduce: python3 notebook/allocation_audit.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/allocation_audit_v5.json + printed summary
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
speed = np.array([int(r["AdoptionSpeed"]) for r in rows])
y = (speed >= 3).astype(int)              # lag = 31+ days / not adopted
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(y) == len(s) == 14993
K = int(round(0.20 * len(y)))             # funded-first queue size
top = set(np.argsort(-s)[:K].tolist())


def auc(yy, ss):
    """Tie-aware AUC via average ranks."""
    order = np.argsort(ss, kind="stable")
    ranks = np.empty(len(ss), dtype=float)
    sorted_s = ss[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos, neg = yy.sum(), len(yy) - yy.sum()
    return float((ranks[yy == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def group_stats(keys):
    out = {}
    for k in dict.fromkeys(keys):
        m = np.array([x == k for x in keys])
        idx = np.where(m)[0]
        in_q = np.array([i in top for i in idx])
        out[k] = {
            "n": int(m.sum()),
            "population_share": round(float(m.mean()), 4),
            "actual_lag_rate": round(float(y[m].mean()), 4),
            "mean_prediction": round(float(s[m].mean()), 4),
            "auc": round(auc(y[m], s[m]), 4),
            "queue_share": round(float(in_q.sum() / K), 4),
            "in_queue_rate": round(float(in_q.mean()), 4),
            "queue_precision": round(float(y[idx[in_q]].mean()), 4) if in_q.any() else None,
            "lag_recall": round(float(y[idx[in_q]].sum() / y[m].sum()), 4),
        }
    return out


f = lambda r, c: float(r[c] or 0)  # noqa: E731
groups = {
    "species": group_stats(["dog" if r["Type"] == "1" else "cat" for r in rows]),
    "photo_amt": group_stats(
        ["none" if f(r, "PhotoAmt") == 0 else "1-2" if f(r, "PhotoAmt") <= 2 else "3+"
         for r in rows]),
    "age": group_stats(
        ["<3m" if f(r, "Age") < 3 else "3-11m" if f(r, "Age") < 12
         else "1-3y" if f(r, "Age") < 36 else "3y+" for r in rows]),
    "named": group_stats(["named" if r["Name"].strip() else "unnamed" for r in rows]),
    "health": group_stats(
        [{"1": "healthy", "2": "minor_injury", "3": "serious_injury"}[r["Health"]]
         for r in rows]),
}

typ = np.array([int(r["Type"]) for r in rows])


def policy(idx):
    idx = np.array(idx)
    return {
        "n": int(len(idx)),
        "queue_precision": round(float(y[idx].mean()), 4),
        "truly_lagging_reached": int(y[idx].sum()),
        "lag_recall": round(float(y[idx].sum() / y.sum()), 4),
        "share_of_100plus_day_pets": round(
            float((speed[idx] == 4).sum() / (speed == 4).sum()), 4),
        "dog_slot_share": round(float((typ[idx] == 1).mean()), 4),
        "cat_lag_recall": round(
            float(y[idx[typ[idx] == 2]].sum() / y[typ == 2].sum()), 4),
        "dog_lag_recall": round(
            float(y[idx[typ[idx] == 1]].sum() / y[typ == 1].sum()), 4),
    }


def species_slots(dog_frac):
    idx = []
    for t, frac in [(1, dog_frac), (2, 1 - dog_frac)]:
        pool = np.where(typ == t)[0]
        idx.extend(pool[np.argsort(-s[pool])[:int(round(K * frac))]].tolist())
    return idx


photo = np.array([f(r, "PhotoAmt") for r in rows])
global_idx = list(np.argsort(-s)[:K])
missing_nophoto = [i for i in np.where(photo == 0)[0] if i not in top]
reserve_idx = global_idx[:K - len(missing_nophoto)] + missing_nophoto

policies = {
    "global_top20": policy(global_idx),
    "species_60_40_floor": policy(species_slots(0.60)),
    "species_proportional": policy(species_slots(float((typ == 1).mean()))),
    "species_50_50": policy(species_slots(0.50)),
    "all_no_photo_reserve": policy(reserve_idx),
}

out = {"n": len(y), "queue_size_top20": K, "oof_auc_check": round(auc(y, s), 4),
       "groups": groups, "policies": policies,
       "no_photo_pets_outside_global_queue": int(len(missing_nophoto))}
(ROOT / "model/allocation_audit_v5.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
