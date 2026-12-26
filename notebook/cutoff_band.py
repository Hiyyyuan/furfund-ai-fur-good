"""The cutoff is soft: near-ties at the queue edge are interchangeable.

The production queue (top 20%, 60/40 dog/cat guardrail, v5 OOF) draws a
hard line at a species-specific score. This prices how sharp that line
really is: listings just inside vs just outside the cutoff, within a
score band, have near-identical historical lag rates -- so inside the
band, donor choice, shelter need, or time already waiting can break
ties (a rotation pool) at no measured precision cost, instead of the
model pretending a 0.001 score gap is a verdict.

Cutoffs are the pre-bypass species rankings (the urgent-need bypass
then swaps a handful of slots; see urgent_lane.py). Wait is the
AdoptionSpeed band midpoint with 100+ days counted at its 100-day
floor, a conservative lower bound. Rates are historical associations
on out-of-fold scores; rotation is an operating policy, and no claim
is made that rotating a pet in shortens its wait.

Reproduce: python3 notebook/cutoff_band.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/cutoff_band_v5.json + printed summary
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
assert len(y) == len(s) == 14993
wait = np.array([0, 4, 19, 60.5, 100.0])[speed]
long_wait = speed == 4

k = int(round(0.20 * len(y)))
n_dog = int(round(0.6 * k))
species = {}
for t, name, n in [(1, "dog", n_dog), (2, "cat", k - n_dog)]:
    idx = np.where(typ == t)[0]
    ranked = idx[np.argsort(-s[idx])]
    species[name] = (ranked, n, float(s[ranked[n - 1]]))


def stats(idx):
    return {
        "n": int(len(idx)),
        "lag_rate": round(float(y[idx].mean()), 4),
        "wait_100plus_rate": round(float(long_wait[idx].mean()), 4),
        "mean_wait_days_lower_bound": round(float(wait[idx].mean()), 1),
    }


result = {
    "policy": "production queue top20% (60/40 dog/cat, pre-bypass "
              "species cutoffs), v5 OOF; soft-edge rotation pool "
              "within +/-0.02 of the species cutoff",
    "queue_size": k,
    "cutoffs": {name: round(cut, 4) for name, (_, _, cut) in species.items()},
    "bands": {},
    "swap_bottom_of_queue_with_next_outside": {},
    "note": "Just-inside vs just-outside rates are historical "
            "associations on out-of-fold scores. Within the band the "
            "score does not separate outcomes, so tie-breaking by "
            "donor choice, shelter need, or days already waiting "
            "costs no measured precision; the hard line only matters "
            "well above the band. No claim that rotation shortens a "
            "wait.",
}

for band in (0.01, 0.02, 0.03, 0.05):
    inside_all, outside_all, per_species = [], [], {}
    for name, (ranked, n, cut) in species.items():
        inside = ranked[:n][s[ranked[:n]] < cut + band]
        outside = ranked[n:][s[ranked[n:]] >= cut - band]
        inside_all.append(inside)
        outside_all.append(outside)
        per_species[name] = {"just_inside": stats(inside),
                             "just_outside": stats(outside)}
    inside_all = np.concatenate(inside_all)
    outside_all = np.concatenate(outside_all)
    result["bands"][f"+/-{band:.2f}"] = {
        "pool_size": int(len(inside_all) + len(outside_all)),
        "pool_vs_queue_size": round(
            float((len(inside_all) + len(outside_all)) / k), 4),
        "just_inside": stats(inside_all),
        "just_outside": stats(outside_all),
        "by_species": per_species,
    }

for frac in (0.05, 0.10, 0.20):
    lag_before = lag_after = long_before = long_after = swapped = 0
    for ranked, n, _ in species.values():
        m = int(round(frac * n))
        bottom, nxt = ranked[n - m:n], ranked[n:n + m]
        swapped += m
        lag_before += int(y[bottom].sum())
        lag_after += int(y[nxt].sum())
        long_before += int(long_wait[bottom].sum())
        long_after += int(long_wait[nxt].sum())
    result["swap_bottom_of_queue_with_next_outside"][f"bottom_{int(frac*100)}pct"] = {
        "slots_swapped": swapped,
        "true_lag_in_slots_before": lag_before,
        "true_lag_in_slots_after": lag_after,
        "wait_100plus_in_slots_before": long_before,
        "wait_100plus_in_slots_after": long_after,
    }

(ROOT / "model/cutoff_band_v5.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
