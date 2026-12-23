"""Listing-quality checklist: what shelters can fix before fundraising.

Triage finds pets likely to wait; some of that wait is associated with
listing fields the rescuer controls on day one (photos, description,
name, care-status completeness). This measures lag rate (AdoptionSpeed
>=3) by each factor, directly standardised over species x age-band so
older-pet mix does not drive the comparison, plus a 0-4 checklist score
and how often production-queue pets fail each item. Associations only:
standardisation removes species/age mix, not all confounding, so the
checklist is a prompt to fix presentation, not a causal promise.

Reproduce: python3 notebook/listing_quality.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/listing_quality_v5.json + printed summary
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
lag = np.array([int(r["AdoptionSpeed"]) >= 3 for r in rows], dtype=float)
typ = np.array([int(r["Type"]) for r in rows])
age = np.array([float(r["Age"]) for r in rows])
health = np.array([int(r["Health"]) for r in rows])
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(rows) == len(s) == 14993

# Standardisation strata: species x age band, weights = cohort share.
age_band = np.digitize(age, [3, 12])          # <3mo, 3-11mo, 12mo+
strata = (typ - 1) * 3 + age_band
weights = np.array([(strata == k).mean() for k in range(6)])


def summarise(mask):
    std = 0.0
    for k in range(6):
        m = mask & (strata == k)
        if m.sum() >= 20:
            std += weights[k] * lag[m].mean()
        elif mask.sum():                       # sparse stratum: pooled rate
            std += weights[k] * lag[mask].mean()
    return {"n": int(mask.sum()),
            "share": round(float(mask.mean()), 4),
            "lag_rate": round(float(lag[mask].mean()), 4) if mask.any() else None,
            "lag_rate_std_species_age": round(float(std), 4)}


photo = np.array([int(float(r["PhotoAmt"])) for r in rows])
desc_len = np.array([0 if (r["Description"] or "").strip().lower() in ("", "nan", "none")
                     else len(r["Description"].strip()) for r in rows])
has_name = np.array([bool((r["Name"] or "").strip()) for r in rows])
care_known = np.array([
    all(int(float(r[c])) in (1, 2) for c in ("Vaccinated", "Dewormed",
                                       "Sterilized")) for r in rows])
video = np.array([int(float(r["VideoAmt"])) for r in rows])

factors = {
    "photos_0": photo == 0, "photos_1": photo == 1,
    "photos_2": photo == 2, "photos_3plus": photo >= 3,
    "desc_0_chars": desc_len == 0, "desc_1_99": (desc_len > 0) & (desc_len < 100),
    "desc_100_299": (desc_len >= 100) & (desc_len < 300),
    "desc_300plus": desc_len >= 300,
    "name_missing": ~has_name, "name_present": has_name,
    "care_status_any_unsure": ~care_known, "care_status_all_known": care_known,
    "video_none": video == 0, "video_1plus": video >= 1,
}
result = {"n": len(rows), "base_lag_rate": round(float(lag.mean()), 4),
          "note": "lag=AdoptionSpeed>=3; std=direct standardisation over "
                  "species x age band (<3,3-11,12+ months); association, "
                  "not causal effect",
          "factors": {k: summarise(m) for k, m in factors.items()}}

# Checklist (all fixable at listing time): >=1 photo, description
# >=100 chars, name present, vaccination/deworming/sterilisation known.
checks = {"photo_at_least_1": photo >= 1, "desc_100plus": desc_len >= 100,
          "name_present": has_name, "care_status_all_known": care_known}
score = sum(m.astype(int) for m in checks.values())
result["checklist"] = {
    "items": list(checks),
    "by_score": {str(k): summarise(score == k) for k in range(5)},
    "score_0_1": summarise(score <= 1), "score_4": summarise(score == 4),
}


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
queue = np.array([i for i in queue if i not in set(displaced)]
                 + serious_out)
in_q = np.zeros(len(rows), dtype=bool)
in_q[queue] = True
result["production_queue"] = {
    "size": int(len(queue)),
    "fail_share": {name: round(float((~m[in_q]).mean()), 4)
                   for name, m in checks.items()},
    "fail_share_all_listings": {name: round(float((~m).mean()), 4)
                                for name, m in checks.items()},
    "mean_checklist_score": round(float(score[in_q].mean()), 2),
    "mean_checklist_score_all": round(float(score.mean()), 2),
    "share_scoring_0_1": round(float((score[in_q] <= 1).mean()), 4),
}

(ROOT / "model/listing_quality_v5.json").write_text(
    json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
