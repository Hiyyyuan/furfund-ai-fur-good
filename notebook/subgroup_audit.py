"""Second subgroup allocation audit: traits donors are known to skim past.

The first allocation audit covered species, photos, age, name and health.
This one checks the remaining visible traits a fund-first queue could
systematically under-reach: black primary coat ("black pet syndrome" is a
well-known shelter concern), adult size, sex (including mixed-sex litters),
fur length, mixed vs named breed, free vs paid listings, and the language
of the description (Malay-leaning vs English-leaning, keyword heuristic).
Same production queue as verification_tiers.py: top 20% by v5 OOF score
with the 60/40 dog/cat guardrail and urgent-need bypass.

For each group we report calibration (mean prediction vs actual lag rate),
queue share vs listing share, lag recall and queue precision. A group only
earns a guardrail if it is both under-reached relative to its lag burden
and miscalibrated; a group that simply lags less needs no floor.

Reproduce: python3 notebook/subgroup_audit.py
Inputs:  model/oof/oof_v5.npz, data/train/train.csv
Outputs: model/subgroup_audit_v5.json + printed summary
"""
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
typ = np.array([int(r["Type"]) for r in rows])
health = np.array([int(r["Health"]) for r in rows])
speed = np.array([int(r["AdoptionSpeed"]) for r in rows])
y = (speed >= 3).astype(int)
s = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(rows) == len(s) == 14993
K = int(round(0.20 * len(rows)))


def production_queue():
    quotas = {1: int(round(0.6 * K)), 2: K - int(round(0.6 * K))}
    taken = []
    for i in np.argsort(-s):
        if len(taken) >= K:
            break
        if quotas[typ[i]] <= 0:
            continue
        taken.append(int(i))
        quotas[typ[i]] -= 1
    serious_out = [i for i in np.where(health == 3)[0] if i not in set(taken)]
    displaced = [i for i in sorted(taken, key=lambda i: s[i])
                 if health[i] != 3][:len(serious_out)]
    return [i for i in taken if i not in set(displaced)] + serious_out


queue = production_queue()
in_queue = np.zeros(len(rows), dtype=bool)
in_queue[queue] = True
assert in_queue.sum() == K


def auc(yy, ss):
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
    if pos == 0 or neg == 0:
        return None
    return float((ranks[yy == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def group_stats(keys):
    out = {}
    for k in dict.fromkeys(keys):
        m = np.array([x == k for x in keys])
        q = m & in_queue
        out[k] = {
            "n": int(m.sum()),
            "listing_share": round(float(m.mean()), 4),
            "actual_lag_rate": round(float(y[m].mean()), 4),
            "mean_prediction": round(float(s[m].mean()), 4),
            "calibration_gap": round(float(s[m].mean() - y[m].mean()), 4),
            "auc": round(auc(y[m], s[m]), 4) if auc(y[m], s[m]) else None,
            "queue_share": round(float(q.sum() / K), 4),
            "in_queue_rate": round(float(in_queue[m].mean()), 4),
            "queue_precision": round(float(y[q].mean()), 4) if q.any() else None,
            "lag_recall": round(float(y[q].sum() / y[m].sum()), 4),
            "share_of_all_lagging": round(float(y[m].sum() / y.sum()), 4),
            "share_of_100plus": round(
                float((speed[m] == 4).sum() / (speed == 4).sum()), 4),
            "capture_of_100plus": round(
                float(((speed == 4) & q).sum() / max((speed[m] == 4).sum(), 1)), 4),
        }
    return out


MALAY = {"dan", "yang", "untuk", "dengan", "tidak", "saya", "ini", "kucing",
         "anjing", "comel", "manja", "sudah", "ada", "dari", "jantan",
         "betina", "umur", "bulan", "tahun", "sila", "hubungi", "penyayang"}
ENGLISH = {"the", "and", "is", "very", "cute", "friendly", "looking", "home",
           "please", "adopt", "months", "old", "male", "female", "loves",
           "playful", "with", "for", "she", "he"}


def language(desc):
    words = set(re.findall(r"[a-z]+", desc.lower()))
    m, e = len(words & MALAY), len(words & ENGLISH)
    if m >= 2 and m > e:
        return "malay_leaning"
    if e >= 2 and e > m:
        return "english_leaning"
    return "unclear_or_short"


def breed_kind(r):
    if r["Breed1"] in ("307", "266", "265", "264", "299"):
        return "mixed_or_domestic"
    return "named_breed"


groups = {
    "primary_coat": group_stats(
        ["black" if r["Color1"] == "1" else "non_black" for r in rows]),
    "primary_coat_within_species": group_stats(
        [("dog" if r["Type"] == "1" else "cat") + "_"
         + ("black" if r["Color1"] == "1" else "non_black") for r in rows]),
    "maturity_size": group_stats(
        [{"1": "small", "2": "medium", "3": "large", "4": "extra_large"}[r["MaturitySize"]]
         for r in rows]),
    "sex": group_stats(
        [{"1": "male", "2": "female", "3": "mixed_litter"}[r["Gender"]] for r in rows]),
    "fur_length": group_stats(
        [{"1": "short", "2": "medium", "3": "long"}[r["FurLength"]] for r in rows]),
    "breed_kind": group_stats([breed_kind(r) for r in rows]),
    "fee": group_stats(["free" if float(r["Fee"] or 0) == 0 else "paid" for r in rows]),
    "description_language": group_stats([language(r["Description"]) for r in rows]),
}

result = {
    "policy": "production top-20% queue: 60/40 dog/cat guardrail + urgent-need bypass, v5 OOF scores",
    "queue_size": K,
    "oof_auc_check": round(auc(y, s), 4),
    "queue_precision": round(float(y[in_queue].mean()), 4),
    "groups": groups,
    "note": "Language is a keyword heuristic, not a classifier; breed_kind "
            "groups Mixed Breed / Domestic Short/Medium/Long Hair / Tabby as "
            "mixed_or_domestic. Calibration gap = mean prediction minus "
            "actual lag rate (negative = under-predicted).",
}
out = ROOT / "model/subgroup_audit_v5.json"
out.write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
