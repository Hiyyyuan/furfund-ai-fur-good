"""Triage-impact analysis from v5 OOF predictions (same 5 folds, seed 42).
Reproduce: python3 notebook/impact_analysis.py
Inputs: model/oof/oof_v5.npz (downloaded from private kernel
huyuanbo/furfund-v5-ensemble-exp output), data/train/train.csv
Outputs: model/impact_v5.json + printed summary. No fabricated numbers:
every figure is computed from OOF scores vs realised AdoptionSpeed.
"""
import csv, json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(ROOT / "data/train/train.csv")))
speed = np.array([int(r["AdoptionSpeed"]) for r in rows])
y = (speed >= 3).astype(int)               # lag = 31+ days / not adopted
ens = np.load(ROOT / "model/oof/oof_v5.npz")["ens"]
assert len(y) == len(ens) == 14993
order = np.argsort(-ens)                    # funding priority: highest risk first
base = y.mean()

def auc(y, s):
    r = np.empty(len(s)); r[np.argsort(s)] = np.arange(1, len(s) + 1)
    return float((r[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum())))

out = {"n": len(y), "base_lag_rate": round(float(base), 4), "oof_auc_check": round(auc(y, ens), 4),
       "top_k": {}, "calibration_deciles": [], "thresholds": {}, "counterfactuals": {}}
for frac in (0.10, 0.20, 0.30, 0.50):
    k = int(round(frac * len(y))); top = order[:k]
    prec = y[top].mean(); rec = y[top].sum() / y.sum()
    out["top_k"][f"top_{int(frac*100)}pct"] = {
        "n": k, "lag_precision": round(float(prec), 4),
        "lift_vs_random": round(float(prec / base), 3),
        "share_of_all_lagging_pets_captured": round(float(rec), 4),
        "min_score_in_group": round(float(ens[top].min()), 3)}
# calibration by predicted decile
qs = np.quantile(ens, np.linspace(0, 1, 11))
for i in range(10):
    m = (ens >= qs[i]) & (ens <= qs[i + 1] if i == 9 else ens < qs[i + 1])
    out["calibration_deciles"].append({"decile": i + 1, "n": int(m.sum()),
        "mean_pred": round(float(ens[m].mean()), 3), "actual_lag_rate": round(float(y[m].mean()), 3)})
for t in (0.5, 0.6, 0.7):
    m = ens >= t
    out["thresholds"][f">={t}"] = {"n": int(m.sum()), "share": round(float(m.mean()), 4),
        "lag_precision": round(float(y[m].mean()), 4),
        "recall_of_lagging": round(float(y[m].sum() / y.sum()), 4)}
# Counterfactual: if a fixed budget funds the top 20% first, how many truly
# lagging pets does each ranking reach? Random expectation = base rate.
# "Youngest first" is a proxy for cute-thumbnail-first donor behaviour.
age = np.array([int(r["Age"]) for r in rows]); k = int(round(0.2 * len(y)))
for name, idx in [("furfund_risk_first", order[:k]),
                  ("youngest_first_proxy", np.argsort(age, kind="stable")[:k]),
                  ("oldest_first", np.argsort(-age, kind="stable")[:k])]:
    out["counterfactuals"][name] = {"funded_n": k, "truly_lagging_reached": int(y[idx].sum()),
        "lag_precision": round(float(y[idx].mean()), 4)}
out["counterfactuals"]["random_expected"] = {"funded_n": k,
    "truly_lagging_reached_expected": round(float(k * base), 1), "lag_precision": round(float(base), 4)}
# Waiting burden concentrated in top quintile (AdoptionSpeed>=4 = 100+ days)
out["top20_share_of_100plus_day_pets"] = round(float((speed[order[:k]] == 4).sum() / (speed == 4).sum()), 4)
(ROOT / "model/impact_v5.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
