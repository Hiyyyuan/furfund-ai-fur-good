# Triage impact — what risk-first ranking actually buys

All figures computed from the v5 model's out-of-fold predictions on the
14,993 training listings (same 5 folds, seed 42; OOF AUC re-checked at
0.7458, matching `model/metrics_v5.json`). Reproduce with
`python3 notebook/impact_analysis.py` → `model/impact_v5.json`.
Base rate: 49.7% of pets wait 31+ days (AdoptionSpeed ≥ 3).

## If donors fund the highest-risk pets first

| Funding priority | Pets | Actually waited 31+ days | Lift vs random | Share of all lagging pets reached |
|---|---|---|---|---|
| Top 10% by lag-risk | 1,499 | **87.0%** | 1.75× | 17.5% |
| Top 20% | 2,999 | **80.7%** | 1.62× | 32.5% |
| Top 30% | 4,498 | 76.3% | 1.53× | 46.0% |
| Top 50% | 7,496 | 67.8% | 1.36× | 68.2% |

The top quintile alone contains **44.0% of all pets that waited 100+
days** (AdoptionSpeed = 4) — the animals accumulating the most boarding
cost are concentrated where FurFund points donors first.

## Counterfactual: same budget, different ranking

Funding 2,999 pets (top 20%) under each ranking, truly-lagging pets reached:

- **FurFund risk-first: 2,420** (80.7% precision)
- Oldest-first: 1,809 (60.3%)
- Random: ≈1,491 expected (49.7%)
- Youngest-first (proxy for cute-thumbnail-first giving): 1,130 (37.7%)

Risk-first reaches **2.14× as many truly-lagging pets** as youngest-first
for the same money, and 1.62× random. This is the product claim in one
number: ordering, not extra donations, is what the model contributes.

## Calibration (predicted decile vs actual lag rate)

Decile mean predictions 0.197 / 0.280 / 0.340 / 0.396 / 0.453 / 0.514 /
0.578 / 0.645 / 0.724 / 0.829 track actual rates 0.150 / 0.274 / 0.320 /
0.392 / 0.446 / 0.521 / 0.582 / 0.674 / 0.744 / 0.870. The score is
slightly conservative at both ends (under-predicts the riskiest decile),
which is the safe direction for a fundraising queue: pets labelled
high-risk really do wait.

## Operating point

Score ≥ 0.70 flags 17.6% of listings at 81.8% lag precision (28.9% of all
lagging pets) — a practical "fund first" queue size for a shelter network.
No pet is hidden by the score; it only orders fundraising exposure.
