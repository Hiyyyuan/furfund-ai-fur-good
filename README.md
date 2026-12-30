# FurFund — AI Fur Good

**The pets waiting longest, funded first.**

FurFund is an AI-assisted fundraising system built for the
[PetFinder.my AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)
Kaggle competition. A lag-risk model trained on 14,993 real PetFinder listings
predicts which animals are likely to wait 31+ days for adoption, and the web
app surfaces those pets first — turning their food, vaccination, neutering and
boarding needs into small, concrete donation tiers.

- **Live demo:** https://hiyyyuan.github.io/furfund-ai-fur-good/
  (static site, GitHub Pages; donations are a demo checkout — no real payment)
- **Competition:** PetFinder.my — AI Fur Good (deadline 2027-02-28)

## How it works

1. **Triage** — the model ranks listings by lag-risk
   (P(waiting 31+ days) = P(AdoptionSpeed ≥ 3)). Shelters confirm a real,
   itemised need per pet.
2. **Fund** — donors pick a concrete tier (RM 20 food/week, RM 50 food/month,
   RM 120 vaccination + deworming, RM 250 neutering/vet) instead of donating
   into a general pool.
3. **Verify** — in production, funds release to the verified shelter/rescuer
   against receipts, and donors see the update. The demo simulates this flow.

The demo pool is 16 real pets from the competition test set, scored by the
v5 ensemble model, with needs inferred from their vaccination/deworming/neutering
status. Fundraising progress figures in the demo are illustrative. An
in-browser, rule-based story generator (English/中文) drafts an adoption story
from each pet's real listing fields — no API key in the browser; production
would swap in a server-side LLM call with the same fields.

## Model

`notebook/v5_train.py` — v5 ensemble of LightGBM, CatBoost, XGBoost,
HistGradientBoosting (each averaged over three seeds), a TF-IDF
logistic-regression head over the listing description and a ResNet50
multi-photo embedding head (up to three photos per pet, mean-pooled,
plus photo-quality aggregates, embedding dispersion and 32 PCA
components per GBM), with smoothed target/frequency encoding and Platt
calibration. `notebook/v3_train.py` is the first-photo v3 ensemble. `notebook/train_v2.py` is the tabular+text v2 ensemble.
`notebook/train_baseline.py` is the v1 HistGradientBoosting baseline.
Leakage controls: `PetID` and `RescuerID` are dropped (RescuerID has zero
train/test overlap), only fields known at listing time are used, and all
encoders/TF-IDF are fitted inside each CV fold. See `docs/EDA.md` for the
data audit (e.g. pets with no photo have a 72.4% lag rate vs 49.2% with a
photo) and `docs/WRITEUP.md` / `docs/DEMO_VIDEO.md` for the submission draft
and demo script.

Results (same 5-fold CV, seed 42, `model/metrics.json`):

| Metric | v1 baseline | v2 ensemble | v3 (+photo) | v5 (multi-photo) |
|---|---|---|---|---|
| Lag-risk AUC | 0.702 | 0.732 | 0.743 | **0.746** |
| Average precision | 0.696 | 0.730 | 0.737 | **0.739** |
| Log loss | 0.628 | 0.606 | 0.598 | **0.596** (0.594 after Platt) |
| Accuracy @0.5 | 0.647 | 0.669 | 0.679 | **0.680** (majority baseline 0.503) |

Slice AUCs (v5): dogs 0.757, cats 0.724. Single-LightGBM ablation:
tabular+text 0.728 -> +photo-quality stats 0.733 -> +photo embedding 0.737. Top baseline features (permutation
importance): Age ≫ Breed frequency > PhotoAmt > Sterilized > State frequency.

## Repository structure

```
index.html                  Self-contained demo site (photos embedded; GitHub Pages root)
app/index.html              Site template (references img/*.jpg)
scripts/build_site.py       Embeds photos into app/index.html -> index.html
notebook/v5_train.py        v5 ensemble (multi-photo) training + evaluation
notebook/v3_train.py        v3 ensemble (+photo) training + evaluation
notebook/train_v2.py        v2 ensemble training + evaluation (--ablation)
notebook/train_baseline.py  v1 baseline training + evaluation
notebook/lag_risk_baseline.ipynb  Public notebook (v5)
model/metrics.json          v1/v2 metrics, ablation and slice results
model/metrics_v3.json       v3 metrics, weights, slices, demo scores
model/metrics_v5.json       v5 metrics, weights, slices, demo scores
docs/EDA.md                 Exploratory data analysis notes
docs/COST.md                Per-1,000-MAU cost model (sourced)
docs/IMPACT.md              Triage-impact analysis from v5 OOF scores
docs/ALLOCATION.md          Subgroup allocation audit + 60/40 species exposure floor
notebook/allocation_audit.py  Reproduce the allocation audit from OOF scores
model/allocation_audit_v5.json  Allocation audit numbers
notebook/urgent_lane.py     Price the urgent-need bypass lane on OOF scores
model/urgent_lane_v5.json   Urgent bypass simulation numbers
notebook/queue_budget.py    Price queue size (5-40%) under guardrail + bypass
model/queue_budget_v5.json  Queue-size sensitivity numbers
notebook/shelter_days.py    Shelter-days burden covered by the queue
model/shelter_days_v5.json  Shelter-days numbers (lower bound)
notebook/listing_quality.py  Listing-quality checklist analysis (fixable gaps)
model/listing_quality_v5.json  Checklist lag rates + queue gap shares
notebook/need_sizing.py     Price queue needs at FurFund tiers (care vs food)
model/need_sizing_v5.json   Need-sizing numbers per 100 listings
notebook/rescuer_concentration.py  Rescuer concentration + per-rescuer cap pricing
model/rescuer_concentration_v5.json  Queue spread across rescuers, cap simulation
notebook/recurring_giving.py  Monthly food burn + donor-base scale bridge
model/recurring_giving_v5.json  Recurring-giving numbers (donors/MAU needed)
notebook/geography_audit.py   Geography allocation audit + state-quota pricing
model/geography_audit_v5.json Geography audit numbers (region/state slices)
notebook/no_photo_uplift.py   Price the no-photo score uplift on OOF scores
model/no_photo_uplift_v5.json No-photo uplift simulation numbers
notebook/robustness_stress.py Drift stress test: queue decay under score noise
model/robustness_v5.json    Robustness numbers (precision vs noise level)
notebook/instant_triage.py  Distilled in-browser first-score model (form fields)
model/instant_triage.json   Instant-score coefficients + CV metrics
notebook/risk_bands.py      Risk-band playbook (instant + v5 band outcomes)
model/risk_bands.json       Band shares, lag rates, waits, next actions
notebook/pooled_fund.py     Earmarked vs pooled giving (stranded remainder)
model/pooled_fund_v5.json   Stranded shares by grant size, pooled = 0
notebook/second_look.py     Day-30 second look for non-queue listings
model/second_look_v5.json   Conditional rates + promotion tiers
notebook/cutoff_band.py     Soft-cutoff rotation pool at queue edge
model/cutoff_band_v5.json   Just-in vs just-out rates by score band
notebook/verification_tiers.py  Payout-tier verification sizing by payee
model/verification_tiers_v5.json  Tier shares of payees/slots (scenarios)
notebook/subgroup_audit.py   Coat/breed/language subgroup allocation audit
model/subgroup_audit_v5.json Subgroup calibration + queue reach numbers
notebook/adoption_fee.py    Adoption-fee sponsorship pricing for the queue
model/adoption_fee_v5.json  Fee shares, band lag rates, sponsorship caps
notebook/queue_turnover.py  Queue slot recycling + refresh cadence
model/queue_turnover_v5.json  Freed slots, refill quality, capture
notebook/ensemble_disagreement.py  Member-spread review flag (no demotion)
model/ensemble_disagreement_v5.json  Quintile AUC, demotion simulation
notebook/payment_rails.py    Local payment-rail fee comparison (MY rates)
model/payment_rails.json     Net per tier/rail, FPX crossover, scenarios
notebook/ops_workload.py     Human-review tasks per 100 listings
model/ops_workload_v5.json   Review counts + assumed staff-hours
docs/WRITEUP.md             Kaggle writeup draft (<=1,500 words)
docs/DEMO_VIDEO.md          <=3-minute demo video script + shot list
```

## Run locally

```bash
# View the demo (no build needed)
open index.html            # or: python -m http.server

# Rebuild the self-contained page after editing app/index.html
# (needs the competition photos in app/img/, not committed)
python scripts/build_site.py

# Retrain (needs competition CSVs in data/train, data/test;
# v5 also needs train_images/test_images and a GPU for embeddings)
python notebook/v5_train.py            # v5 ensemble (Kaggle GPU kernel)
python notebook/train_v2.py            # v2 ensemble
python notebook/train_baseline.py      # v1 baseline
```

## Data & cost notes

- Competition data is **not** redistributed in this repo (see `.gitignore`);
  download it from Kaggle after joining the competition. The 16 demo photos
  are embedded in `index.html` at reduced size for the live demo.
- The site is a single static file (~0.4 MB) with zero external requests, so
  hosting on GitHub Pages / any static free tier costs ~RM 0 at demo scale;
  the dominant production cost is payment processing fees. A full
  per-1,000-active-users cost model is in `docs/COST.md`.
- No secrets, API keys or credentials are stored in this repository.
