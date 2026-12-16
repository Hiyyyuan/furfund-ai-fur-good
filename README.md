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
baseline model, with needs inferred from their vaccination/deworming/neutering
status. Fundraising progress figures in the demo are illustrative. An
in-browser, rule-based story generator (English/中文) drafts an adoption story
from each pet's real listing fields — no API key in the browser; production
would swap in a server-side LLM call with the same fields.

## Model

`notebook/train_baseline.py` — HistGradientBoosting (180 iterations, 28
features; breed/state frequency encoding). Leakage controls: `PetID` and
`RescuerID` are dropped (RescuerID has zero train/test overlap), and only
fields known at listing time are used. See `docs/EDA.md` for the data audit
(e.g. pets with no photo have a 72.4% lag rate vs 49.2% with a photo).

Baseline results (5-fold CV, `model/metrics.json`):

| Metric | Value |
|---|---|
| Lag-risk AUC | 0.732 (v2 ensemble, 5-fold CV) |
| Average precision | 0.696 |
| Log loss | 0.628 |
| Accuracy @0.5 | 0.647 (majority baseline 0.503) |
| 5-class QWK | 0.343 |

Top features (permutation importance): Age ≫ Breed frequency > PhotoAmt >
Sterilized > State frequency.

## Repository structure

```
index.html                  Self-contained demo site (photos embedded; GitHub Pages root)
app/index.html              Site template (references img/*.jpg)
scripts/build_site.py       Embeds photos into app/index.html -> index.html
notebook/train_baseline.py  Reproducible baseline training + evaluation
notebook/lag_risk_baseline.ipynb  Notebook version of the baseline
model/metrics.json          Baseline metrics and feature importance
docs/EDA.md                 Exploratory data analysis notes
```

## Run locally

```bash
# View the demo (no build needed)
open index.html            # or: python -m http.server

# Rebuild the self-contained page after editing app/index.html
# (needs the competition photos in app/img/, not committed)
python scripts/build_site.py

# Retrain the baseline (needs competition CSVs in data/train, data/test)
python notebook/train_baseline.py
```

## Data & cost notes

- Competition data is **not** redistributed in this repo (see `.gitignore`);
  download it from Kaggle after joining the competition. The 16 demo photos
  are embedded in `index.html` at reduced size for the live demo.
- The site is a single static file (~0.4 MB) with zero external requests, so
  hosting on GitHub Pages / any static free tier costs ~RM 0 at demo scale;
  the dominant production cost is payment processing fees. A full
  per-1,000-active-users cost model is part of the competition writeup.
- No secrets, API keys or credentials are stored in this repository.
