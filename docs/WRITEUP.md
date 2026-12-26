<!-- Kaggle Writeup draft, 2026-12-17. Body below the title is the submission
     text; keep it <=1,500 words (count in progress.md). Placeholders in
     [brackets] to fill at submission: video URL. Notebook public 2026-12-18:
     https://www.kaggle.com/code/huyuanbo/furfund-lag-risk-model-ai-fur-good
     Demo: https://hiyyyuan.github.io/furfund-ai-fur-good/
     Code: https://github.com/Hiyyyuan/furfund-ai-fur-good -->

# FurFund — the pets waiting longest, funded first

Kittens and puppies are adopted in days; older animals wait months,
draining shelter budgets, while donors give to the best story, not
the greatest need. FurFund closes that gap: a model trained on
14,993 real listings predicts which animals wait 31+ days, our app
surfaces them first, and each one's concrete needs become small,
itemised donations.

**Live demo:** https://hiyyyuan.github.io/furfund-ai-fur-good/ ·
**Code:** https://github.com/Hiyyyuan/furfund-ai-fur-good ·
**Notebook:** https://www.kaggle.com/code/huyuanbo/furfund-lag-risk-model-ai-fur-good · **Video:** https://youtu.be/KcxXWl76mW4

## The problem in the data

Only 2.7% of pets are adopted the same day; 49.7% wait 31+ days
(28.0% still waiting after 100 days). The wait is not random.
Pets listed without a photo lag at 72.4%, versus 49.2% with a photo. Dogs
lag more than cats (53.7% vs 45.1%). Age is the strongest signal.
The most-scrolled-past animals are identifiable on listing day.

## What we built

1. **Lag-risk triage.** Each listing gets a calibrated probability of
   waiting 31+ days; the donor feed ranks by it, longest-waiting first.
2. **Concrete donation tiers.** Shelters confirm a real, itemised need per
   pet (RM 20 food/week, RM 50 food/month, RM 120 vaccination + deworming,
   RM 250 neutering/vet). Donors fund a named need, not a general pool.
3. **AI story assistant.** Drafts a warm adoption story (English/中文, three variants, one-tap
   copy) from real fields — rule-based in-browser, no API key exposed;
   production uses a server-side LLM.
4. **Shelter dashboard + listing checklist.** Rescuers list a pet in under a minute; a distilled in-browser model scores it immediately (form fields only, CV AUC 0.653 — day-one feedback with reasons and a risk band with a next action — its 65%+ band really lagged 68.9% (50.3% waited 100+ days) versus 28.6% under 35%, while v5 ranks the queue), the
   story assistant drafts its page, and a live 4-point checklist
   (photo, 100+ character description, name, known care status) prompts
   fixable gaps before fundraising — listings scoring 0–1 lagged at
   71.0% versus 48.3% at 4/4, standardised for species and age mix.
   Inside the queue, 7.2% have no photo and 24.7% leave care status unsure.

Demo: 16 test pets; needs inferred, progress illustrative. It is keyboard-
and screen-reader-friendly (skip link, labelled dialogs/progress bars,
pressed-state toggles, live counts, WCAG-AA contrast, reduced-motion
support) and lazy-loads photos.

## Who pays, and how money reaches shelters

Donors pay by card/FPX/GrabPay (Stripe Malaysia pricing in our costing).
Funds are held against the pet's itemised need and released to the
verified shelter/rescuer against receipts, with the update shown to
donors — the trust mechanism. Checkout defaults to pooling any remainder on early adoption: an earmarked RM250 food grant historically strands 20.1% of spend, pooling 0%; monthly gifts stop at adoption. 56.0% of 100+-day pets start outside the queue, so non-queue listings still waiting at day 30 get a second look: promoting the highest-scored quarter (8.4 per 100 listings) is 60.2% precise and recovers 32.4% of missed long-wait pets. At the queue edge the cutoff is soft — within ±0.02 of it, just-inside pets lagged 70.8% vs 73.4% just outside — so that band rotates on donor choice, shelter need, and days waiting. Shelters pay nothing to list.

## The model, honestly validated

Target: binary lag risk, AdoptionSpeed ≥ 3 (31+ days; positive rate
49.7%). Fundraising only needs "will this pet wait?" — a calibrated
probability ranks a feed better than the 5-class label.

Leakage controls: `PetID` is dropped; `RescuerID` is dropped (5,595
rescuers in train, zero overlap with test — target-encoding it would leak
and could not generalise); only listing-time fields are used; every encoder/TF-IDF/SVD is fitted
inside each CV fold; early stopping uses an inner split.

The model is an ensemble of LightGBM, CatBoost, XGBoost and
HistGradientBoosting (each averaged over three seeds), plus TF-IDF
(1–2 gram) and photo-embedding logistic-regression heads, with
hand-built text features, smoothed target/frequency encoding, and Platt
calibration. v3 added the first listing photo: handcrafted
photo-quality statistics (brightness, sharpness, colourfulness,
centre-vs-border contrast) and a pretrained ResNet50 embedding
compressed to 32 PCA components, fitted inside each fold. v5 pools up
to three listing photos per pet (mean embedding, multi-photo quality
aggregates, embedding dispersion). Same 5-fold CV (seed 42) throughout:

| Metric | v1 baseline (HGB) | v2 ensemble | v3 (+photo) | v5 (multi-photo) |
|---|---|---|---|---|
| AUC | 0.702 | 0.732 | 0.743 | **0.746** |
| Average precision | 0.696 | 0.730 | 0.737 | **0.739** |
| Log loss | 0.628 | 0.606 | 0.598 | **0.596** (0.594 after Platt) |
| Accuracy @0.5 | 0.647 | 0.669 | 0.679 | **0.680** |

Ablation on a single LightGBM (same folds): tabular+text 0.728 →
+photo-quality stats 0.733 → +photo embedding 0.737; multi-photo
pooling lifts the embedding-only head to 0.673 and the full ensemble
to 0.746 (simple-mean 0.746, reported alongside the weighted ensemble
for honesty). Slice AUCs (v5): dogs 0.757, cats 0.724. We also report a weakness:
pets without photos are still under-predicted (mean prediction 0.712
vs actual lag rate 0.724),
so we simulated the obvious fix: a no-photo uplift equal to the
calibration gap (+0.013) changes 12 of 2,999 queue slots and reaches
one more truly-lagging pet — negligible, because 216 of 341 no-photo
pets already make the queue (`notebook/no_photo_uplift.py`). The
checklist prompt to add a photo is the intervention that matters.

Does the ranking pay off? On out-of-fold predictions, the top 20% by
lag-risk are 80.7% truly-lagging pets (base rate 49.7%, 1.62× lift) and
contain 44.0% of all pets that waited 100+ days; the top 10% reach 87.0%
precision. Funding that top quintile reaches 2,420 truly-lagging pets
versus ≈1,491 at random and 1,130 under youngest-first ordering — 2.14×
the cute-thumbnail default for the same money (`docs/IMPACT.md`,
reproducible from the OOF scores).

We also audited who the queue reaches. Dogs lag more often, so a purely
global top 20% gives them 75.0% of fund-first slots and reaches only
19.2% of lagging cats (41.9% of lagging dogs), even though calibration
and queue precision (79–83%) are uniform across species, photo and age
groups. FurFund therefore ranks within species and mixes the fund-first
feed 60/40 dog/cat: on the same OOF scores precision moves 80.7% →
80.0% (21 fewer truly-lagging pets per 2,999), 100+-day capture is
unchanged (44.1%), and lagging-cat coverage rises to 29.0%
(`docs/ALLOCATION.md`). The audit also found serious-injury pets
under-predicted (0.60 mean score vs 73.5% lagging, n=34), so
shelter-verified urgent medical needs bypass the ranking entirely —
simulated on the same scores that costs 0.1 points of queue precision
(80.0% → 79.9%) for 100% serious-injury coverage. Queue size is a budget knob: a tight top-10% queue is 85.7% precise,
the default top-20% captures 44.0% of 100+-day pets at 79.9%, and
widening 30% → 40% still adds 58.8 truly-lagging pets per 100 slots
versus 49.7 at random. Counted in shelter-days (band midpoints, 100+-day pets floored at 100 — a lower bound), that queue holds 32.1% of all waiting days (mean 75.5 vs 47.1 days), 2.07× the burden youngest-first ordering reaches; at our RM20/week food tier that is ≈RM647k of food pointed at the longest waits first. Pricing the queue at our tiers: 59.2% of queue listings have no confirmed vaccination/neutering gap, and per 100 listings (163 animals; 23.1% litters) food over the realised wait is ≈RM35.6k versus ≈RM21.5k confirmed care, so tiers lead with food/boarding and targets scale per animal. Nor is the queue captured by large shelters: its 2,999 slots spread across 1,655 rescuers, 78.0% holding one slot; single-listing rescuers take 29.1% of slots at 82.3% precision, and a 10-slot per-rescuer cap would cost 51 truly-lagging pets — so verification stays lightweight for one-pet payees instead of capping exposure. Geography agrees: Selangor + Kuala Lumpur are 83.8% of listings but 75.6% of queue slots, and a state-proportional quota would cost 15 truly-lagging pets — so donors filter by state instead. Drift stress test: heavy noise added to the scores (AUC 0.746 → 0.720) drops queue precision only 79.9% → 76.9%, and at AUC 0.67 it is still 71.0% versus 49.7% at random — no cliff; we monitor ranking quality, retraining around AUC 0.72.

The score only orders exposure; every pet stays listed.

## Cost per 1,000 active users

A static site with batch-scored listings makes infrastructure
effectively free at launch: **≈ RM 0–21 per 1,000 monthly active
users** (hosting, images and story generation fit published free tiers;
RM 21 is an optional paid server tier, per account — so per-user cost
falls as we grow). The real cost is payment processing: Stripe Malaysia
charges 3% + RM 1.00, i.e. RM 2.50 (5.0%) on a RM 50 gift. Under a
deliberately conservative assumption — 0.5% of monthly users donate
RM 50 — 1,000 users raise RM 250 gross, RM 237.50 after fees, covering
infrastructure more than ten times over. Break-even: under one donor per 1,000 users. Full itemised model, sources and assumptions:
`docs/COST.md` in the repo.

## Impact and what happens next

Long-waiting pets get funded *before* boarding debt accumulates.

Next: shelter verification and receipt upload. Monthly giving is
already in the demo dialog, sized honestly: food for 100 queue listings
burns ≈RM14.1k/month — 298 donors at RM50/month after fees — while our
base scenario nets RM237.50 per 1,000 users, so audience, not
infrastructure, is the binding constraint (`docs/COST.md`). Small honest loop: triage, fund, verify.
