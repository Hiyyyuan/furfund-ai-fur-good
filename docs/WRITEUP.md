<!-- Kaggle Writeup draft, 2026-12-17. Body below the title is the submission
     text; keep it <=1,500 words (count in progress.md). Placeholders in
     [brackets] to fill at submission: video URL. Notebook public 2026-12-18:
     https://www.kaggle.com/code/huyuanbo/furfund-lag-risk-model-ai-fur-good
     Demo: https://hiyyyuan.github.io/furfund-ai-fur-good/
     Code: https://github.com/Hiyyyuan/furfund-ai-fur-good -->

# FurFund — the pets waiting longest, funded first

Kittens and puppies are adopted in days; older animals wait months,
while donors give to the best story, not the greatest need. FurFund's model, trained on 14,993 real listings,
predicts which animals wait 31+ days, surfaces them first, and turns
their needs into small, itemised donations.

**Live demo:** https://hiyyyuan.github.io/furfund-ai-fur-good/ ·
**Code:** https://github.com/Hiyyyuan/furfund-ai-fur-good ·
**Notebook:** https://www.kaggle.com/code/huyuanbo/furfund-lag-risk-model-ai-fur-good · **Video:** https://youtu.be/KcxXWl76mW4

## The problem in the data

Only 2.7% are adopted the same day; 49.7% wait 31+ days (28.0%
after 100 days). No-photo listings lag at 72.4% versus 49.2% with a
photo; dogs lag more than cats (53.7% vs 45.1%); age is strongest.

## What we built

1. **Lag-risk triage.** Each listing gets a calibrated probability of
   waiting 31+ days; the donor feed ranks by it.
2. **Concrete donation tiers.** Shelters confirm an itemised need per
   pet (RM 20 food/week, RM 50 food/month, RM 120 vaccination + deworming,
   RM 250 neutering/vet).
3. **AI story assistant.** Drafts an adoption story (English/Bahasa Melayu/中文, three variants, one-tap
   copy) from real fields — rule-based in-browser, no API key exposed;
   production uses a server-side LLM.
4. **Shelter dashboard + listing checklist.** Rescuers list a pet in under a minute; a distilled in-browser model scores it immediately (form fields only, CV AUC 0.653 — day-one feedback with reasons and a risk band with a next action — its 65%+ band lagged 68.9% (50.3% waited 100+ days) versus 28.6% under 35%, while v5 ranks the queue), a live 4-point checklist
   (photo, 100+ character description, name, known care status) prompts
   fixable gaps before fundraising — listings scoring 0–1 lagged at
   71.0% versus 48.3% at 4/4, standardised for species and age mix.
   
Demo (16 pets): search, sort, save, per-pet detail profiles (breed,
health/care status, remaining need, deep link) linking to
fund/adopt/poster/share, compare + split a gift across favourites, share,
adopt/foster enquiries drafting rescuer messages (no personal
data), printable A4 posters,
receipt ledger, CSV-exportable my-listings, WCAG-AA contrast.

## Who pays, and how money reaches shelters

Donors pay by local e-wallet/DuitNow QR, FPX, or card.
Funds are held against the pet's itemised need, released against receipts. Checkout defaults to pooling any remainder on early adoption: an earmarked RM250 food grant historically strands 20.1% of spend, pooling 0%; monthly gifts stop at adoption. Fee sponsorship is an opt-in escrow add-on capped at RM100: 83.5% of queue listings are already free, and covering every queue fee costs ≈RM1,809 per 100 listings versus ≈RM35.6k of food (`notebook/adoption_fee.py`). Slots recycle — 15.3% free up by day 30 as members are adopted, and refilling from the highest-scored still-waiting listings lifts 100+-day capture 44.0% → 52.6% so the queue refreshes weekly. Non-queue listings still waiting at day 30 get a second look: promoting the highest-scored quarter (8.4 per 100 listings) is 60.2% precise and recovers 32.4% of missed long-wait pets. At the queue edge the cutoff is soft (±0.02 band: 70.8% vs 73.4% lag), so that band rotates on donor choice, shelter need, and days waiting. Shelters pay nothing to list. Human review is bounded too: ≈14 tasks per 100 listings (86% need none), ≈1.2 assumed staff-hours versus 16.7 to review everything (`notebook/ops_workload.py`).

## The model, honestly validated

Target: binary lag risk, AdoptionSpeed ≥ 3 (31+ days; 49.7% positive) —
a calibrated probability ranks a feed better than the 5-class label.

Leakage controls: `PetID` is dropped; `RescuerID` is dropped (5,595
rescuers in train, zero overlap with test — target-encoding it would leak
and could not generalise); only listing-time fields are used; every encoder/TF-IDF/SVD is fitted
inside each CV fold; early stopping uses an inner split.

The model is an ensemble of LightGBM, CatBoost, XGBoost and
HistGradientBoosting (each averaged over three seeds), plus TF-IDF
(1–2 gram) and photo-embedding logistic-regression heads, with
hand-built text features, smoothed target/frequency encoding, and Platt
calibration. v3 added the first photo (quality statistics + ResNet50
embedding, 32 PCA, fold-fitted); v5 pools up to three photos per pet.
Same 5-fold CV (seed 42) throughout:

| Metric | v1 baseline (HGB) | v2 ensemble | v3 (+photo) | v5 (multi-photo) |
|---|---|---|---|---|
| AUC | 0.702 | 0.732 | 0.743 | **0.746** |
| Average precision | 0.696 | 0.730 | 0.737 | **0.739** |
| Log loss | 0.628 | 0.606 | 0.598 | **0.596** (0.594 after Platt) |
| Accuracy @0.5 | 0.647 | 0.669 | 0.679 | **0.680** |

Single-LightGBM ablation: tabular+text 0.728 → +photo-quality 0.733 →
+photo embedding 0.737; multi-photo pooling lifts the embedding head
to 0.673 (simple-mean ensemble also 0.746). Slice AUCs: dogs 0.757,
cats 0.724. We report a weakness:
pets without photos are still under-predicted (mean prediction 0.712
vs actual lag rate 0.724),
simulating the obvious fix: a no-photo uplift equal to the
calibration gap (+0.013) changes 12 of 2,999 queue slots and reaches
one more truly-lagging pet — negligible, because 216 of 341 no-photo
pets already make the queue (`notebook/no_photo_uplift.py`). The
checklist prompt to add a photo is the intervention that matters.

On out-of-fold predictions, the top 20% by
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
versus 49.7 at random. In shelter-days (100+-day pets floored at 100), the queue holds 32.1% of waiting days (mean 75.5 vs 47.1), 2.07× youngest-first; at RM20/week food that is ≈RM647k pointed at the longest waits. Priced at our tiers, 59.2% of queue listings have no confirmed vaccination/neutering gap; per 100 listings (163 animals) food over the realised wait is ≈RM35.6k versus ≈RM21.5k confirmed care, so tiers lead with food. The queue is not captured by large shelters: 2,999 slots across 1,655 rescuers (78.0% one slot; single-listing rescuers 29.1% at 82.3% precision); a 10-slot cap would cost 51 truly-lagging pets, so verification stays light for one-pet payees. Geography: Selangor + Kuala Lumpur are 83.8% of listings, 75.6% of slots; a state quota would cost 15 truly-lagging pets, so donors filter by state. Black-coated pets are calibrated within ~0.3 points (47.2% of slots, no coat quota); mixed/domestic breeds take 88.4% of slots at 80.4% precision; stories come in Bahasa Melayu. Drift stress: heavy score noise (AUC 0.746 → 0.720) drops precision only 79.9% → 76.9% — no cliff; retrain around AUC 0.72. Ensemble disagreement is a review flag, never a demotion: ranking weakens as the four GBM members diverge (disagreement-quintile AUC 0.770 → 0.709) yet calibration holds, and swapping out the queue's most-disagreed fifth would cut precision 79.9% → 78.3% and 100+-day capture 44.0% → 42.6% — so the top decile (10 per 100 listings, 6.8% of the queue) gets a human listing-quality check instead (`notebook/ensemble_disagreement.py`).


The score only orders exposure; every pet stays listed.

## Cost per 1,000 active users

A static site with batch-scored listings makes infrastructure
free at launch: **≈ RM 0–21 per 1,000 monthly active
users** (hosting, images and story generation fit published free tiers;
RM 21 is an optional paid tier). The real cost is payment processing:
international card rails charge 3% + RM 1.00 (RM 2.50 on a RM 50 gift),
but published local rails are cheaper — e-wallet/DuitNow QR 1.5% nets
RM 49.25, FPX RM 1.25 flat wins above ≈RM 83 — so checkout defaults
local and shows fee + net upfront (`notebook/payment_rails.py`).
Assuming 0.5% of monthly users donate RM 50, 1,000
users raise RM 250 gross, RM 237.50 after card-rail fees — covering
infrastructure ten times over. Break-even: under one donor per 1,000
users. Full model: `docs/COST.md`.

## Impact and what happens next

Long-waiting pets get funded *before* boarding debt accumulates.

Verification now scales with payout in the demo (receipt-gated at every tier): 78.0% of queue payees hold one slot and stay in a light phone + bank-name + receipt tier (≤RM250 cumulative), while ID and org-document checks land on the 3–5% holding 28–34% of slots (`notebook/verification_tiers.py`). Monthly giving, sized honestly: food for 100 queue listings
burns ≈RM14.1k/month — 298 donors at RM50/month after fees — while our
base scenario nets RM237.50 per 1,000 users, so audience, not
infrastructure, is the binding constraint (`docs/COST.md`).
