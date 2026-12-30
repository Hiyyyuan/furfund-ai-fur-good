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

## Counted in shelter-days (the burden shelters actually feel)

Precision counts pets; shelters pay by the day. Converting realised
AdoptionSpeed bands to days (midpoints 0/4/19/60.5, and the censored
100+-day band floored at 100, so this is a lower bound), the 14,993
listings represent **705,932 shelter-days** (mean 47.1 days/pet). The
production top-20% queue (60/40 guardrail + urgent bypass, 2,999 pets)
holds **226,476 of those days — 32.1% of all waiting from 20% of pets**
(mean wait 75.5 days). Same-size alternatives: global ranking 32.3%
(the guardrail costs 0.2 points of days for its cat-coverage gain),
oldest-first 24.0%, random 20.0% expected, youngest-first 15.5%. The
queue reaches **2.07× the waiting burden** of youngest-first ordering.
At FurFund's own RM20/week food tier (assumption, food only), the
queue's wait is ≈RM647,076 of food versus ≈RM312,549 under
youngest-first — boarding and vet excluded. Sensitivity: flooring the
censored band at 130 days instead raises the queue share to 33.9%
(2.29× youngest-first). Reproduce: `python3 notebook/shelter_days.py`
→ `model/shelter_days_v5.json`.

## Fix the listing before funding it (listing-quality checklist)

Triage finds pets likely to wait; part of that wait tracks listing
fields the rescuer controls on day one. Lag rate (AdoptionSpeed ≥3) by
factor, directly standardised over species × age band (<3 / 3–11 / 12+
months) so pet mix does not drive the comparison — association, not a
causal effect:

| Factor | Lag rate (standardised) |
|---|---|
| No photo (n=341) | 72.4% (raw; 72.4% std) |
| 1 photo / 2 photos / 3+ photos | 51.4% / 47.6% / 49.1% |
| Description <100 chars / 100–299 / 300+ | 52.1% / 49.6% / 48.5% |
| No name / named | 53.4% / 49.2% |
| Care status any "not sure" / all known | 54.0% / 49.2% |
| Video present vs none | 50.0% vs 49.8% (no signal — not prompted) |

A 4-point checklist (≥1 photo, description ≥100 chars, name present,
vaccination/deworming/neutering status known) grades monotonically:
score 0–1 (n=128) 71.0% standardised lag, 2 → 58.6%, 3 → 50.0%,
4/4 (60.0% of listings) → 48.3%. Inside the production fund-first
queue the fixable gaps are common: 7.2% have no photo (vs 2.3% of all
listings), 24.7% leave care status unsure, 22.7% have a <100-character
description, 7.7% are unnamed; mean checklist score 3.38 vs 3.50
overall. So the shelter form runs this checklist live before a pet
enters the queue — the cheapest intervention in the system is fixing
the listing, then funding what remains. Reproduce:
`python3 notebook/listing_quality.py` → `model/listing_quality_v5.json`.

## Size the ask to the wait (need sizing)

Triage also changes *what* the money is for. Pricing the production
top-20% queue at FurFund's own tiers (vaccination+deworming bundle
RM120 if either is a confirmed "no" at listing time, neutering RM250
if sterilised is a confirmed "no"; "not sure" excluded from confirmed
need, upper bound alongside; food RM20/week over the realised wait,
100+-day band floored at 100 so a lower bound):

| Per 100 listings, quantity-weighted | Fund-first queue | Non-queue |
|---|---|---|
| Animals (23.1% of queue listings are litters) | 163 | 156 |
| Confirmed vaccination/deworming need | 27.7% of listings | 54.7% |
| Confirmed neutering need | 31.1% | 76.2% |
| Neither confirmed care gap | **59.2%** | 19.7% |
| Confirmed care (RM; upper bound incl. "not sure") | 21,492 (34,892) | 42,706 (48,967) |
| Food over realised wait (RM, lower bound) | **35,611** | 18,867 |
| Care + food (RM) | 57,103 | 61,572 |
| Food share of care + food | **62.4%** | 30.6% |

Queue pets are older and mostly already vaccinated/neutered, so their
bill is the wait itself, not the vet visit — the opposite of the
young, unneutered non-queue. Triage does not raise the total ask
(RM57.1k vs RM61.6k per 100 listings); it redirects it from one-off
procedures to keeping long-waiting animals fed. Two product
consequences, both live in the demo: donation tiers lead with
food/boarding for queue pets, and the shelter form scales the target
by animals in the listing (a litter of four at the RM250 neutering
tier is a RM1,000 ask, not RM250). Retrospective burden sizing, not a
prospective ask — in production the shelter confirms the need and
weeks of food. Reproduce: `python3 notebook/need_sizing.py` →
`model/need_sizing_v5.json`.

## The no-photo uplift, priced (and found negligible)

The model under-predicts no-photo pets (mean OOF prediction 0.712 vs
72.4% actually lagging, n=341), so the obvious production fix — add
an uplift to no-photo scores — was simulated on the production queue
(`notebook/no_photo_uplift.py` → `model/no_photo_uplift_v5.json`).
At the principled delta, the calibration gap itself (+0.0128, not
tuned on queue outcomes), 12 of 2,999 slots change, no-photo queue
members rise 216 → 228, and truly-lagging pets reached move
2,395 → 2,396 (precision 79.86% → 79.89%; 100+-day capture
44.0% → 44.0%). Larger uplifts turn negative (+0.05: 2,388). The
delta is estimated on the same OOF scores it is applied to, so even
the +1 reads as "no material change": most no-photo pets already
reach the queue on their other signals. FurFund therefore keeps the
uplift only as a calibration correction and puts the effort where it
counts — the listing checklist prompting rescuers to add a photo,
the cheapest intervention in the system.

## Drift stress test: the queue degrades gracefully, no cliff

The OOF AUC is measured on the historical cohort; production drift
(different listing mix, photo quality, rescuer behaviour) arrives as
rank noise in the score. That decay was priced in advance
(`notebook/robustness_stress.py` → `model/robustness_v5.json`): Gaussian
noise added to the v5 OOF scores (score SD 0.19), production queue
rebuilt from the noisy scores, 200 repetitions per noise level.

| score noise σ | AUC | queue precision | 100+-day capture | overlap with clean queue |
|---|---|---|---|---|
| 0 (clean) | 0.746 | 79.9% | 44.0% | 100% |
| 0.05 | 0.738 | 79.2% | 43.2% | 86.4% |
| 0.10 | 0.720 | 76.9% | 40.9% | 74.2% |
| 0.15 | 0.696 | 73.9% | 38.3% | 64.3% |
| 0.20 | 0.671 | 71.0% | 35.7% | 56.7% |
| 0.30 | 0.633 | 66.4% | 31.9% | 46.6% |

(Means across repetitions; SDs ≤0.7 points. Random ordering is 49.7%
precision.) Even heavy noise — σ=0.10 already cuts AUC to 0.720 — costs
only ~3 points of queue precision, and the queue stays far above random
at every level tested: degradation is smooth, with no cliff where triage
suddenly stops working. The analytic companion point is verified in the
same script: any strictly monotone transform of the score (systematic
miscalibration, shrinkage toward the mean) leaves the queue
byte-identical, so production monitoring should watch ranking quality
(rolling AUC / queue precision on resolved listings, retrain trigger
around AUC 0.72) rather than calibration drift alone.

## Instant first score: a distilled model in the shelter form

The shelter form previously previewed every new listing at a hard-coded
55%. It now runs a distilled logistic regression in the browser on form
fields only (species, age, sex, neutered, vaccinated, animals in listing,
photos ready, description length, has a name) — no server, no API key
(`notebook/instant_triage.py` → `model/instant_triage.json`; the exact
coefficients are embedded in `app/index.html` and browser scores were
verified against the Python model to 4 decimal places). Same 5-fold CV
(seed 42): **AUC 0.653, AP 0.628, log loss 0.659**, mean score 0.497 vs
base rate 0.497. That is deliberately weaker than v5 (0.746): used alone
its top-20% would be 68.3% precise and capture 34.3% of 100+-day pets,
versus 79.9% / 44.0% for the production queue. Its job is day-one
feedback with plain-language drivers (age, photos, description, litter
size), not ranking — the v5 ensemble re-scores with photos, text and
breed/state before queue placement. Driver text is associational, and
care-status coefficients are excluded from the driver list on purpose:
neutered pets score higher in historical data (older, already-cared-for
animals wait longest), and the UI must never read as a reason not to
neuter or vaccinate. Sanity checks: a 2-month puppy with a good listing
scores 39%, a 24-month dog with no photo and a 20-character description
scores 88%, a 3-month kitten 32%.

## Risk bands: a score with a next step

A probability alone does not tell a rescuer what to do on listing day, so
both scores map to four fixed operating bands (`notebook/risk_bands.py` →
`model/risk_bands.json`, same out-of-fold predictions, wait = band
midpoints with 100+-day floored at 100, a lower bound):

| Band | Instant score: share / lag / 100+d / mean wait | v5 ensemble: share / lag / 100+d / mean wait |
|---|---|---|
| Standard (<35%) | 13.8% / 28.6% / 9.6% / ≥28.7d | 26.7% / 23.6% / 6.9% / ≥25.0d |
| Watch (35–50%) | 39.2% / 42.8% / 19.0% / ≥40.4d | 26.0% / 41.9% / 16.8% / ≥38.8d |
| Fund-first candidate (50–65%) | 31.7% / 58.2% / 36.3% / ≥54.6d | 23.2% / 58.3% / 33.1% / ≥53.9d |
| Long-wait plan (65%+) | 15.3% / 68.9% / 50.3% / ≥65.3d | 24.2% / 78.8% / 58.4% / ≥73.8d |

The shelter form shows the instant score's band, its historical outcomes
and the next action: standard listing with a day-14 re-check; fix every
checklist gap and refresh photo/story at day 14; lead with a food/monthly
tier and push the story from day one; or a long-wait plan (monthly food +
boarding, foster/fee-waiver conversation) made immediately rather than
after months of waiting. Band outcomes are historical associations and
the actions are operating policy — no claim is made that an action moves
a pet between bands. The instant bands are deliberately less sharp than
v5's (top band 68.9% vs 78.8% realised lag), which is exactly why the
preview score gives feedback while v5 ranks the queue.

## Pooled remainder: fund the pet, pool what is left

A named-pet gift can outlive the wait it was meant to cover
(`notebook/pooled_fund.py` → `model/pooled_fund_v5.json`, production
queue, food at the site's RM20/week/animal × Quantity over realised
wait, 100+-day floored at 100 so stranded shares are upper bounds).
Even in the fund-first queue, 20.1% of listings were adopted within
30 days; mean realised food need is RM356 per listing (median RM286).
A fixed earmarked food grant therefore strands part of its spend on
listings that went home early: RM50 strands 4.3% of spend, RM120
strands 11.4% (grant exceeds need on 18.6% of listings), RM250 strands
20.1% (34.9% of listings) — an earmarked RM250 delivers only about
RM40 of food per RM50 given. Pooling the same grants across the queue
and reallocating remainders to listings still waiting strands 0% at
all three sizes (the pool covers only 14–70% of total queue food need,
so nothing is left over), and monthly RM50 that stops at adoption
strands nothing by construction (mean total paid RM159 per listing,
receipt-capped). Checkout therefore defaults to "pool any remainder
to the next fund-first pet" (donor can untick; the named pet is funded
first either way), which keeps the named-pet story donors give to
without paying for food nobody eats. Retrospective simulation on
historical waits, not a forecast of donor behaviour.

## Day-30 second look: the queue is a first pass, not a verdict

The fund-first queue captures 44.0% of pets that wait 100+ days, so
56.0% of the longest waits start outside it (`notebook/second_look.py`
→ `model/second_look_v5.json`, same out-of-fold scores). The signal a
listing-day score cannot see arrives for free: still being there. Of
non-queue listings, 42.2% are still waiting at day 30, and 46.5% of
those go on to wait 100+ days — versus a 28.0% base rate. The original
score still stratifies them (100+-day rate 29.1% in the under-35% band
rising to 60.7% at 65%+), so a scheduled second look can be rationed:
promoting the highest-scored quarter of day-30 non-queue listings
(1,265 pets, 8.4 per 100 original listings — a staffable review load)
is 60.2% precise for a 100+-day wait and recovers 32.4% of the
long-wait pets the first pass missed; promoting half recovers 61.3%
at 57.0% precision. FurFund therefore re-reviews every non-queue
listing still waiting at day 30 — refresh photo/story, switch on the
monthly food tier, push the story — instead of treating the day-one
ranking as final. Conditional rates are historical associations;
promotion is operating policy, not a claim that it shortens waits.

## The cutoff is soft: a rotation pool at the queue edge

A hard top-20% line pretends the last pet in and the first pet out
differ. On the same out-of-fold scores they do not
(`notebook/cutoff_band.py` → `model/cutoff_band_v5.json`; species
cutoffs 0.721 dogs / 0.635 cats, pre-bypass): within ±0.02 of the
cutoff — a pool of 841 listings, 28.0% of the queue's size — the
just-inside group (n=431) lagged 70.8% of the time and waited 100+
days 49.4%, while the just-outside group (n=410) lagged 73.4% and
waited 100+ days 46.6%, with near-identical mean waits (≥66.8 vs
≥66.3 days). Even at ±0.05 the gap is small (72.0% vs 68.3% lag).
Swapping the bottom 10% of queue slots for the next listings outside
changes true-lag capture 215 → 224 (100+-day capture 149 → 136) —
noise, not a cliff. FurFund therefore treats the ±0.02 band as a
rotation pool: inside it, donor choice, shelter need, and days
already waiting break ties, and band members rotate through
fund-first exposure, instead of a 0.001 score gap deciding who eats.
The score still rules well above the band; it just does not get to
fake precision at the edge. Historical associations on out-of-fold
scores; rotation is operating policy, not a claim it shortens waits.

## Adoption-fee sponsorship: cheap, but most of the queue is already free

The long-wait playbook mentions a fee-waiver conversation; pricing it
(`notebook/adoption_fee.py` → `model/adoption_fee_v5.json`, production
queue, v5 OOF) shows why it is an add-on, not a headline tier. 83.5%
of queue listings charge no adoption fee at all (dogs 86.2%, cats
79.3%); where a fee exists the median is RM100 (mean RM109.62 among
paid listings). Covering every queue fee costs RM1,809 per 100
listings — about 5% of the RM35,611 food bill over the realised wait
for the same 100 listings — and a RM100 cap fully covers 95.3% of
queue listings for RM1,219 per 100 (RM50 cap: 89.6%, RM725). So
checkout offers fee sponsorship as an opt-in extra, held in escrow
and released to the rescuer only on adoption (pooled to the next
fund-first pet if never adopted), while the tiers still lead with
food. Fee-band lag rates warn against overselling the mechanism:
free listings lagged 49.5%, the RM51–100 band most (58.5%, 58.8%
standardised for species/age mix), and RM501+ least (34.1%) — fee
tracks breed and care already done, so these are associations, not
evidence that waiving a fee shortens the wait. The honest claim is
narrower: for the 16.5% of queue listings that charge one, the fee
is a small, removable price tag on top of a much larger waiting bill.

## Queue turnover: slots recycle, so refresh weekly

The fund-first queue is a flow, not a frozen cohort
(`notebook/queue_turnover.py` → `model/queue_turnover_v5.json`,
production queue, v5 OOF). As members get adopted, 5.9% of slots free
up by day 7 (178 of 2,999) and a further 15.3% by day 30 (460).
Refilling freed slots from the highest-scored non-queue listings
still waiting is high-quality: day-7 refills really waited 100+ days
50.6% of the time and day-30 refills 58.7%, versus a 28.0% base rate.
Cumulative capture of the 100+-day pool rises from 44.0% for a frozen
queue to 46.1% after the day-7 refill and 52.6% after day 30, at a
processing workload of 1.2 and 3.1 refills per 100 original listings.
(The day-90 checkpoint is reported in the JSON but is near-tautological
— anything still waiting at day 90 is by construction a 100+-day pet —
so the operating claim rests on days 7 and 30.) Product consequence:
a weekly queue refresh is part of the cadence, next to the day-30
second look; a queue computed once at listing time would strand a
sixth of its slots on pets already adopted within the month.
Historical associations on out-of-fold scores; refresh is operating
policy, not a claim that exposure shortens waits.

## Ensemble disagreement: a review flag, never a demotion

The v5 score averages four gradient-boosted members; their spread is a
free uncertainty signal (`notebook/ensemble_disagreement.py` →
`model/ensemble_disagreement_v5.json`, production queue, v5 OOF).
Disagreement (SD across HGB/LGB/XGB/Cat; mean 0.026) predicts weaker
ranking, not miscalibration: across disagreement quintiles AUC falls
0.770 → 0.766 → 0.744 → 0.734 → 0.709 and Brier worsens
0.195 → 0.217, while the lag rate tracks the mean prediction in
every quintile (49–51% both). Inside the queue, the
most-disagreed fifth (600 listings, SD ≥ 0.032) is still 78.3%
precise with 55.5% waiting 100+ days, versus 80.2% / 63.1% for the
rest. Demoting that fifth for the next-best same-species listings
makes the queue worse, not safer: precision 79.9% → 78.3% and
100+-day capture 44.0% → 42.6% (refills only 70.5% precise).
Product consequence: disagreement never re-ranks. The top decile
(SD ≥ 0.044; 10 per 100 listings, 205 listings = 6.8% of the
queue) gets a human second look at listing quality — photos,
description, care status — because that is where the model is
least sure which pet it is looking at, while the score itself stays
calibrated enough to keep its place. Historical OOF associations;
the review is operating policy, not a claim it changes outcomes.

## Operating workload: review only where it matters

Every adopted policy creates a human task somewhere, so
`notebook/ops_workload.py` counts them per 100 listings entering the
system (production queue, v5 OOF; task counts measured on 14,993
historical listings, minutes per task are labelled planning
assumptions). Urgent-bypass verification 0.2, in-queue
model-disagreement review 1.4, day-30 second-look promotions 8.4 and
queue backfill by day 30 4.0 total ≈14.1 review tasks touching 14.0
unique listings per 100 — 86.0% of listings need no human review.
At base assumptions (10/10/5/3 minutes) that is ≈1.17 staff-hours
per 100 listings (low–high range 0.69–2.16), versus 16.7 hours to
review everything at 10 minutes each. Checklist gaps (40.0 per 100
listings, 9.1 of them in-queue) are rescuer-side nudges in the form,
excluded from staff hours. Product consequence: the shelter
dashboard keeps a persistent "My listings" list (browser-local in
the demo, CSV-exportable) so the small review queue has somewhere
to live between visits.
