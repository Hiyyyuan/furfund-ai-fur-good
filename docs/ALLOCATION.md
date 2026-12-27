# Allocation audit — who does the fund-first queue reach?

Computed 2026-12-22 from the v5 out-of-fold scores (5 folds, seed 42,
14,993 listings; OOF AUC check 0.7458) against realised AdoptionSpeed.
Reproduce with `python3 notebook/allocation_audit.py`; full numbers in
`model/allocation_audit_v5.json`. Lag = waiting 31+ days
(AdoptionSpeed ≥ 3). Queue = top 20% by predicted lag-risk (2,999 pets).

## What the global queue does

| Group | Share of listings | Actual lag rate | Mean prediction | Share of queue | Lagging pets reached |
|---|---|---|---|---|---|
| Dogs | 54.2% | 53.7% | 0.536 | 75.0% | 41.9% |
| Cats | 45.8% | 45.1% | 0.448 | 25.0% | 19.2% |
| No photo | 2.3% | 72.4% | 0.712 | 7.3% | 73.3% |
| Age 1–3y | 15.8% | 62.8% | 0.622 | 35.0% | 57.3% |
| Age <3m | 39.9% | 38.9% | 0.394 | 11.0% | 11.6% |
| Unnamed | 8.4% | 51.6% | 0.493 | 7.8% | 29.2% |

Calibration is close for every large group (mean prediction within ~0.02
of the actual lag rate) and queue precision is uniform (79–83% across
species, photo and age groups) — the ranking is not systematically wrong
about any group. The one small group it under-predicts is serious injury
(n=34: mean prediction 0.599 vs actual 0.735); shelters flagging urgent
medical need should bypass the queue anyway, which the itemised-need flow
already allows.

The real allocation effect is species: dogs lag more often, so a purely
global ranking gives them 75.0% of fund-first slots and reaches only
19.2% of lagging cats, versus 41.9% of lagging dogs. Left alone, donor
attention would drift dog-heavy even though cats are 45.8% of listings.

## Guardrail: a 40% cat exposure floor

Reserving 40% of fund-first slots for the highest-risk cats (60/40
dog/cat), same queue size, on the same OOF scores:

| Policy | Queue precision | Truly-lagging reached | 100+ day pets captured | Cat lag recall | Dog lag recall |
|---|---|---|---|---|---|
| Global top 20% | 80.7% | 2,420 | 44.0% | 19.2% | 41.9% |
| **60/40 floor** | **80.0%** | **2,399** | **44.1%** | **29.0%** | **34.4%** |
| Species-proportional | 79.7% | 2,391 | 43.8% | 33.0% | 31.4% |
| 50/50 | 79.5% | 2,385 | 43.7% | 35.8% | 29.3% |

The 60/40 floor costs 0.7 points of precision (21 fewer truly-lagging
pets in a 2,999-pet queue) and actually captures slightly more of the
100+-day pets, while lifting lagging-cat coverage from 19.2% to 29.0%.
FurFund therefore ranks within species and mixes the fund-first feed
60/40, rather than running one global list. The score still never hides
an animal — every pet stays listed and adoptable; the floor only stops
one species from crowding out the other's fundraising exposure.

A no-photo reserve (forcing all 341 photo-less pets into the queue) was
also tested: precision 79.7%, and 121 of them sit outside the global
queue. Because 64.5% of photo-less pets already reach the queue and a
photo prompt is cheaper than a slot, the product keeps the prompt +
uplift route instead of a hard reserve.

## Urgent-need bypass lane

Serious-injury pets (Health=3) are the one group the model
under-predicts — mean prediction 0.599 vs 73.5% actually lagging — and
only 16 of 34 reach the 60/40 queue. Small sample, but the direction is
exactly wrong for a fundraising product: the animals needing money most
urgently should not wait on a ranking. FurFund therefore gives
shelter-verified urgent medical needs a bypass lane that skips the
ranking (payout still receipt-checked, so the flag cannot be gamed by
editing a listing field).

Priced on the same OOF scores (`notebook/urgent_lane.py` →
`model/urgent_lane_v5.json`): swapping all 18 out-of-queue
serious-injury pets in, displacing the lowest-scored non-urgent queue
members, moves queue precision 80.0% → 79.9% (4 fewer truly-lagging
pets per 2,999) and 100+-day capture 44.1% → 44.0%, while
serious-injury coverage goes 47% → 100%. That is the cheapest insurance
in the system, so the bypass is policy, not an exception.

## Queue size is a budget knob, not a constant

Shelters will not all fund the same share of listings, so the queue
size was priced at 5–40% of listings with the production policy
(60/40 guardrail + urgent bypass) applied at every size
(`notebook/queue_budget.py` → `model/queue_budget_v5.json`, same OOF
scores):

| Queue | Precision | Lagging captured | 100+-day capture | Lagging-cat coverage | Marginal lagging /100 extra slots |
|---|---|---|---|---|---|
| top 5% | 86.9% | 8.7% | 13.1% | 7.6% | — |
| top 10% | 85.7% | 17.2% | 25.3% | 15.3% | 84.5 |
| top 15% | 82.6% | 24.9% | 35.0% | 22.1% | 76.3 |
| top 20% | 79.9% | 32.1% | 44.0% | 28.8% | 71.7 |
| top 25% | 78.3% | 39.3% | 52.5% | 35.7% | 71.8 |
| top 30% | 76.0% | 45.9% | 59.3% | 41.4% | 64.9 |
| top 40% | 71.7% | 57.7% | 71.2% | 52.1% | 58.8 |

Two honest readings. First, there is no magic cutoff: returns
diminish smoothly, and even expanding 30% → 40% adds 58.8
truly-lagging pets per 100 extra slots, still above the 49.7%
random base rate — so a shelter with more budget should widen the
queue rather than deepen per-pet asks. Second, a tight budget loses
little precision: a top-10% queue is 85.7% precise. The default 20%
is a starting setting that captures 44.0% of 100+-day pets at 79.9%
precision, and shelters can move it with their budget. Serious-injury
coverage stays 100% at every size via the bypass.

## Rescuer concentration: no large-shelter capture, no cap needed

Payouts go to rescuers, so the queue was also audited by RescuerID
(audit unit only — never a model feature, since train/test rescuers do
not overlap; `notebook/rescuer_concentration.py` →
`model/rescuer_concentration_v5.json`, production top-20% queue, same
OOF scores). The 2,999 slots spread across **1,655 distinct rescuers**
(of 5,595 in the cohort); **78.0% of them hold exactly one slot**
(mean 1.81). Concentration tracks listing share rather than exceeding
it: the top 10 rescuers hold 13.2% of queue slots versus 12.7% of all
listings, the top 100 hold 36.3% versus 31.7%. Small rescuers are not
crowded out — single-listing rescuers are 25.2% of listings but take
**29.1% of queue slots at 82.3% precision**, the highest of any size
bucket (their pets lag most: 58.6%); rescuers with 51+ listings take
13.5% of slots from 16.6% of listings at 78.2% precision.

A per-rescuer cap was priced anyway (greedy by score under the 60/40
quotas, urgent bypass applied on top): capping at 10 slots per rescuer
spreads the queue to 1,889 rescuers but drops precision 79.9% → 78.2%
(51 fewer truly-lagging pets per 2,999; 100+-day capture 44.0% →
43.5%), and tighter caps cost more (cap 5: 77.7%). Since exposure is
already dispersed, FurFund sets **no hard cap**; the real consequence
is operational — most payees are one-pet rescuers, so identity and
receipt verification must be lightweight enough for a single RM50-scale
payout, with heavier checks reserved for high-volume accounts.

## Geography: not just a Klang Valley queue, and no state quota

Listings are geographically concentrated — Selangor (58.1%) + Kuala
Lumpur (25.6%) are **83.8% of the cohort** — so the production queue
was audited by region (`notebook/geography_audit.py` →
`model/geography_audit_v5.json`, same OOF scores; states with n<100
pooled):

| Region | Listings | Lag rate | Mean prediction | Queue share | Lagging coverage | Queue precision |
|---|---|---|---|---|---|---|
| Klang Valley (KL + Selangor) | 12,559 (83.8%) | 48.4% | 0.484 | **75.6%** | 29.6% | 79.3% |
| North (Pulau Pinang, Kedah, Perlis) | 953 | 58.3% | 0.549 | 9.4% | 43.7% | 86.5% |
| Perak | 420 | 61.4% | 0.610 | 4.8% | 41.9% | 75.5% |
| South (Johor, Melaka, Negeri Sembilan) | 897 | 53.2% | 0.556 | 9.3% | 46.8% | 79.9% |
| East coast (Pahang, Terengganu, Kelantan) | 126 | 48.4% | 0.470 | 0.6% | 27.9% | 89.5% |
| East Malaysia (Sabah, Sarawak, Labuan) | 38 | 65.8% | 0.523 | 0.3% | 24.0% | 60.0% |

The queue is already *less* Klang-Valley-concentrated than the
listings (75.6% vs 83.8% of slots), because lag rates run higher
elsewhere — Melaka alone is 0.9% of listings but 2.6% of slots at
85.7% precision, reaching 71.7% of its lagging pets. Calibration is
close in the large regions (Klang Valley 0.484 predicted vs 48.4%
actual; Perak 0.610 vs 61.4%); Pulau Pinang is mildly under-predicted
(0.553 vs 59.0%) and Johor mildly over-predicted (0.508 vs 46.4%),
neither enough to distort the queue. The one real flag is East
Malaysia: only 38 listings, mean prediction 0.523 versus 65.8%
actually lagging, 24.0% lagging coverage — too small to quota, but
exactly the slice to monitor and to onboard local partners for,
rather than let a Klang-Valley-trained score quietly underserve it.

A state-proportional quota was priced anyway (slots by each state's
listing share, within species, urgent bypass on top): it pushes the
Klang Valley back up to 83.4% of slots and drops precision
79.9% → 79.4% (15 fewer truly-lagging pets per 2,999; 100+-day
capture 44.0% → 43.0%) — a quota in the name of geographic fairness
would *reduce* exposure for the higher-lag states outside the Klang
Valley. So FurFund sets **no geographic quota**; the product answer
is donor-side instead — the demo feed now filters by state, so
donors who want to fund near home can, without bending the ranking
for everyone else.

## Verification tiers: heavy checks where the money is

The concentration audit above leaves an operations question: how much
identity checking can FurFund ask of 1,655 queue payees, 78.0% of whom
hold a single slot? `notebook/verification_tiers.py` →
`model/verification_tiers_v5.json` sizes a three-tier policy on the
same production queue, proxying cumulative payout per rescuer as
queue slots × a per-slot funded-need scenario (RM150 food-and-care
tier; RM250 top tier — historical listings carry no payout amounts,
so these shares size the workload, they do not model fraud):

| Tier (cumulative payout) | Checks | Payees (RM150 / RM250 per slot) | Queue slots |
|---|---|---|---|
| Light (≤ RM250) | phone + bank-name match + receipt | 78.0% / 78.0% | 43.0% |
| Standard (≤ RM1,000) | + government ID, second receipt review | 19.0% / 17.1% | 28.9% / 23.2% |
| Enhanced (> RM1,000) | + org documents or site visit, dual approval | 3.0% / 4.9% | 28.0% / 33.8% |

Heavy verification thus lands on the 3–5% of payees holding 28–34%
of slots, while the one-pet rescuer the queue exists to reach faces
three checks and a receipt. Receipts gate every tier: money releases
only against a receipt (capped at the amount held for that pet), and
any remainder stays held or pools on early adoption. The demo's
shelter dashboard now previews the whole packet — payee type,
cumulative amount, tier requirements, receipt file validation
(image/PDF, ≤10 MB) and the release/remainder split — with nothing
uploaded and no ID or bank numbers collected in-browser.

## Traits donors skim past: black coats, mixed breeds, Malay descriptions

`notebook/subgroup_audit.py` → `model/subgroup_audit_v5.json` re-runs the
production queue (60/40 + urgent bypass, same OOF scores) over the visible
traits the first audit did not cover. Headlines:

| Group | Listings | Actual lag | Mean score | Queue slots | Lagging reached |
|---|---|---|---|---|---|
| Black primary coat | 49.5% | 50.1% | 0.498 | 47.2% | 30.3% |
| Non-black | 50.5% | 49.4% | 0.494 | 52.8% | 33.9% |
| Mixed / domestic breed | 76.4% | 51.9% | 0.514 | 88.4% | 35.9% |
| Named breed | 23.6% | 42.8% | 0.436 | 11.6% | 17.3% |
| Malay-leaning description | 2.5% | 44.5% | 0.450 | 1.7% | 24.1% |
| English-leaning description | 85.6% | 50.2% | 0.498 | 86.2% | 32.1% |

Black-coated pets lag only slightly more than non-black in this data
(within cats 47.1% vs 43.0%; within dogs slightly less), and the score is
calibrated for them within 0.3 points — the smaller share of lagging black
pets reached (30.3% vs 33.9%) tracks score spread (within-group AUC 0.737
vs 0.754), not systematic under-prediction, so **no coat quota**: a quota
would spend slots correcting a calibration error that is not there. Size,
sex, fur length and fee groups are likewise calibrated within ~2 points
(extra-large dogs, n=33, are over-predicted and tiny; long fur lags far
less, 35.6%, and correctly takes few slots). Mixed/domestic breeds already
dominate the queue at 80.4% precision — triage reaches exactly the pets
breed prestige skips.

Description language (keyword heuristic, not a classifier) is calibrated
for Malay-leaning listings too (mean score 0.450 vs 44.5% lagging); they
take fewer slots because they lag less in-sample, on a small base
(n=373). The product gap this exposed was ours, not the model's: the demo
AI story wrote only in English and Chinese in a Malaysian product. It now
writes in Bahasa Melayu as well, from the same listing fields.
