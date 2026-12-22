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
