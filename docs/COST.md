# FurFund — Cost model (per 1,000 monthly active users)

Prepared 2026-12-16 for the Kaggle writeup (cost rubric 10%).
Labels: **[S]** = sourced figure (source + date at bottom), **[A]** = our explicit
assumption — change it and the table recomputes. Nothing below is presented as
measured FurFund data; we have no live traffic yet.

## TL;DR (writeup-ready)

> FurFund is a static site with precomputed model scores, so infrastructure is
> effectively free at launch scale: **≈ RM 0–21 per 1,000 monthly active users**
> (hosting, images and story generation all fit inside published free tiers;
> RM 21 is the optional paid server tier). The real cost is payment processing:
> Stripe Malaysia charges **3% + RM 1.00** per domestic transaction, i.e.
> **RM 2.50 (5.0%) on a RM 50 gift**. Under a deliberately conservative
> assumption — 0.5% of monthly users donate RM 50 — 1,000 users raise
> **RM 250 gross / RM 237.50 after payment fees**, covering infrastructure
> more than ten times over. Break-even is below one donor per 1,000 users.

## Unit & usage assumptions [A]

| Item | Assumption |
|---|---|
| Unit | 1,000 monthly active users (MAU) |
| Visits | 3 per user per month → 3,000 page loads |
| Images | 16 pet photos per load (demo pool), avg 30 KB each (measured: 16 imgs = 485 KB) → 48,000 image reads, ~1.4 GB egress |
| Listings | 50 new/updated listings per 1,000 MAU-month (story generation + rescoring) |
| Planning FX | RM 4.20 = US$1 **[A — update at submission]**; USD items also shown raw |

## Infrastructure cost per 1,000 MAU-month

| Line | Basis | Cost |
|---|---|---|
| Static hosting (Cloudflare Pages) | Static asset requests free & unlimited on all plans; 500 builds/mo free **[S1]** | **RM 0** |
| Image storage + CDN (Cloudflare R2) | Free tier 10 GB-month + 10M Class B reads/mo, egress free **[S2]**; we use ~0.5 GB (500 listings × 5 photos × 200 KB **[A]**) and 48k reads → inside free tier. Beyond it: US$0.0185/GB-month from 2027-01-01 **[S2]** | **RM 0** |
| Lag-risk inference | HistGradientBoosting scored in batch when a listing is created/updated (notebook pipeline); no per-request serving | **≈ RM 0** |
| AI story generation | Demo ships a rule-based generator in the browser (RM 0, no API key). Production server-side LLM: 50 stories **[A]** × (~400 in + ~300 out tokens **[A]**) at US$0.15/US$0.60 per 1M tokens (small-model list price **[S3]**) = **US$0.012/mo**; even 10× volume is US$0.12 | **≈ RM 0.05** |
| Server logic (checkout sessions, webhooks) | Workers Free: 100k requests/day **[S1]** ≫ our ~3k loads + checkout calls. Optional Workers Paid for headroom: **US$5/mo per account** (10M requests included) **[S1]** | **RM 0**, or RM 21 if paid tier taken |
| **Total infrastructure** | | **≈ RM 0.05 (free tiers) to ≈ RM 21 (paid tier)** |

Scale note: the US$5 paid tier is per account, not per 1,000 users — at
10,000 MAU it is RM 2.10 per 1,000 users, at 100,000 MAU RM 0.21. Per-user
infrastructure cost falls with scale; it never rises above the launch figure.

## Payment processing [S] — the dominant cost

| Channel (Malaysia) | Published rate | Fee on RM 20 | Fee on RM 50 | Fee on RM 120 |
|---|---|---|---|---|
| Stripe domestic card / FPX | 3% + RM 1.00 **[S4]** | RM 1.60 (8.0%) | RM 2.50 (5.0%) | RM 4.60 (3.8%) |
| Stripe GrabPay | 3% **[S4]** | RM 0.60 | RM 1.50 | RM 3.60 |
| Stripe international card | +1%, +2% more if currency conversion **[S4]** | — | RM 3.00–4.00 | — |
| PayPal domestic commercial | 3.90% + RM 2.00 **[S5]** | RM 2.78 (13.9%) | RM 3.95 (7.9%) | RM 6.68 (5.6%) |
| PayPal international | 4.40% + fixed fee **[S5]** | — | ≥ RM 4.20 | — |
| Billplz Wallet (DuitNow QR / e-wallets) | 1.5% **[S9]** | RM 0.30 | RM 0.75 | RM 1.80 |
| Billplz MYR card | 1.8% **[S9]** | RM 0.36 | RM 0.90 | RM 2.16 |
| Billplz FPX (B2C, flat) | RM 1.25 **[S9]** | RM 1.25 | RM 1.25 | RM 1.25 |

Implications we will state in the writeup:
- Default to Stripe (cheaper than PayPal at every tier); keep PayPal only if
  donor demand justifies ~3 extra points of fee.
- The fixed RM 1 punishes micro-gifts: RM 20 loses 8%. Mitigations: default
  tier RM 50, optional "cover the fee" checkbox, GrabPay (no fixed fee).
- Local rails verified 2026-12-29 (`notebook/payment_rails.py`): Billplz
  Basic (free plan) wallet/DuitNow QR 1.5%, MYR card 1.8%, FPX RM 1.25
  flat **[S9]** — a RM 50 gift nets RM 49.25 / RM 49.10 / RM 48.75 versus
  RM 47.50 on Stripe card/FPX; 100 × RM 50 gifts keep RM 175 more via
  wallet. Flat FPX beats the wallet percentage above ≈RM 83
  (1.25 / 1.5%), so checkout defaults to local rails, shows fee + net
  before paying, and steers larger gifts to FPX. Monthly giving stays
  on card rails (FPX/wallet are one-time redirects); the scenario table
  below stays on Stripe fees as the conservative bound.
- Disputes cost RM 90 each on Stripe **[S4]**; excluded from the model
  (donations have low dispute rates — **[A]**, monitor in production).

## Expected fundraising per 1,000 MAU-month

Anchors: M+R Benchmarks 2026 (2025 data, ~180 mostly large US nonprofits)
reports ~1.6% of website visitors donating and an average one-time online
gift of US$66 for wildlife/animal welfare **[S7][S8]**. That is a US,
large-org ceiling, not a Malaysia forecast — secondary summaries of the same
study also cite much lower visitor-to-donor rates, so we model well below it.
Our average gift **RM 50 [A]** is the app's "food · 1 month" tier, chosen
deliberately modest for local micro-donations.

| Scenario | Conversion of MAU **[A]** | Donors | Gross (× RM 50) | Stripe fees | Net to shelters* |
|---|---|---|---|---|---|
| Low | 0.2% | 2 | RM 100 | RM 5.00 | **RM 95.00** |
| Base | 0.5% | 5 | RM 250 | RM 12.50 | **RM 237.50** |
| High (= M+R ceiling) | 1.6% | 16 | RM 800 | RM 40.00 | **RM 760.00** |

\* Before infrastructure (RM 0.05–21, table above). Even the Low scenario
covers the paid-tier infrastructure ~4.5×; on free tiers, ~all net reaches
shelters. **Break-even: RM 21 ÷ RM 47.50 net-per-donor ≈ 0.44 donors per
1,000 MAU (0.044% conversion).**

Sensitivity (Base conversion 0.5%): average gift RM 20 → RM 92 net;
RM 50 → RM 237.50; RM 120 → RM 577. The model is far more sensitive to
conversion and gift size than to any infrastructure line — which is the
point of spending on triage + stories rather than servers.

## Recurring giving: sizing the monthly donor base

Need sizing (`docs/IMPACT.md`) showed the fund-first queue's bill is mostly
food over the wait, so the honest unit is a monthly run-rate, not a
one-off target. Reproducible in `notebook/recurring_giving.py`
(`model/recurring_giving_v5.json`), same production queue (top-20%,
60/40 guardrail + urgent bypass, v5 OOF scores):

- **Food burn:** 100 queue listings = 162.8 animals (litters counted per
  animal); at RM 20/week that is **≈ RM 14,111/month** while they wait
  (mean wait ≥ 76.5 days per animal, 100+-day band floored — lower bound).
  The full 2,999-listing queue burns ≈ RM 423,193/month if every animal
  waited at once — a run-rate ceiling, not a forecast.
- **Donors to cover it:** RM 50/month nets RM 47.50 after Stripe fees
  (RM 47.15 with Billing's +0.7% **[S4]**), so food for 100 queue listings
  needs **298 monthly donors** (300 with Billing); RM 20/month needs 767,
  RM 120/month needs 123. The same listings' confirmed one-off vet care
  (≈ RM 21,492) needs 453 one-off RM 50 gifts — surgery is a one-off
  campaign, the wait is a subscription.
- **Honest scale check:** the Base scenario above (0.5% of 1,000 MAU
  giving RM 50) nets RM 237.50/month = food for ≈ 2.7 animals, 1.7% of
  the 100-listing burn. Covering 100 queue listings at that conversion
  needs ≈ 59,600 MAU (18,625 at the 1.6% High scenario; 149,000 at Low).
  Triage makes each ringgit land on the longest waits; it does not
  conjure the donor base — audience is the binding constraint.
- **Lifetime value [A]:** a RM 50/month donor retained 6/12/24 months
  nets RM 285 / 570 / 1,140 after fees. Retention is assumed, not
  measured; M+R reports monthly gifts ≈ 27% of online revenue **[S7]**,
  which is why the donation dialog defaults to offering monthly.

## Excluded / not yet costed (say so in writeup)

- People time: shelter verification, receipt checking, support (volunteer-run
  at launch **[A]**; the honest scaling cost).
- Donor acquisition/marketing: assumed organic via PetFinder.my audience **[A]**.
- Domain name, taxes, accounting, chargebacks: small/excluded, quote at launch.
- Donor retention/churn: lifetime figures above are labelled assumptions
  **[A]**, not measured; no FurFund donor data exists yet.

## Sources (checked 2026-12-16)

- **[S1]** Cloudflare Pages/Workers pricing & limits — static requests free/unlimited, 500 builds/mo, Workers Free 100k req/day, Workers Paid US$5/mo incl. 10M requests. Docs updated Nov–Dec 2026, via https://strictthemes.com/guides/cloudflare-pages-pricing/ (read 2026-12-16).
- **[S2]** Cloudflare R2 pricing — free 10 GB-month + 1M Class A + 10M Class B ops/mo, egress free; Standard storage US$0.015→US$0.0185/GB-month from 2027-01-01. Official docs updated 2026-12-08: https://developers.cloudflare.com/r2/pricing/
- **[S3]** Small-model LLM list price US$0.15 in / US$0.60 out per 1M tokens (GPT-4o mini, OpenAI pricing page as tracked 2026-12-13/16; model deprecated 2027-01-14, successor pricing similar order — recheck at launch): https://neurogenesys.ai/tools/llm-pricing/gpt-4o-mini
- **[S4]** Stripe Malaysia pricing — domestic cards & FPX 3% + RM 1.00, GrabPay 3%, international +1%, currency conversion +2%, dispute RM 90, Billing 0.7%, no setup/monthly fee: https://stripe.com/en-my/payments/pricing (crawled 2026-12-14; corroborated by guides checked Oct–Nov 2026).
- **[S5]** PayPal merchant fees (Malaysia) — domestic commercial 3.90% + RM 2.00 fixed (MYR), international 4.40% + fixed fee. Official fee sheet updated 2026-05-28: https://www.paypalobjects.com/marketing/ua/pdf/row/row-en-merchant-fees-may-28-2026.pdf
- **[S9]** Billplz pricing (Basic free plan) — FPX B2C RM 1.25 flat, MYR card 1.8%, Wallet (DuitNow QR / Touch 'n Go / GrabPay / ShopeePay / Boost) 1.5%, FPX next-business-day payout: https://main.billplz.com/pricing (read 2026-12-29; Stripe rates re-read same day at [S4]).
- **[S6]** HitPay Malaysia published rates (1.2% + RM 1 cards, DuitNow QR 1.2%, FPX RM 2.50 flat), checked 2026-10-23: https://hitpayapp.com/my/stripe-alternative
- **[S7]** M+R Benchmarks 2026 (2025 data, ~180 nonprofits) — ~1.6% of website visitors donate, donation-page conversion ~11% desktop / ~8% mobile, monthly gifts ~27% of online revenue: https://goodcircles.org/resources/marketing/nonprofit-marketing-benchmarks/ (verified 2026-06-16).
- **[S8]** M+R Benchmarks 2026 gift sizes — average one-time online gift US$139 all sectors, US$66 wildlife/animal welfare; monthly US$28 / US$20: https://givepilotdonation.com/industry-reports/nonprofit-fundraising-statistics (figures read 2026-11-16).
