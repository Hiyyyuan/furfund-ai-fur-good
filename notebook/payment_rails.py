"""Payment rails: local-first checkout keeps more of each gift.

COST.md originally priced only Stripe (3% + RM1) and PayPal, with local
gateways noted as "an optimisation to verify at launch". This verifies
them against published Malaysia rates checked 2026-12-29 and prices the
choice at our donation tiers, so checkout can default to the rail that
leaves the most money with the pet -- and donors can see the fee before
paying instead of discovering it in a ledger.

Published rates (sources in docs/COST.md):
  Stripe MY: domestic card / FPX 3% + RM1.00, GrabPay 3%
  Billplz Basic (free plan): FPX RM1.25 flat (B2C), MYR card 1.8%,
    Wallet (DuitNow QR / Touch 'n Go / GrabPay / ShopeePay / Boost) 1.5%
  PayPal MY domestic commercial: 3.90% + RM2.00 (kept for comparison)

Rates change; re-check both pricing pages before launch. Monthly
(recurring) giving stays on card rails -- FPX/wallet are one-time
redirects -- so the monthly numbers in COST.md are unchanged.

Reproduce: python3 notebook/payment_rails.py
Outputs: model/payment_rails.json + printed summary
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAILS = {
    "stripe_card_fpx": lambda a: 0.03 * a + 1.00,
    "stripe_grabpay": lambda a: 0.03 * a,
    "billplz_fpx": lambda a: 1.25,
    "billplz_card": lambda a: 0.018 * a,
    "billplz_wallet": lambda a: 0.015 * a,
    "paypal_domestic": lambda a: 0.039 * a + 2.00,
}
TIERS = [20, 50, 120, 250]


def fee(rail, amount):
    return round(RAILS[rail](amount), 2)


result = {
    "rates_checked": "2026-12-29",
    "sources": {
        "stripe": "https://stripe.com/en-my/payments/pricing",
        "billplz": "https://main.billplz.com/pricing",
    },
    "tiers_rm": TIERS,
    "fee_rm": {r: {str(t): fee(r, t) for t in TIERS} for r in RAILS},
    "net_rm": {r: {str(t): round(t - fee(r, t), 2) for t in TIERS}
               for r in RAILS},
    "cheapest_rail_by_tier": {
        str(t): min(RAILS, key=lambda r: fee(r, t)) for t in TIERS},
    # Flat FPX vs percentage wallet cross where 1.25 = 1.5% of amount.
    "billplz_fpx_vs_wallet_crossover_rm": round(1.25 / 0.015, 2),
    "billplz_fpx_vs_card_crossover_rm": round(1.25 / 0.018, 2),
    "scenario_100_donors_x_rm50": {
        r: {"gross_rm": 5000, "fees_rm": round(100 * fee(r, 50), 2),
            "net_rm": round(5000 - 100 * fee(r, 50), 2)} for r in RAILS},
    # COST.md base scenario: 0.5% of 1,000 MAU donate RM50 = 5 donors.
    "base_scenario_per_1000_mau": {
        r: {"gross_rm": 250, "net_rm": round(250 - 5 * fee(r, 50), 2)}
        for r in RAILS},
    "note": "Published standard rates checked 2026-12-29; negotiated or "
            "nonprofit rates may differ. One-time rails only; monthly "
            "giving stays on card rails. Fee display in checkout is a "
            "transparency feature, not a surcharge on the donor.",
}

(ROOT / "model/payment_rails.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
