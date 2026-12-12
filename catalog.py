"""Error catalogue, denomination handling and rough value ranges for CashCatch.

Prices are expressed in **cents** so that common circulated coins do not lose
precision to integer dollars. They are deliberately broad retail ranges for
typical circulated examples, not appraisals.
"""

from __future__ import annotations

from typing import Optional

DISCLAIMER = (
    "Automated screening only. Value ranges are rough retail estimates for typical "
    "circulated examples, not an appraisal. Condition, variety, mint mark, authenticity "
    "and current market demand can move a coin far outside these ranges."
)

DENOMINATIONS = ("penny", "nickel", "dime", "quarter", "half_dollar", "dollar", "unknown")

_DENOMINATION_ALIASES = {
    "penny": "penny",
    "penny_": "penny",
    "pennies": "penny",
    "1c": "penny",
    "cent": "penny",
    "cents": "penny",
    "one_cent": "penny",
    "nickel": "nickel",
    "nickels": "nickel",
    "5c": "nickel",
    "five_cents": "nickel",
    "dime": "dime",
    "dimes": "dime",
    "10c": "dime",
    "ten_cents": "dime",
    "quarter": "quarter",
    "quarters": "quarter",
    "25c": "quarter",
    "quarter_dollar": "quarter",
    "half": "half_dollar",
    "half_dollar": "half_dollar",
    "half_dollars": "half_dollar",
    "50c": "half_dollar",
    "fifty_cents": "half_dollar",
    "dollar": "dollar",
    "dollars": "dollar",
    "$1": "dollar",
    "1_dollar": "dollar",
    "100c": "dollar",
    "unknown": "unknown",
    "": "unknown",
    "none": "unknown",
}

# error_type -> denomination -> (low_cents, high_cents)
VALUE_TABLE = {
    "Doubled Die": {
        "penny": (10000, 150000),
        "nickel": (4000, 40000),
        "dime": (8000, 80000),
        "quarter": (4000, 35000),
        "half_dollar": (6000, 50000),
        "dollar": (5000, 40000),
        "unknown": (5000, 50000),
    },
    "Die Crack / Cud": {
        "penny": (1000, 6000),
        "nickel": (1000, 5000),
        "dime": (1500, 7500),
        "quarter": (1500, 10000),
        "half_dollar": (2000, 12000),
        "dollar": (2000, 10000),
        "unknown": (1500, 7500),
    },
    "Off-Center Strike": {
        "penny": (1500, 15000),
        "nickel": (2000, 20000),
        "dime": (2500, 25000),
        "quarter": (3000, 30000),
        "half_dollar": (4000, 40000),
        "dollar": (5000, 40000),
        "unknown": (2500, 25000),
    },
    "Clipped Planchet": {
        "penny": (800, 6000),
        "nickel": (800, 7000),
        "dime": (1200, 9000),
        "quarter": (1500, 12000),
        "half_dollar": (2000, 15000),
        "dollar": (2500, 15000),
        "unknown": (1500, 12000),
    },
    "Repunched Mint Mark": {
        "penny": (1500, 15000),
        "nickel": (1000, 8000),
        "dime": (1500, 10000),
        "quarter": (1500, 12000),
        "half_dollar": (2000, 15000),
        "dollar": (2000, 12000),
        "unknown": (1500, 12000),
    },
    "No Error Detected": {
        "penny": (1, 5),
        "nickel": (5, 10),
        "dime": (10, 15),
        "quarter": (25, 50),
        "half_dollar": (50, 100),
        "dollar": (100, 200),
        "unknown": (1, 100),
    },
}

# How much of the headline range applies at each screening severity.
SEVERITY_MULTIPLIER = {"none": 1.0, "low": 0.35, "medium": 0.7, "high": 1.0}


def normalize_denomination(value: Optional[str]) -> str:
    """Map client input ("penny", "1c", "Quarter", ...) to a catalogue key."""
    if value is None:
        return "unknown"
    key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return _DENOMINATION_ALIASES.get(key, "unknown")


def severity_for(confidence: float, error_type: str) -> str:
    if error_type == "No Error Detected":
        return "none"
    if confidence >= 0.65:
        return "high"
    if confidence >= 0.45:
        return "medium"
    return "low"


def _round_cents(cents: float) -> int:
    if cents < 100:
        return max(1, int(round(cents)))
    if cents < 2000:
        return int(round(cents / 25.0)) * 25
    if cents < 100000:
        return int(round(cents / 500.0)) * 500
    return int(round(cents / 5000.0)) * 5000


def _money(cents: int) -> str:
    dollars = cents / 100.0
    if dollars >= 1000:
        return f"${dollars:,.0f}"
    if abs(dollars - round(dollars)) < 1e-9:
        return f"${int(round(dollars))}"
    return f"${dollars:.2f}"


def estimate(
    error_type: str, denomination: str = "unknown", severity: str = "medium"
) -> Optional[dict]:
    """Return a formatted value range for a screening result, or ``None``."""
    ranges = VALUE_TABLE.get(error_type)
    if not ranges:
        return None
    low, high = ranges.get(denomination) or ranges["unknown"]
    multiplier = SEVERITY_MULTIPLIER.get(severity, SEVERITY_MULTIPLIER["medium"])
    low_cents = min(_round_cents(low * multiplier), _round_cents(high * multiplier))
    high_cents = max(_round_cents(low * multiplier), _round_cents(high * multiplier))
    return {
        "min_usd": round(low_cents / 100.0, 2),
        "max_usd": round(high_cents / 100.0, 2),
        "formatted": f"{_money(low_cents)} - {_money(high_cents)}",
    }
