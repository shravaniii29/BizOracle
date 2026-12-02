"""Cleaning rules (Stage 2.3): the catalogue, how every detection rule is handled, and the pure
correction functions.

Nothing here reads or writes files. The engine (clean.py) applies these rules record by record;
every change it makes refers to a detection finding (finding_id) and to one rule below.

Actions (contracts.CleaningAction):
    corrected           value fixed, record kept
    flagged             record kept, value kept or emptied, rule listed in dq_flags
    quarantined         whole record moved to quarantine with its raw values (no partial corrections)
    removed_duplicate   exact duplicate copy dropped; its primary (earliest source_row) is kept

The correction functions return the corrected value, or None when any condition is not met
exactly. They never guess: no fuzzy matching, no imputation, no statistics.
"""

import math
import re
from dataclasses import dataclass

import pandas as pd

from pipeline.quality.contracts import GENERIC_RULES, BusinessContract, CleaningAction
from pipeline.quality.parsers import LINE_BREAKS

CORRECT = CleaningAction.CORRECT.value
FLAG = CleaningAction.FLAG.value
QUARANTINE = CleaningAction.QUARANTINE.value
REMOVE = CleaningAction.REMOVE.value


@dataclass(frozen=True)
class CleaningRule:
    rule_id: str
    action: str           # the rule's action; "quarantined" rules with an optional variant say so
    description: str


# In priority order: the first quarantine reason of a record (by this order) names its log entry.
CLEANING_RULES = (
    CleaningRule("CLN_DUP_EXACT", REMOVE, "Exact duplicate copy dropped; its primary (earliest source_row) is kept"),
    CleaningRule("CLN_DUP_CONFLICT", QUARANTINE, "Every record of a key whose records differ (D9)"),
    CleaningRule("CLN_BUSINESS_ID", QUARANTINE, "Record belongs to another business"),
    CleaningRule("CLN_ORPHAN", QUARANTINE, "Mandatory link has no parent record"),
    CleaningRule("CLN_PARENT_QUARANTINED", QUARANTINE, "A mandatory parent record is quarantined (D7)"),
    CleaningRule("CLN_MISSING_OTHER", QUARANTINE, "Required value or key part is empty and cannot be supplied"),
    CleaningRule("CLN_ID_FORMAT", QUARANTINE,
                 "Malformed identifier: quarantined if a key or mandatory link, otherwise flagged"),
    CleaningRule("CLN_DATE_UNRESOLVED", QUARANTINE, "Ambiguous date that no same-group evidence resolves"),
    CleaningRule("CLN_DATE_INVALID", QUARANTINE, "Not a date: quarantined if required, otherwise flagged and emptied"),
    CleaningRule("CLN_NUMBER_INVALID", QUARANTINE,
                 "Not a number: quarantined if required, otherwise flagged and emptied"),
    CleaningRule("CLN_BOOLEAN_INVALID", QUARANTINE,
                 "Not true/false: quarantined if required, otherwise flagged and emptied"),
    CleaningRule("CLN_RANGE_OTHER", QUARANTINE, "Out of range and no approved correction applies"),
    CleaningRule("CLN_ARITH_OTHER", QUARANTINE, "Line arithmetic still fails after the approved corrections"),
    CleaningRule("CLN_DATE_ISO", CORRECT, "Readable non-ISO date written as ISO YYYY-MM-DD"),
    CleaningRule("CLN_DATE_SIBLING", CORRECT, "Ambiguous date resolved by the other kept lines of the same group (D4)"),
    CleaningRule("CLN_NUMBER", CORRECT, "Number written as text converted (Rs., INR, separators, spaces)"),
    CleaningRule("CLN_CATEGORY", CORRECT, "Category spelling variant or approved alias set to its standard label"),
    CleaningRule("CLN_PRICE_X100", CORRECT, "Unit price divided by the approved factor (D2)"),
    CleaningRule("CLN_QTY_FROM_ARITHMETIC", CORRECT, "Quantity set to (net + discount) / unit_price (D1)"),
    CleaningRule("CLN_REFUND_SIGN", CORRECT, "Negative refund made positive when it equals the expected refund (D3)"),
    CleaningRule("CLN_CATEGORY_UNKNOWN", FLAG, "Unknown category value emptied; the original is kept in the log (D10)"),
    CleaningRule("CLN_MISSING_KEEP", FLAG, "Approved column kept empty and flagged; never inferred (D5, D6)"),
    CleaningRule("CLN_INVALID_REF", FLAG, "Optional link without a parent emptied and flagged"),
    CleaningRule("CLN_PRICE_OTHER", FLAG, "Unit price outside the list-price range with no approved correction"),
    CleaningRule("CLN_FLAG_ONLY", FLAG, "Finding kept visible for post-cleaning validation; value unchanged"),
    CleaningRule("CLN_DATASET", FLAG, "Dataset-level finding (an extra column, not carried to processed data)"),
)
CLEANING_RULES_BY_ID = {r.rule_id: r for r in CLEANING_RULES}
RULE_ORDER = {r.rule_id: i for i, r in enumerate(CLEANING_RULES)}

# How each detection rule is handled (see clean.py for each handling):
#   refuse            cleaning stops before writing anything
#   dataset_flag      dataset-level flag (CLN_DATASET)
#   remove            exact duplicate copy removed (CLN_DUP_EXACT)
#   conflict          every record of the key quarantined (CLN_DUP_CONFLICT)
#   quarantine        record quarantined (QUARANTINE_RULE_FOR)
#   missing           approved column: kept empty and flagged; otherwise quarantined
#   id_format         key or mandatory link: quarantined; otherwise flagged (value kept)
#   convert           readable value converted (CONVERSIONS)
#   ambiguous_date    resolved from the same group (D4) where configured; otherwise quarantined
#   invalid_value     required: quarantined; optional: flagged and emptied (INVALID_RULE_FOR)
#   unknown_category  flagged and emptied (D10)
#   invalid_reference optional link emptied and flagged
#   range             D1 / D3 where configured; otherwise quarantined
#   arithmetic        resolved by D1 / D2; otherwise quarantined
#   price_ratio       resolved by D2; otherwise flagged
#   refund_match      resolved by D3; otherwise flagged
#   flag              flagged, value kept (CLN_FLAG_ONLY)
HANDLING = {
    "DS_MISSING_COLUMN": "refuse",
    "DS_UNEXPECTED_COLUMN": "dataset_flag",
    "GEN_BUSINESS_ID": "quarantine",
    "GEN_KEY_MISSING": "quarantine",
    "GEN_MISSING_REQUIRED": "missing",
    "GEN_ID_FORMAT": "id_format",
    "GEN_DATE_NONSTANDARD": "convert",
    "GEN_DATE_AMBIGUOUS": "ambiguous_date",
    "GEN_DATE_INVALID": "invalid_value",
    "GEN_DATE_OUTSIDE_WINDOW": "flag",
    "GEN_NUMBER_NONSTANDARD": "convert",
    "GEN_NUMBER_INVALID": "invalid_value",
    "GEN_BOOLEAN_INVALID": "invalid_value",
    "GEN_CATEGORY_VARIANT": "convert",
    "GEN_CATEGORY_UNKNOWN": "unknown_category",
    "GEN_RANGE": "range",
    "GEN_DUPLICATE_EXACT": "remove",
    "GEN_DUPLICATE_CONFLICT": "conflict",
    "GEN_ORPHAN": "quarantine",
    "GEN_INVALID_REFERENCE": "invalid_reference",
    "SAL_LINE_ARITHMETIC": "arithmetic",
    "SAL_PRICE_VS_LIST": "price_ratio",
    "SAL_ORDER_SAME_DATE": "flag",
    "RET_AFTER_SALE": "flag",
    "RET_TOTAL_QTY_NOT_ABOVE_SALE": "flag",
    "RET_REFUND_MATCHES_SALE": "refund_match",
    "INV_BALANCE": "flag",
    "INV_STOCKOUT_FLAG": "flag",
    "INV_CARRY_FORWARD": "flag",
    "PRD_COST_BELOW_PRICE": "flag",
    "PRD_SUBCATEGORY_IN_CATEGORY": "flag",
    "EXP_AMOUNT_TYPICAL": "flag",
    "MKT_CLICKS_LE_IMPRESSIONS": "flag",
    "MKT_CHANNEL_MATCHES_CAMPAIGN": "flag",
}
HANDLINGS = {"refuse", "dataset_flag", "remove", "conflict", "quarantine", "missing", "id_format", "convert",
             "ambiguous_date", "invalid_value", "unknown_category", "invalid_reference", "range", "arithmetic",
             "price_ratio", "refund_match", "flag"}
CONVERSIONS = {"GEN_DATE_NONSTANDARD": "CLN_DATE_ISO", "GEN_NUMBER_NONSTANDARD": "CLN_NUMBER",
               "GEN_CATEGORY_VARIANT": "CLN_CATEGORY"}
QUARANTINE_RULE_FOR = {"GEN_BUSINESS_ID": "CLN_BUSINESS_ID", "GEN_KEY_MISSING": "CLN_MISSING_OTHER",
                       "GEN_ORPHAN": "CLN_ORPHAN"}
INVALID_RULE_FOR = {"GEN_DATE_INVALID": "CLN_DATE_INVALID", "GEN_NUMBER_INVALID": "CLN_NUMBER_INVALID",
                    "GEN_BOOLEAN_INVALID": "CLN_BOOLEAN_INVALID"}
# Findings resolved by a value correction do not make their columns "unclean" for other corrections.
RESOLVED_BY_CORRECTION = {"convert", "arithmetic", "refund_match"}


def check_coverage(contract: BusinessContract) -> list[str]:
    """Every detection rule of the contract must have a cleaning handling (and every handling exist)."""
    problems = []
    rules = [r.rule_id for r in GENERIC_RULES] + [r.rule_id for t in contract.tables.values() for r in t.rules]
    for rule_id in rules:
        if rule_id not in HANDLING:
            problems.append(f"detection rule {rule_id} has no cleaning handling")
        elif HANDLING[rule_id] not in HANDLINGS:
            problems.append(f"detection rule {rule_id} has an unknown handling '{HANDLING[rule_id]}'")
    return problems


# ---------- pure correction functions ----------

def _number(value) -> float | None:
    """A finite float, or None for missing / NaN / infinite values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def close(a: float, b: float, tolerance: float) -> bool:
    """Equal within the money tolerance (a tiny epsilon absorbs float representation)."""
    return abs(a - b) <= tolerance + 1e-9


def derive_quantity(net, discount, unit_price, observed, low, high, tolerance) -> int | None:
    """D1: q = (net + discount) / unit_price. Returned only when q is a whole number with
    low <= q <= high, q x unit_price - discount = net within the tolerance and, for a negative
    observed quantity, q equals its absolute value."""
    net, discount, unit_price, observed = (_number(v) for v in (net, discount, unit_price, observed))
    if None in (net, discount, unit_price) or unit_price <= 0:
        return None
    q = round((net + discount) / unit_price)
    if not low <= q <= high:
        return None
    if not close(q * unit_price - discount, net, tolerance):
        return None
    if observed is not None and observed < 0 and q != -observed:
        return None
    return int(q)


def scaled_price(unit_price, quantity, discount, net, list_price, factor, ratio_range, tolerance) -> float | None:
    """D2: unit_price / factor. Returned only when (a) the result is a whole number of paise,
    (b) it is within ratio_range x list_price and (c) quantity x result - discount = net."""
    unit_price, quantity, discount, net, list_price = (
        _number(v) for v in (unit_price, quantity, discount, net, list_price))
    if None in (unit_price, quantity, discount, net, list_price) or list_price <= 0 or quantity <= 0:
        return None
    new = unit_price / factor
    if abs(new - round(new, 2)) > 1e-9:
        return None
    new = round(new, 2)
    low, high = ratio_range
    if not low <= new / list_price <= high:
        return None
    if not close(quantity * new - discount, net, tolerance):
        return None
    return new


def expected_refund(sale_net, returned, sold) -> float | None:
    sale_net, returned, sold = (_number(v) for v in (sale_net, returned, sold))
    if None in (sale_net, returned, sold) or sold <= 0 or returned <= 0:
        return None
    return round(sale_net * returned / sold, 2)


def fixed_refund(refund, returned, sold, sale_net, tolerance) -> float | None:
    """D3: -refund, only when refund is negative and its absolute value equals the expected refund
    (sale net x returned / sold, rounded to 2 decimals) within the tolerance."""
    refund = _number(refund)
    expected = expected_refund(sale_net, returned, sold)
    if refund is None or expected is None or refund >= 0:
        return None
    return -refund if close(-refund, expected, tolerance) else None


_H = "[^\\S" + re.escape(LINE_BREAKS) + "]*"      # horizontal whitespace only (as in parsers.py)
_NUMERIC_DATE = re.compile(_H + r"([0-9]{1,2})([/-])([0-9]{1,2})\2([0-9]{4})" + _H)


def _valid(year: int, month: int, day: int):
    try:
        return pd.Timestamp(year=year, month=month, day=day)
    except ValueError:
        return None


def date_readings(text) -> set:
    """The valid calendar dates a numeric date such as 05/03/2026 can mean (day-first and
    month-first). Same strict form as parsers.parse_date: no line breaks, ASCII digits."""
    if not isinstance(text, str):
        return set()
    match = _NUMERIC_DATE.fullmatch(text)
    if match is None:
        return set()
    first, second, year = int(match.group(1)), int(match.group(3)), int(match.group(4))
    return {d for d in (_valid(year, second, first), _valid(year, first, second)) if d is not None}


def resolve_from_group(text, group_dates: set):
    """D4: the date, when the value is ambiguous (two different readings) and the other kept
    records of its group have exactly one readable date, which is one of the two readings."""
    readings = date_readings(text)
    if len(readings) != 2 or len(group_dates) != 1:
        return None
    (date,) = group_dates
    return date if date in readings else None
