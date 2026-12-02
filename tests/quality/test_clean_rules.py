"""Cleaning rules (Stage 2.3): coverage of every detection rule, and the pure correction functions
with each of their refusal conditions."""

import dataclasses
from pathlib import Path

import pandas as pd
import pytest

from pipeline.quality import clean_rules as R
from pipeline.quality.config.fashion_retail import CONTRACT
from pipeline.quality.contracts import GENERIC_RULES, CleaningAction, RuleSpec

TOL = 0.01


# ---------- catalogue and coverage ----------

def test_every_detection_rule_has_a_cleaning_handling():
    assert R.check_coverage(CONTRACT) == []
    detection_rules = {r.rule_id for r in GENERIC_RULES} | {r.rule_id for t in CONTRACT.tables.values() for r in t.rules}
    assert len(detection_rules) == 34
    assert detection_rules == set(R.HANDLING)
    assert set(R.HANDLING.values()) <= R.HANDLINGS


def test_a_new_detection_rule_without_handling_is_reported():
    table = CONTRACT.table("sales")
    model = table.rules[0]
    extra = RuleSpec("SAL_NEW_RULE", model.dimension, "new", ("quantity",), issue_category=model.issue_category,
                     severity=model.severity, level=model.level)
    tables = dict(CONTRACT.tables, sales=dataclasses.replace(table, rules=table.rules + (extra,)))
    assert R.check_coverage(dataclasses.replace(CONTRACT, tables=tables)) == \
        ["detection rule SAL_NEW_RULE has no cleaning handling"]


def test_named_cleaning_rules_exist_and_actions_are_valid():
    named = set(R.CONVERSIONS.values()) | set(R.QUARANTINE_RULE_FOR.values()) | set(R.INVALID_RULE_FOR.values())
    assert named <= set(R.CLEANING_RULES_BY_ID)
    assert {r.action for r in R.CLEANING_RULES} <= {a.value for a in CleaningAction}
    assert len(R.CLEANING_RULES_BY_ID) == len(R.CLEANING_RULES) == len(R.RULE_ORDER)
    approved = {"CLN_DUP_EXACT", "CLN_DUP_CONFLICT", "CLN_DATE_ISO", "CLN_DATE_SIBLING", "CLN_DATE_UNRESOLVED",
                "CLN_DATE_INVALID", "CLN_NUMBER", "CLN_NUMBER_INVALID", "CLN_CATEGORY", "CLN_CATEGORY_UNKNOWN",
                "CLN_QTY_FROM_ARITHMETIC", "CLN_PRICE_X100", "CLN_REFUND_SIGN", "CLN_RANGE_OTHER", "CLN_ARITH_OTHER",
                "CLN_PRICE_OTHER", "CLN_MISSING_KEEP", "CLN_MISSING_OTHER", "CLN_ORPHAN", "CLN_INVALID_REF",
                "CLN_PARENT_QUARANTINED", "CLN_BUSINESS_ID", "CLN_FLAG_ONLY", "CLN_ID_FORMAT"}
    assert approved <= set(R.CLEANING_RULES_BY_ID)          # the approved rule matrix, plus two gap-fillers
    assert set(R.CLEANING_RULES_BY_ID) - approved == {"CLN_BOOLEAN_INVALID", "CLN_DATASET"}


def test_vendors_are_never_inferred_by_cleaning():
    """The contract's description->vendor mapping (empty, detection only) is never used by cleaning."""
    root = Path(R.__file__).parent
    for name in ("clean.py", "clean_rules.py", "clean_log.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "vendor_by_description" not in text and "VENDOR_BY_DESCRIPTION" not in text


def test_approved_switches_in_the_contract():
    c = CONTRACT.cleaning
    assert (c.quantity_from_arithmetic.table, c.quantity_from_arithmetic.quantity) == ("sales", "quantity")
    assert (c.price_scale.factor, c.price_scale.list_table, c.price_scale.list_price) == (100.0, "products", "list_price")
    assert (c.refund_sign.table, c.refund_sign.refund, c.refund_sign.sale_table) == ("returns", "refund_amount", "sales")
    assert (c.group_dates.table, c.group_dates.date_column, c.group_dates.group_column) == ("sales", "order_date", "order_id")
    assert set(c.keep_when_missing) == {("sales", "customer_id"), ("sales", "payment_method"),
                                        ("products", "subcategory"), ("expenses", "vendor")}
    assert dict(CONTRACT.vocabularies["city"].aliases) == {"Bombay": "Mumbai", "Bangalore": "Bengaluru"}
    assert tuple(CONTRACT.thresholds["unit_price_to_list_price_range"]) == (0.5, 2.0)


# ---------- D1: quantity from the line arithmetic ----------

@pytest.mark.parametrize("net,discount,price,observed,expected", [
    (2899.00, 0.00, 2899.00, -1, 1),         # negative quantity: |q| agrees
    (3599.00, 0.00, 3599.00, 143, 1),        # far too large
    (1798.20, 199.80, 999.00, 0, 2),         # with a discount
    (9990.00, 0.00, 999.00, 11, 10),         # the maximum
    (1998.01, 0.00, 999.00, -2, 2),          # within the money tolerance
])
def test_d1_derives_the_whole_quantity(net, discount, price, observed, expected):
    assert R.derive_quantity(net, discount, price, observed, 1, 10, TOL) == expected


@pytest.mark.parametrize("net,discount,price,observed,why", [
    (1500.00, 0.00, 999.00, 15, "not a whole number"),
    (10989.00, 0.00, 999.00, 50, "q = 11 is above the maximum"),
    (0.00, 0.00, 999.00, -5, "q = 0 is below the minimum"),
    (1998.03, 0.00, 999.00, 20, "outside the money tolerance"),
    (1998.00, 0.00, 0.00, 20, "price zero"),
    (1998.00, 0.00, -999.00, 20, "price negative"),
    (None, 0.00, 999.00, 20, "net missing"),
    (1998.00, float("nan"), 999.00, 20, "discount missing"),
    (1998.00, 0.00, 999.00, -3, "negative quantity whose absolute value differs from q"),
])
def test_d1_refuses(net, discount, price, observed, why):
    assert R.derive_quantity(net, discount, price, observed, 1, 10, TOL) is None, why


# ---------- D2: unit price / 100 ----------

def test_d2_divides_when_both_conditions_hold():
    assert R.scaled_price(69900.00, 1, 209.70, 489.30, 699.00, 100, (0.5, 2.0), TOL) == 699.00
    assert R.scaled_price(114900.00, 1, 0.00, 1149.00, 999.00, 100, (0.5, 2.0), TOL) == 1149.00   # ratio 1.15


@pytest.mark.parametrize("args,why", [
    ((299700.00, 2, 0.00, 5994.00, 999.00), "arithmetic holds after dividing, ratio 3.0 does not"),
    ((99900.00, 2, 5.00, 1998.00, 999.00), "ratio holds after dividing, arithmetic does not"),
    ((99950.50, 1, 0.00, 999.51, 999.00), "result is not a whole number of paise"),
    ((99900.00, 2, 0.00, 1998.00, 0.0), "list price not positive"),
    ((99900.00, None, 0.00, 1998.00, 999.00), "quantity missing"),
    ((99900.00, 2, 0.00, 1998.00, float("nan")), "list price missing"),
])
def test_d2_refuses(args, why):
    assert R.scaled_price(*args, 100, (0.5, 2.0), TOL) is None, why


# ---------- D3: refund sign ----------

@pytest.mark.parametrize("refund,returned,sold,net,expected", [
    (-2699.00, 1, 1, 2699.00, 2699.00),
    (-999.00, 1, 2, 1998.00, 999.00),
    (-1199.40, 2, 3, 1799.10, 1199.40),
])
def test_d3_fixes_the_sign(refund, returned, sold, net, expected):
    assert R.fixed_refund(refund, returned, sold, net, TOL) == pytest.approx(expected)


@pytest.mark.parametrize("args,why", [
    ((999.00, 1, 2, 1998.00), "already positive"),
    ((-500.00, 1, 2, 1998.00), "absolute value differs from the expected refund"),
    ((-999.00, 1, 0, 1998.00), "sold quantity zero"),
    ((-999.00, None, 2, 1998.00), "returned quantity missing"),
    ((None, 1, 2, 1998.00), "refund missing"),
])
def test_d3_refuses(args, why):
    assert R.fixed_refund(*args, TOL) is None, why


# ---------- D4: dates from the same group ----------

def test_date_readings():
    both = {pd.Timestamp("2026-03-05"), pd.Timestamp("2026-05-03")}
    assert R.date_readings("05/03/2026") == both
    assert R.date_readings(" 05-03-2026 ") == both
    assert R.date_readings("13/03/2026") == {pd.Timestamp("2026-03-13")}
    assert R.date_readings("05/03/2026\n") == set()          # a line break is never read (parser policy)
    assert R.date_readings("05/03-2026") == set()
    assert R.date_readings(None) == set()


def test_group_resolution():
    one = {pd.Timestamp("2026-03-05")}
    assert R.resolve_from_group("05/03/2026", one) == pd.Timestamp("2026-03-05")      # day-first reading
    assert R.resolve_from_group("03/05/2026", one) == pd.Timestamp("2026-03-05")      # month-first reading
    assert R.resolve_from_group("05/03/2026", {pd.Timestamp("2026-03-07")}) is None   # matches neither
    assert R.resolve_from_group("05/03/2026", one | {pd.Timestamp("2026-05-03")}) is None   # lines disagree
    assert R.resolve_from_group("05/03/2026", set()) is None                          # no other line
    assert R.resolve_from_group("13/03/2026", {pd.Timestamp("2026-03-13")}) is None   # not ambiguous


def test_tolerance_comparison():
    assert R.close(1.00, 1.01, 0.01) and not R.close(1.00, 1.02, 0.01)
