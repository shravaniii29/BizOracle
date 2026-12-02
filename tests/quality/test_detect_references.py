"""Cross-dataset rules: orphans, invalid references, returns, refunds and cross-dataset root causes."""

from dataclasses import replace

import pytest

import pipeline.quality.detect as detect_module
from pipeline.quality.config.fashion_retail import CONTRACT
from tests.quality.test_detect_table import TINY, only, pairs, run


# ---------- Orphans on all four mandatory links ----------

@pytest.mark.parametrize("table, row, column, value", [
    ("sales", 0, "customer_id", "C999999"),
    ("sales", 0, "product_id", "P9999"),
    ("returns", 0, "sale_id", "S0999999"),
    ("inventory", 0, "product_id", "P9999"),
])
def test_orphans_on_mandatory_links(tmp_path, table, row, column, value):
    findings, _ = run(tmp_path, [(table, row, column, value)])
    f = only(findings, "GEN_ORPHAN")
    assert pairs(f) == {(table, "GEN_ORPHAN", row + 1, column)}
    assert (f["severity"].iloc[0], f["level"].iloc[0], f["issue_category"].iloc[0], f["dimension"].iloc[0]) == \
        ("critical", "record", "orphan_record", "referential_integrity")
    assert f["observed_value"].iloc[0] == value


def test_empty_reference_is_only_a_missing_value(tmp_path):
    findings, _ = run(tmp_path, [("sales", 2, "customer_id", "")])
    assert pairs(findings) == {("sales", "GEN_MISSING_REQUIRED", 3, "customer_id")}


def test_malformed_reference_is_only_an_id_format_finding(tmp_path):
    findings, _ = run(tmp_path, [("sales", 2, "customer_id", "CX")])
    assert pairs(findings) == {("sales", "GEN_ID_FORMAT", 3, "customer_id")}


def test_links_match_on_business_id_as_well(tmp_path):
    findings, _ = run(tmp_path, [("sales", 2, "business_id", "cafe")])
    business = only(findings, "GEN_BUSINESS_ID")
    orphans = only(findings, "GEN_ORPHAN")
    assert len(business) == 1 and len(orphans) == 2                 # customer and product links
    assert not orphans["is_primary"].any()                            # secondary to the wrong business_id
    assert set(orphans["root_cause_finding_id"]) == {business["finding_id"].iloc[0]}


def test_optional_link_gives_invalid_reference(tmp_path, monkeypatch):
    """No Fashion Retail link is optional; this checks the rule with a modified contract."""
    sales = CONTRACT.table("sales")
    optional_sales = replace(
        sales,
        columns=tuple(replace(c, required=False) if c.name == "customer_id" else c for c in sales.columns),
        foreign_keys=tuple(replace(fk, mandatory=False) if fk.columns == ("customer_id",) else fk
                           for fk in sales.foreign_keys))
    modified = replace(CONTRACT, tables={**CONTRACT.tables, "sales": optional_sales})
    monkeypatch.setattr(detect_module, "get_contract", lambda business_id: modified)
    findings, _ = run(tmp_path, [("sales", 0, "customer_id", "C999999"), ("sales", 1, "customer_id", "")])
    assert pairs(findings) == {("sales", "GEN_INVALID_REFERENCE", 1, "customer_id")}   # empty optional: nothing
    f = only(findings, "GEN_INVALID_REFERENCE")
    assert (f["severity"].iloc[0], f["level"].iloc[0]) == ("medium", "cell")


# ---------- Sales against products ----------

def test_price_far_from_list_price(tmp_path):
    findings, _ = run(tmp_path, [("sales", 1, "unit_price", "199900.00"), ("sales", 1, "net_amount", "1799.10")])
    price = only(findings, "SAL_PRICE_VS_LIST")
    arith = only(findings, "SAL_LINE_ARITHMETIC")
    assert pairs(price) == {("sales", "SAL_PRICE_VS_LIST", 2, "unit_price")}
    assert price["expected_value"].iloc[0] == "999.50 to 3998.00"
    assert int(price["related_source_row"].iloc[0]) == 2 and price["related_dataset"].iloc[0] == "products"
    assert arith["root_cause_finding_id"].iloc[0] == price["finding_id"].iloc[0]


def test_legitimate_price_rise_is_not_flagged(tmp_path):
    findings, _ = run(tmp_path)          # S0000003 sells at 1.15 x list price
    assert only(findings, "SAL_PRICE_VS_LIST").empty


# ---------- Returns ----------

def test_return_before_sale_but_same_day_allowed(tmp_path):
    findings, _ = run(tmp_path, [("returns", 1, "return_date", "2026-03-04")])
    f = only(findings, "RET_AFTER_SALE")
    assert pairs(findings) == {("returns", "RET_AFTER_SALE", 2, "return_date")}
    assert f["expected_value"].iloc[0] == "on or after 2026-03-05"


def test_total_returned_quantity_uses_the_running_total(tmp_path):
    third = dict(TINY["returns"][1], return_id="R000003", return_date="2026-03-09")
    findings, _ = run(tmp_path, add={"returns": [third]})
    f = only(findings, "RET_TOTAL_QTY_NOT_ABOVE_SALE")
    assert pairs(findings) == {("returns", "RET_TOTAL_QTY_NOT_ABOVE_SALE", 3, "quantity")}   # only the excess one
    assert "add up to 3 units, more than the 2 sold" in f["description"].iloc[0]


def test_partial_returns_within_the_sold_quantity_are_fine(tmp_path):
    findings, _ = run(tmp_path)          # two returns of 1 for a sale of 2
    assert findings.empty


def test_refund_mismatch(tmp_path):
    findings, _ = run(tmp_path, [("returns", 0, "refund_amount", "950.00")])
    f = only(findings, "RET_REFUND_MATCHES_SALE")
    assert pairs(findings) == {("returns", "RET_REFUND_MATCHES_SALE", 1, "refund_amount")}
    assert f["expected_value"].iloc[0] == "999.00" and f["is_primary"].iloc[0]


def test_negative_refund_makes_mismatch_secondary(tmp_path):
    findings, _ = run(tmp_path, [("returns", 0, "refund_amount", "-999.00")])
    rng, refund = only(findings, "GEN_RANGE"), only(findings, "RET_REFUND_MATCHES_SALE")
    assert len(rng) == 1 and len(refund) == 1
    assert refund["root_cause_finding_id"].iloc[0] == rng["finding_id"].iloc[0]


def test_refund_checks_are_postponed_when_the_sale_has_problems(tmp_path):
    findings, summary = run(tmp_path, [("sales", 0, "quantity", "145"), ("returns", 0, "refund_amount", "950.00")])
    assert only(findings, "RET_REFUND_MATCHES_SALE").empty
    assert only(findings, "RET_TOTAL_QTY_NOT_ABOVE_SALE").empty
    postponed = summary["datasets"]["returns"]["postponed_to_post_cleaning_validation"]
    assert postponed == {"RET_REFUND_MATCHES_SALE": 2, "RET_TOTAL_QTY_NOT_ABOVE_SALE": 1}


def test_orphan_returns_skip_return_checks(tmp_path):
    findings, _ = run(tmp_path, [("returns", 0, "sale_id", "S0999999"), ("returns", 0, "refund_amount", "1.00"),
                                 ("returns", 0, "return_date", "2026-01-01")])
    assert pairs(findings) == {("returns", "GEN_ORPHAN", 1, "sale_id")}


def test_ambiguous_dates_make_return_checks_not_checkable(tmp_path):
    findings, summary = run(tmp_path, [("returns", 1, "return_date", "03/08/2026")])
    assert pairs(findings) == {("returns", "GEN_DATE_AMBIGUOUS", 2, "return_date")}
    reasons = {x["rule_id"]: x["count"] for x in summary["datasets"]["returns"]["not_checkable"]}
    assert reasons["RET_AFTER_SALE"] == 1 and reasons["RET_TOTAL_QTY_NOT_ABOVE_SALE"] == 1


def test_ambiguous_sale_date_makes_return_after_sale_not_checkable(tmp_path):
    findings, summary = run(tmp_path, [("sales", 0, "order_date", "05/03/2026"), ("sales", 1, "order_date", "05/03/2026")])
    assert only(findings, "RET_AFTER_SALE").empty
    reasons = {x["rule_id"]: x["count"] for x in summary["datasets"]["returns"]["not_checkable"]}
    assert reasons["RET_AFTER_SALE"] == 2


# ---------- Records that cannot be checked are counted, never passed silently ----------

def _not_checkable(summary, dataset):
    return {(x["rule_id"], x["reason"]): x["count"] for x in summary["datasets"][dataset]["not_checkable"]}


def test_malformed_and_empty_links_are_not_checkable(tmp_path):
    findings, summary = run(tmp_path, [("returns", 0, "sale_id", "s0000001"), ("returns", 1, "sale_id", "")])
    assert pairs(findings) == {("returns", "GEN_ID_FORMAT", 1, "sale_id"),
                               ("returns", "GEN_MISSING_REQUIRED", 2, "sale_id")}
    reasons = _not_checkable(summary, "returns")
    assert reasons[("GEN_ORPHAN", "link value malformed")] == 1
    assert reasons[("GEN_ORPHAN", "link value empty")] == 1


def test_price_check_is_postponed_when_the_product_list_price_has_a_finding(tmp_path):
    # P0001's list_price 99.00 is below its cost (PRD_COST_BELOW_PRICE). Its sales (999 and 1149) are
    # ~10x that list price: blaming the sales would be wrong, so the price check waits for cleaning.
    findings, summary = run(tmp_path, [("products", 0, "list_price", "99.00")])
    assert pairs(findings) == {("products", "PRD_COST_BELOW_PRICE", 1, None)}
    assert summary["datasets"]["sales"]["postponed_to_post_cleaning_validation"]["SAL_PRICE_VS_LIST"] == 2


def test_unreadable_unit_price_is_not_checkable_for_the_price_rule(tmp_path):
    findings, summary = run(tmp_path, [("sales", 2, "unit_price", "abc")])
    assert ("sales", "GEN_NUMBER_INVALID", 3, "unit_price") in pairs(findings)
    assert _not_checkable(summary, "sales")[("SAL_PRICE_VS_LIST", "unit_price unreadable")] == 1
