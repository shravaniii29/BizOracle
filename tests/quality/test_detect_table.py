"""Single-table rules: each fires on its example and stays quiet on legitimate data.

Every test starts from TINY, a small, fully consistent Fashion Retail dataset that must
produce no findings at all, changes one thing, and checks exactly what is reported.
The helpers in this file are also used by the other detection test files.
"""

import copy
import csv

import pandas as pd
import pytest

from pipeline.quality.config.fashion_retail import CONTRACT
from pipeline.quality.detect import detect_business
from pipeline.quality.findings import PickleFormat

B = "fashion_retail"

TINY = {
    "products": [
        dict(product_id="P0001", sku="FR-TOP-0001", name="Classic Shirt - Navy", category="Tops",
             subcategory="Shirt", unit_cost="400.00", list_price="999.00"),
        dict(product_id="P0002", sku="FR-DRE-0002", name="Floral Midi Dress - Rose", category="Dresses",
             subcategory="Midi Dress", unit_cost="800.00", list_price="1999.00"),
    ],
    "customers": [
        dict(customer_id="C000001", signup_date="2025-01-10", city="Mumbai", age_band="25-34",
             loyalty_tier="Gold", acquisition_channel="email"),
        dict(customer_id="C000002", signup_date="2026-02-01", city="New Delhi", age_band="",
             loyalty_tier="Silver", acquisition_channel="instagram"),
        dict(customer_id="C000003", signup_date="2024-06-30", city="", age_band="18-24",
             loyalty_tier="Bronze", acquisition_channel="referral"),
    ],
    "sales": [
        dict(sale_id="S0000001", order_id="O0000001", order_date="2026-03-05", customer_id="C000001",
             product_id="P0001", quantity="2", unit_price="999.00", discount_amount="0.00",
             net_amount="1998.00", channel="store", payment_method="upi"),
        dict(sale_id="S0000002", order_id="O0000001", order_date="2026-03-05", customer_id="C000001",
             product_id="P0002", quantity="1", unit_price="1999.00", discount_amount="199.90",
             net_amount="1799.10", channel="store", payment_method="upi"),
        # 15% price rise: ratio 1.15 is legitimate business pricing
        dict(sale_id="S0000003", order_id="O0000002", order_date="2026-03-06", customer_id="C000002",
             product_id="P0001", quantity="1", unit_price="1149.00", discount_amount="0.00",
             net_amount="1149.00", channel="online", payment_method="card"),
        # High-value but consistent sale
        dict(sale_id="S0000004", order_id="O0000003", order_date="2026-06-30", customer_id="C000003",
             product_id="P0002", quantity="10", unit_price="1999.00", discount_amount="0.00",
             net_amount="19990.00", channel="online", payment_method="cod"),
    ],
    "returns": [
        # Same-day return, then a second partial return: 1 + 1 <= 2 sold
        dict(return_id="R000001", sale_id="S0000001", return_date="2026-03-05", quantity="1",
             refund_amount="999.00", reason="size_issue"),
        dict(return_id="R000002", sale_id="S0000001", return_date="2026-03-08", quantity="1",
             refund_amount="999.00", reason="changed_mind"),
    ],
    "inventory": [
        dict(snapshot_date="2026-03-05", product_id="P0001", opening_stock="10", units_received="0",
             units_returned="0", units_sold="2", closing_stock="8", reorder_point="3", is_stockout="False"),
        dict(snapshot_date="2026-03-06", product_id="P0001", opening_stock="8", units_received="5",
             units_returned="1", units_sold="1", closing_stock="13", reorder_point="3", is_stockout="False"),
        dict(snapshot_date="2026-03-05", product_id="P0002", opening_stock="1", units_received="0",
             units_returned="0", units_sold="1", closing_stock="0", reorder_point="2", is_stockout="True"),
        # A gap (03-06 missing for P0002) must not produce a finding
        dict(snapshot_date="2026-03-07", product_id="P0002", opening_stock="4", units_received="0",
             units_returned="0", units_sold="0", closing_stock="4", reorder_point="2", is_stockout="False"),
    ],
    "expenses": [
        *[dict(expense_id=f"E{i:05d}", expense_date=f"2026-03-{i:02d}", category="logistics",
               vendor="BlueDart Logistics", amount=amount, description="Online order shipping")
          for i, amount in enumerate(("21000.00", "25000.00", "23000.00", "27000.00", "24000.00", "26000.00"),
                                     start=1)],
        dict(expense_id="E00007", expense_date="2026-05-10", category="utilities", vendor="MSEB Power",
             amount="492000.00", description="Electricity and water"),
        dict(expense_id="E00008", expense_date="2026-03-15", category="other", vendor="PrintHub",
             amount="45000.00", description="Signage and printing"),
    ],
    "marketing": [
        dict(spend_id="M00001", spend_date="2026-03-05", channel="paid_social",
             campaign="paid_social_mar_retargeting", spend="40000.00", impressions="233000", clicks="2100"),
        dict(spend_id="M00002", spend_date="2026-03-05", channel="search_ads",
             campaign="search_ads_mar_brand_search", spend="20000.00", impressions="66000", clicks="2000"),
    ],
}


def write_dataset(data_dir, tables, drop_columns=None, extra_columns=None):
    folder = data_dir / "raw" / B
    folder.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        header = list(CONTRACT.table(name).column_names)
        header = [c for c in header if c not in (drop_columns or {}).get(name, ())]
        header += list((extra_columns or {}).get(name, ()))
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            for record in records:
                full = {"business_id": B, **record}
                writer.writerow([full.get(c, "x") for c in header])
    return data_dir


def run(tmp_path, changes=(), add=None, remove=None, chunk_size=2, drop_columns=None, extra_columns=None,
        tables=None):
    """Write TINY with changes [(table, row, column, value)], added and removed rows; detect; return findings."""
    data = copy.deepcopy(tables or TINY)
    for table, row, column, value in changes:
        data[table][row][column] = value
    for table, records in (add or {}).items():
        data[table].extend(records)
    for table, positions in (remove or {}).items():
        data[table] = [r for i, r in enumerate(data[table]) if i not in positions]
    data_dir = write_dataset(tmp_path / "data", data, drop_columns, extra_columns)
    result = detect_business(B, data_dir, chunk_size=chunk_size, part_format=PickleFormat())
    findings = PickleFormat.read(result.findings_path)
    return findings, result.summary


def only(findings, rule_id, dataset=None):
    f = findings[findings["rule_id"] == rule_id]
    return f if dataset is None else f[f["dataset"] == dataset]


def pairs(findings):
    """{(dataset, rule_id, source_row, column)} for compact assertions."""
    return {(r.dataset, r.rule_id, int(r.source_row) if pd.notna(r.source_row) else None, r.column)
            for r in findings.itertuples()}


# ---------- The clean dataset ----------

def test_consistent_dataset_has_no_findings(tmp_path):
    findings, summary = run(tmp_path)
    assert findings.empty, findings[["finding_id", "description"]].to_string()
    assert summary["totals"] == {"findings": 0, "primary": 0, "secondary": 0}
    # Expense categories with too few values are reported as not checked, not as problems.
    reasons = {x["reason"] for x in summary["datasets"]["expenses"]["not_checkable"]}
    assert "category 'utilities': insufficient observations (n=1)" in reasons
    assert "category 'other' excluded" in reasons


# ---------- Missing values ----------

def test_optional_fields_produce_no_findings(tmp_path):
    findings, _ = run(tmp_path, [("customers", 0, "city", ""), ("customers", 0, "age_band", "  ")])
    assert findings.empty


@pytest.mark.parametrize("table, row, column, severity", [
    ("customers", 0, "loyalty_tier", "medium"),
    ("sales", 0, "payment_method", "medium"),
    ("sales", 0, "customer_id", "high"),           # reference column
    ("sales", 0, "order_date", "high"),            # date
    ("expenses", 0, "vendor", "medium"),
    ("products", 0, "subcategory", "medium"),
])
def test_required_fields_missing(tmp_path, table, row, column, severity):
    findings, _ = run(tmp_path, [(table, row, column, "")])
    f = only(findings, "GEN_MISSING_REQUIRED")
    assert pairs(f) == {(table, "GEN_MISSING_REQUIRED", row + 1, column)}
    assert f["severity"].iloc[0] == severity and f["issue_category"].iloc[0] == "missing_value"
    assert only(findings, "GEN_ORPHAN").empty                       # empty reference is not an orphan


def test_missing_key_is_one_record_finding(tmp_path):
    findings, _ = run(tmp_path, [("expenses", 1, "expense_id", "")])
    assert pairs(findings) == {("expenses", "GEN_KEY_MISSING", 2, None)}
    assert findings["severity"].iloc[0] == "critical"


# ---------- Formats ----------

def test_identifier_formats_are_not_trimmed(tmp_path):
    findings, _ = run(tmp_path, [("products", 0, "sku", "FR-TOP-1"), ("marketing", 0, "spend_id", " M00001")])
    assert pairs(only(findings, "GEN_ID_FORMAT")) == {("products", "GEN_ID_FORMAT", 1, "sku"),
                                                      ("marketing", "GEN_ID_FORMAT", 1, "spend_id")}


def test_dates_nonstandard_ambiguous_invalid(tmp_path):
    findings, summary = run(tmp_path, [("expenses", 0, "expense_date", "01/03/2026"),      # ambiguous
                                       ("expenses", 1, "expense_date", "Mar 02, 2026"),    # nonstandard
                                       ("expenses", 2, "expense_date", "13/03/2026"),      # only day-first valid
                                       ("expenses", 3, "expense_date", "2026-02-30")])     # impossible
    assert pairs(findings) == {("expenses", "GEN_DATE_AMBIGUOUS", 1, "expense_date"),
                               ("expenses", "GEN_DATE_NONSTANDARD", 2, "expense_date"),
                               ("expenses", "GEN_DATE_NONSTANDARD", 3, "expense_date"),
                               ("expenses", "GEN_DATE_INVALID", 4, "expense_date")}
    by_rule = findings.set_index("rule_id")
    assert by_rule.loc["GEN_DATE_AMBIGUOUS", "expected_value"] is None              # no date chosen
    assert by_rule.loc["GEN_DATE_AMBIGUOUS", "severity"] == "medium"
    assert set(findings.loc[findings["rule_id"] == "GEN_DATE_NONSTANDARD", "expected_value"]) == \
        {"2026-03-02", "2026-03-13"}
    evidence = summary["datasets"]["expenses"]["date_order_evidence_reported_only"]["expense_date"]
    assert evidence["ambiguous"] == 1 and evidence["only_day_first_valid"] == 1


def test_numbers_nonstandard_and_invalid(tmp_path):
    findings, _ = run(tmp_path, [("expenses", 0, "amount", "Rs. 21,000"), ("expenses", 1, "amount", "abc"),
                                 ("inventory", 0, "reorder_point", "3.5")])
    assert pairs(findings) == {("expenses", "GEN_NUMBER_NONSTANDARD", 1, "amount"),
                               ("expenses", "GEN_NUMBER_INVALID", 2, "amount"),
                               ("inventory", "GEN_NUMBER_INVALID", 1, "reorder_point")}
    assert only(findings, "GEN_NUMBER_NONSTANDARD")["expected_value"].iloc[0] == "21000.00"


def test_booleans(tmp_path):
    findings, _ = run(tmp_path, [("inventory", 0, "is_stockout", "FALSE"), ("inventory", 1, "is_stockout", "no")])
    assert pairs(findings) == {("inventory", "GEN_BOOLEAN_INVALID", 2, "is_stockout")}


# ---------- Categories ----------

def test_category_variants_aliases_and_unknown_values(tmp_path):
    findings, _ = run(tmp_path, [("customers", 0, "city", "Bombay"), ("customers", 1, "city", "New Delhi"),
                                 ("customers", 2, "city", "Dilli"), ("sales", 0, "channel", " STORE "),
                                 ("marketing", 0, "channel", "Paid Social")])
    assert pairs(findings) == {("customers", "GEN_CATEGORY_VARIANT", 1, "city"),
                               ("customers", "GEN_CATEGORY_UNKNOWN", 3, "city"),
                               ("sales", "GEN_CATEGORY_VARIANT", 1, "channel"),
                               ("marketing", "GEN_CATEGORY_VARIANT", 1, "channel")}
    city = findings[(findings["dataset"] == "customers") & (findings["rule_id"] == "GEN_CATEGORY_VARIANT")]
    assert city["expected_value"].tolist() == ["Mumbai"]
    assert set(findings["dimension"]) == {"consistency", "validity"}


# ---------- Ranges, windows and business-rule outliers ----------

def test_quantity_range_makes_arithmetic_secondary(tmp_path):
    findings, _ = run(tmp_path, [("sales", 0, "quantity", "145")])
    rng = only(findings, "GEN_RANGE")
    arith = only(findings, "SAL_LINE_ARITHMETIC")
    assert pairs(rng) == {("sales", "GEN_RANGE", 1, "quantity")}
    assert len(arith) == 1 and not arith["is_primary"].iloc[0]
    assert arith["root_cause_finding_id"].iloc[0] == rng["finding_id"].iloc[0]


def test_negative_quantity_is_a_range_finding(tmp_path):
    findings, _ = run(tmp_path, [("sales", 2, "quantity", "-1")])
    assert ("sales", "GEN_RANGE", 3, "quantity") in pairs(findings)
    assert only(findings, "GEN_RANGE")["issue_subtype"].iloc[0] == "business_rule"


def test_unreadable_values_make_rules_not_checkable(tmp_path):
    findings, summary = run(tmp_path, [("sales", 0, "quantity", "2.5")])
    assert pairs(findings) == {("sales", "GEN_NUMBER_INVALID", 1, "quantity")}
    reasons = {(x["rule_id"], x["count"]) for x in summary["datasets"]["sales"]["not_checkable"]}
    assert ("SAL_LINE_ARITHMETIC", 1) in reasons


def test_arithmetic_alone_is_a_primary_finding(tmp_path):
    findings, _ = run(tmp_path, [("sales", 1, "net_amount", "1800.00")])
    f = only(findings, "SAL_LINE_ARITHMETIC")
    assert pairs(findings) == {("sales", "SAL_LINE_ARITHMETIC", 2, None)}
    assert f["is_primary"].iloc[0] and f["expected_value"].iloc[0] == "net_amount = 1799.10"


def test_converted_text_numbers_do_not_break_arithmetic(tmp_path):
    findings, _ = run(tmp_path, [("sales", 0, "unit_price", "₹999.00")])
    assert pairs(findings) == {("sales", "GEN_NUMBER_NONSTANDARD", 1, "unit_price")}


def test_dates_outside_window(tmp_path):
    findings, _ = run(tmp_path, [("sales", 3, "order_date", "2026-07-01"),
                                 ("customers", 0, "signup_date", "2026-07-15"),
                                 ("customers", 2, "signup_date", "2019-01-01")])      # predates: allowed
    assert pairs(findings) == {("sales", "GEN_DATE_OUTSIDE_WINDOW", 4, "order_date"),
                               ("customers", "GEN_DATE_OUTSIDE_WINDOW", 1, "signup_date")}
    expected = set(findings["expected_value"])
    assert expected == {"2026-01-01 to 2026-06-30", "on or before 2026-06-30"}


def test_ambiguous_dates_are_excluded_from_window_checks(tmp_path):
    findings, summary = run(tmp_path, [("marketing", 0, "spend_date", "05/03/2026")])
    assert pairs(findings) == {("marketing", "GEN_DATE_AMBIGUOUS", 1, "spend_date")}
    assert {"rule_id": "GEN_DATE_OUTSIDE_WINDOW", "reason": "ambiguous date", "count": 1} in \
        summary["datasets"]["marketing"]["not_checkable"]


# ---------- Products ----------

def test_product_rules(tmp_path):
    findings, _ = run(tmp_path, [("products", 0, "unit_cost", "999.00"),
                                 ("products", 1, "subcategory", "Shirt")])
    assert pairs(findings) == {("products", "PRD_COST_BELOW_PRICE", 1, None),
                               ("products", "PRD_SUBCATEGORY_IN_CATEGORY", 2, None)}


def test_negative_price_makes_cost_rule_secondary(tmp_path):
    findings, _ = run(tmp_path, [("products", 0, "list_price", "-5")])
    cost = only(findings, "PRD_COST_BELOW_PRICE")
    assert not cost["is_primary"].iloc[0]
    assert cost["root_cause_finding_id"].iloc[0] == "products:r0000000001:GEN_RANGE:list_price"


# ---------- Sales order dates ----------

def test_order_lines_with_different_dates(tmp_path):
    findings, _ = run(tmp_path, [("sales", 1, "order_date", "2026-03-04")])
    assert pairs(findings) == {("sales", "SAL_ORDER_SAME_DATE", 1, "order_date"),
                               ("sales", "SAL_ORDER_SAME_DATE", 2, "order_date")}
    assert "2026-03-04, 2026-03-05" in findings["description"].iloc[0]


def test_order_dates_skip_ambiguous_lines(tmp_path):
    findings, summary = run(tmp_path, [("sales", 1, "order_date", "05/03/2026")])
    assert pairs(findings) == {("sales", "GEN_DATE_AMBIGUOUS", 2, "order_date")}
    assert any(x["rule_id"] == "SAL_ORDER_SAME_DATE" for x in summary["datasets"]["sales"]["not_checkable"])


# ---------- Inventory ----------

def test_inventory_balance_and_stockout_flag(tmp_path):
    findings, _ = run(tmp_path, [("inventory", 0, "units_sold", "3"), ("inventory", 2, "is_stockout", "False")])
    assert pairs(findings) == {("inventory", "INV_BALANCE", 1, None),
                               ("inventory", "INV_STOCKOUT_FLAG", 3, None)}
    assert only(findings, "INV_BALANCE")["expected_value"].iloc[0] == "closing_stock = 7"


def test_negative_stock_makes_balance_secondary(tmp_path):
    findings, _ = run(tmp_path, [("inventory", 0, "units_received", "-1")])
    balance = only(findings, "INV_BALANCE")
    assert ("inventory", "GEN_RANGE", 1, "units_received") in pairs(findings)
    assert not balance["is_primary"].iloc[0]


def test_carry_forward_checks_consecutive_days_only(tmp_path):
    findings, _ = run(tmp_path, [("inventory", 1, "opening_stock", "9"), ("inventory", 1, "closing_stock", "14")])
    f = only(findings, "INV_CARRY_FORWARD")
    assert pairs(findings) == {("inventory", "INV_CARRY_FORWARD", 2, "opening_stock")}
    assert int(f["related_source_row"].iloc[0]) == 1 and f["expected_value"].iloc[0] == "8"


def test_carry_forward_gaps_are_skipped_and_counted(tmp_path):
    findings, summary = run(tmp_path)              # P0002: 03-05 then 03-07 (a gap) with different stock
    assert findings.empty
    assert {"rule_id": "INV_CARRY_FORWARD", "reason": "gap between snapshot dates (pair skipped)", "count": 1} \
        in summary["datasets"]["inventory"]["not_checkable"]


def test_carry_forward_ignores_duplicate_and_unusable_records(tmp_path):
    copy_with_other_stock = dict(TINY["inventory"][0], opening_stock="50", closing_stock="48", units_sold="2")
    findings, _ = run(tmp_path, [("inventory", 1, "snapshot_date", "2026-03-06")],
                      add={"inventory": [copy_with_other_stock,
                                         dict(TINY["inventory"][1], snapshot_date="2026-03-07",
                                              opening_stock="13", closing_stock="13", units_received="0",
                                              units_returned="0", units_sold="0")]})
    # The conflicting copy (row 5) gets only its duplicate finding; carry-forward uses the primary record.
    assert pairs(findings) == {("inventory", "GEN_DUPLICATE_CONFLICT", 5, None)}


# ---------- Expenses ----------

def test_expense_outlier_is_flagged_not_removed(tmp_path):
    findings, _ = run(tmp_path, [("expenses", 2, "amount", "230000.00")])
    f = only(findings, "EXP_AMOUNT_TYPICAL")
    assert pairs(findings) == {("expenses", "EXP_AMOUNT_TYPICAL", 3, "amount")}
    assert f["issue_subtype"].iloc[0] == "statistical" and f["severity"].iloc[0] == "medium"
    assert "flagged only" in f["description"].iloc[0]


def test_expense_median_excludes_invalid_and_non_positive_values(tmp_path):
    # Two of six logistics amounts become unusable: only 4 valid values remain (< 5), so not checked.
    findings, summary = run(tmp_path, [("expenses", 0, "amount", "abc"), ("expenses", 1, "amount", "-5"),
                                       ("expenses", 2, "amount", "230000.00")])
    assert only(findings, "EXP_AMOUNT_TYPICAL").empty
    assert any("insufficient observations (n=4)" in x["reason"] for x in summary["datasets"]["expenses"]["not_checkable"])


def test_expense_duplicates_are_excluded_from_the_median(tmp_path):
    copies = [dict(TINY["expenses"][0])] * 4                 # exact copies must not count as observations
    findings, summary = run(tmp_path, remove={"expenses": {1, 2}}, add={"expenses": copies})
    assert set(only(findings, "GEN_DUPLICATE_EXACT")["dataset"]) == {"expenses"}
    assert any("insufficient observations (n=4)" in x["reason"] for x in summary["datasets"]["expenses"]["not_checkable"])


# ---------- Marketing ----------

def test_marketing_rules(tmp_path):
    findings, _ = run(tmp_path, [("marketing", 0, "clicks", "300000"),
                                 ("marketing", 1, "campaign", "email_mar_newsletter")])
    assert pairs(findings) == {("marketing", "MKT_CLICKS_LE_IMPRESSIONS", 1, None),
                               ("marketing", "MKT_CHANNEL_MATCHES_CAMPAIGN", 2, None)}


# ---------- Audit regressions ----------

def test_same_day_snapshots_make_carry_forward_not_checkable(tmp_path):
    # The same product and day written two ways: both are primary records (the raw keys differ),
    # so which one "comes first" is unknown. Neither that day nor the next day is compared.
    extra = [dict(TINY["inventory"][1], snapshot_date=" 2026-03-06", opening_stock="13", units_received="0",
                  units_returned="0", units_sold="0", closing_stock="13"),
             dict(TINY["inventory"][1], snapshot_date="2026-03-07", opening_stock="99", units_received="0",
                  units_returned="0", units_sold="0", closing_stock="99")]
    findings, summary = run(tmp_path, add={"inventory": extra})
    assert pairs(findings) == {("inventory", "GEN_DATE_NONSTANDARD", 5, "snapshot_date")}
    reasons = {(x["rule_id"], x["reason"]): x["count"] for x in summary["datasets"]["inventory"]["not_checkable"]}
    assert reasons[("INV_CARRY_FORWARD", "several snapshots for one product and date")] == 3


def test_several_findings_on_one_record_count_one_affected_record(tmp_path):
    findings, summary = run(tmp_path, [("sales", 2, "channel", "Online "), ("sales", 2, "payment_method", "CARD"),
                                       ("sales", 2, "order_date", "2026/03/06")])
    assert len(only(findings, "GEN_CATEGORY_VARIANT")) == 2 and len(findings) == 3
    sales = summary["datasets"]["sales"]
    assert sales["primary_findings"] == 3 and sales["affected_records"] == 1
