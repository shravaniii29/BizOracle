"""Cleaning end to end (Stage 2.3), on hand-made data (TINY from the detection tests) and generated data.

Each test writes a small dataset, runs detection (2.2) and then cleaning, and reads every output.
The test-only Pickle formats are used where pyarrow is unavailable; the Parquet tests need pyarrow.
"""

import copy
import hashlib
import json
import shutil

import pandas as pd
import pytest

import pipeline.quality.clean as clean_module
from pipeline.ingestion.raw_reader import read_header
from pipeline.quality import clean_log as L
from pipeline.quality import clean_rules as R
from pipeline.quality.clean import CleaningInputError, CleaningIntegrityError, clean_business, main
from pipeline.quality.config.fashion_retail import CONTRACT
from pipeline.quality.detect import detect_business
from pipeline.quality.findings import PickleFormat
from tests.quality.test_detect_table import TINY, write_dataset

B = "fashion_retail"
TABLES = CONTRACT.load_order


class Outputs:
    def __init__(self, data_dir, summary, fmt=None):
        self.data_dir, self.summary, self.fmt = data_dir, summary, fmt or L.PickleTableFormat()

    def processed(self, name):
        return self.fmt.read(self.data_dir / "processed" / B / f"{name}{self.fmt.suffix}",
                             L.processed_columns(CONTRACT.table(name)))

    def quarantine(self, name):
        header = read_header(self.data_dir / "raw" / B / f"{name}.csv")
        return self.fmt.read(self.data_dir / "processed" / B / "quarantine" / f"{name}{self.fmt.suffix}",
                             L.quarantine_columns(header))

    @property
    def log(self):
        return self.fmt.read(self.data_dir / "quality_reports" / B / "cleaning" / f"cleaning_log{self.fmt.suffix}",
                             L.LOG_COLUMNS)

    def entries(self, cleaning_rule=None, dataset=None):
        log = self.log
        if cleaning_rule:
            log = log[log.cleaning_rule == cleaning_rule]
        return log if dataset is None else log[log.dataset == dataset]

    def row(self, name, source_row):
        p = self.processed(name)
        return p[p.source_row == source_row].iloc[0]

    def ds(self, name):
        return self.summary["datasets"][name]


def make_data(tmp_path, changes=(), add=None, extra_columns=None, tables=None):
    data = copy.deepcopy(tables or TINY)
    for table, index, column, value in changes:
        data[table][index][column] = value
    for table, records in (add or {}).items():
        data[table].extend(copy.deepcopy(records))
    return write_dataset(tmp_path / "data", data, extra_columns=extra_columns)


def detect(data_dir, chunk_size=2):
    detect_business(B, data_dir, chunk_size=chunk_size, part_format=PickleFormat(), overwrite=True)


def clean(data_dir, chunk_size=2, overwrite=False, csv=False):
    result = clean_business(B, data_dir, chunk_size=chunk_size, overwrite=overwrite, write_csv=csv,
                            findings_format=PickleFormat(), table_format=L.PickleTableFormat())
    return Outputs(data_dir, result.summary)


def clean_tiny(tmp_path, changes=(), add=None, chunk_size=2, extra_columns=None, tables=None):
    data_dir = make_data(tmp_path, changes, add, extra_columns, tables)
    detect(data_dir, chunk_size)
    out = clean(data_dir, chunk_size)
    assert_accounting(out)
    return out


def assert_accounting(out):
    """Every raw record exactly once; every finding exactly once in the log; log ids unique."""
    findings = PickleFormat.read(out.data_dir / "quality_reports" / B / "detection" / "findings.pkl")
    log = out.log
    for name in TABLES:
        raw_rows = len(pd.read_csv(out.data_dir / "raw" / B / f"{name}.csv", dtype=str, keep_default_na=False))
        removed = log[(log.dataset == name) & (log.action == R.REMOVE)].source_row.astype(int).tolist()
        rows = out.processed(name).source_row.tolist() + out.quarantine(name).source_row.tolist() + removed
        assert sorted(rows) == list(range(1, raw_rows + 1)), name
        d = out.ds(name)
        assert d["processed_records"] + d["quarantined_records"] + d["removed_duplicates"] == d["raw_records"] == raw_rows
    ids = [i for s in log.finding_ids.dropna() for i in s.split(";")]
    assert sorted(ids) == sorted(findings.finding_id.tolist())
    assert log.log_id.is_unique
    assert len(log) == out.summary["log_entries"]


def raw_hashes(data_dir):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((data_dir / "raw" / B).iterdir())}


def sale(sale_id, order_id, order_date, product="P0001", quantity="1", price="999.00", discount="0.00",
         net="999.00", customer="C000001"):
    return dict(sale_id=sale_id, order_id=order_id, order_date=order_date, customer_id=customer, product_id=product,
                quantity=quantity, unit_price=price, discount_amount=discount, net_amount=net, channel="store",
                payment_method="upi")


# ---------- clean data ----------

def test_clean_data_passes_through_typed_and_unchanged(tmp_path):
    out = clean_tiny(tmp_path)
    for name in TABLES:
        p = out.processed(name)
        assert len(p) == len(TINY[name]) and out.quarantine(name).empty
        assert (p[L.DQ_STATUS] == L.CLEAN).all() and (p[L.DQ_FLAGS] == "").all()
        assert (p.business_id == B).all() and p.source_row.tolist() == list(range(1, len(TINY[name]) + 1))
    assert out.log.empty
    s = out.row("sales", 2)
    assert s.order_date == pd.Timestamp("2026-03-05") and s.quantity == 1 and s.discount_amount == 199.90
    assert str(out.processed("sales").quantity.dtype) == "Int64"
    assert out.row("inventory", 3).is_stockout == True                                     # noqa: E712
    assert out.row("customers", 2).age_band is None and out.row("customers", 2).city == "New Delhi"


# ---------- conversions ----------

def test_conversions_and_approved_aliases(tmp_path):
    out = clean_tiny(tmp_path, [("sales", 0, "order_date", "March 05, 2026"), ("sales", 0, "unit_price", "₹999.00"),
                                ("sales", 2, "channel", " Online "), ("customers", 0, "city", "Bombay"),
                                ("customers", 1, "city", "New Delhi"), ("marketing", 0, "channel", "Paid Social")])
    s = out.row("sales", 1)
    assert s.order_date == pd.Timestamp("2026-03-05") and s.unit_price == 999.0 and s.dq_status == L.CORRECTED
    assert out.row("sales", 3).channel == "online"
    assert out.row("customers", 1).city == "Mumbai" and out.row("customers", 2).city == "New Delhi"
    assert out.row("marketing", 1).channel == "paid_social"
    e = out.entries("CLN_NUMBER").iloc[0]
    assert (e.original_value, e.corrected_value, e.action) == ("₹999.00", "999.00", R.CORRECT)
    assert e.finding_ids == "sales:r0000000001:GEN_NUMBER_NONSTANDARD:unit_price"
    assert e.log_id == "sales:r0000000001:CLN_NUMBER:GEN_NUMBER_NONSTANDARD:unit_price"
    assert out.entries("CLN_DATE_ISO").iloc[0].corrected_value == "2026-03-05"
    assert set(out.entries("CLN_CATEGORY").corrected_value) == {"online", "Mumbai", "paid_social"}
    assert out.ds("sales")["corrections_by_rule"] == {"CLN_DATE_ISO": 1, "CLN_NUMBER": 1, "CLN_CATEGORY": 1}


# ---------- D1: quantity from the arithmetic ----------

def test_d1_corrects_quantity_and_resolves_the_arithmetic(tmp_path):
    out = clean_tiny(tmp_path, [("sales", 2, "quantity", "-1"), ("sales", 1, "quantity", "143")])
    assert out.row("sales", 3).quantity == 1 and out.row("sales", 2).quantity == 1      # with a discount: (1799.10+199.90)/1999
    e = out.entries("CLN_QTY_FROM_ARITHMETIC").set_index("source_row")
    assert e.loc[3, "finding_ids"] == "sales:r0000000003:GEN_RANGE:quantity;sales:r0000000003:SAL_LINE_ARITHMETIC:-"
    assert (e.loc[3, "original_value"], e.loc[3, "corrected_value"]) == ("-1", "1")
    assert "(net_amount 1149.00 + discount_amount 0.00) / unit_price 1149.00 = 1" in e.loc[3, "evidence"]
    assert out.ds("sales")["corrections_by_rule"] == {"CLN_QTY_FROM_ARITHMETIC": 2}
    assert out.ds("sales")["quarantined_records"] == 0


@pytest.mark.parametrize("changes,reasons", [
    ([("sales", 0, "quantity", "15"), ("sales", 0, "net_amount", "1500.00")], "CLN_RANGE_OTHER;CLN_ARITH_OTHER"),
    ([("sales", 3, "quantity", "50"), ("sales", 3, "net_amount", "21989.00")], "CLN_RANGE_OTHER;CLN_ARITH_OTHER"),
    ([("sales", 0, "quantity", "-1"), ("sales", 0, "unit_price", "5000.00"), ("sales", 0, "net_amount", "5000.00")],
     "CLN_RANGE_OTHER;CLN_ARITH_OTHER"),                                         # price has its own open finding
    ([("sales", 0, "quantity", "-3")], "CLN_RANGE_OTHER;CLN_ARITH_OTHER"),         # |q| differs: (1998)/999 = 2
    ([("sales", 0, "quantity", "-2"), ("sales", 0, "discount_amount", "-5.00")], "CLN_RANGE_OTHER;CLN_ARITH_OTHER"),   # discount unclean
], ids=["not-whole", "q-eleven", "price-unclean", "negative-differs", "discount-unclean"])
def test_d1_refusals_quarantine_the_whole_record(tmp_path, changes, reasons):
    out = clean_tiny(tmp_path, changes)
    row = changes[0][1] + 1
    q = out.quarantine("sales")
    assert q.source_row.tolist() == [row] and q.quarantine_reasons.iloc[0] == reasons
    raw = pd.read_csv(out.data_dir / "raw" / B / "sales.csv", dtype=str, keep_default_na=False).iloc[row - 1]
    assert q.iloc[0][list(raw.index)].tolist() == raw.tolist()                       # raw values, no partial corrections
    assert out.entries("CLN_QTY_FROM_ARITHMETIC").empty
    assert row not in out.processed("sales").source_row.tolist()


# ---------- D2: unit price / 100 ----------

def test_d2_divides_the_price_and_resolves_the_ratio_and_arithmetic(tmp_path):
    out = clean_tiny(tmp_path, [("sales", 0, "unit_price", "99900.00"), ("sales", 2, "unit_price", "₹1,14,900.00")])
    assert out.row("sales", 1).unit_price == 999.0 and out.row("sales", 3).unit_price == 1149.0
    e = out.entries("CLN_PRICE_X100").set_index("source_row")
    assert e.loc[1, "finding_ids"] == "sales:r0000000001:SAL_PRICE_VS_LIST:unit_price;sales:r0000000001:SAL_LINE_ARITHMETIC:-"
    assert "99900.00 / 100 = 999.00, 1.00 x list_price 999.00 (products source_row 1)" in e.loc[1, "evidence"]
    assert out.entries("CLN_NUMBER").source_row.tolist() == [3]                    # text price: converted, then divided
    assert out.ds("sales")["quarantined_records"] == 0 and out.ds("sales")["flags_by_rule"] == {}


@pytest.mark.parametrize("changes", [
    [("sales", 0, "unit_price", "299700.00"), ("sales", 0, "net_amount", "5994.00")],   # arithmetic only (ratio 3.0)
    [("sales", 0, "unit_price", "99900.00"), ("sales", 0, "net_amount", "1990.00")],    # ratio only
], ids=["arithmetic-only", "ratio-only"])
def test_d2_needs_both_conditions(tmp_path, changes):
    out = clean_tiny(tmp_path, changes)
    assert out.entries("CLN_PRICE_X100").empty
    assert out.quarantine("sales").quarantine_reasons.tolist() == ["CLN_ARITH_OTHER"]


def test_price_outside_the_range_without_a_correction_is_flagged(tmp_path):
    out = clean_tiny(tmp_path, [("sales", 0, "unit_price", "2500.00"), ("sales", 0, "net_amount", "5000.00")])
    s = out.row("sales", 1)
    assert s.unit_price == 2500.0 and s.dq_status == L.FLAGGED and s.dq_flags == "CLN_PRICE_OTHER"


# ---------- D3: refund sign ----------

def test_d3_fixes_negative_refunds(tmp_path):
    out = clean_tiny(tmp_path, [("returns", 0, "refund_amount", "-999.00")])
    assert out.row("returns", 1).refund_amount == 999.0
    e = out.entries("CLN_REFUND_SIGN").iloc[0]
    assert e.finding_ids == "returns:r0000000001:GEN_RANGE:refund_amount;returns:r0000000001:RET_REFUND_MATCHES_SALE:refund_amount"
    assert "sales source_row 1: net_amount 1998.00 x returned 1 / sold 2 = 999.00" in e.evidence


def test_d3_uses_the_corrected_sale(tmp_path):
    """The sale's quantity is corrected by D1 first; detection had postponed the refund check."""
    out = clean_tiny(tmp_path, [("sales", 0, "quantity", "-2"), ("returns", 0, "refund_amount", "-999.00")])
    assert out.row("sales", 1).quantity == 2 and out.row("returns", 1).refund_amount == 999.0
    assert out.entries("CLN_REFUND_SIGN").finding_ids.tolist() == ["returns:r0000000001:GEN_RANGE:refund_amount"]


def test_d3_refuses_a_refund_that_does_not_match(tmp_path):
    out = clean_tiny(tmp_path, [("returns", 0, "refund_amount", "-500.00")])
    assert out.quarantine("returns").quarantine_reasons.tolist() == ["CLN_RANGE_OTHER"]
    assert out.entries("CLN_REFUND_SIGN").empty


def test_positive_refund_mismatch_is_flagged_only(tmp_path):
    out = clean_tiny(tmp_path, [("returns", 0, "refund_amount", "500.00")])
    r = out.row("returns", 1)
    assert r.refund_amount == 500.0 and r.dq_flags == "CLN_FLAG_ONLY"


# ---------- D4: ambiguous dates ----------

AMBIGUOUS = [("sales", 0, "order_date", "05/03/2026"),            # O1: sale 2 has 2026-03-05 -> resolved
             ("sales", 2, "order_date", "06/03/2026")]            # O2: no other line -> quarantined


@pytest.mark.parametrize("chunk_size", [1, 3, 1000])
def test_d4_resolves_from_the_same_order_only(tmp_path, chunk_size):
    out = clean_tiny(tmp_path, AMBIGUOUS, chunk_size=chunk_size)
    assert out.row("sales", 1).order_date == pd.Timestamp("2026-03-05")
    e = out.entries("CLN_DATE_SIBLING").iloc[0]
    assert e.source_row == 1 and "order_id O0000001 (e.g. source_row 2) have 2026-03-05" in e.evidence
    q = out.quarantine("sales")
    assert q.source_row.tolist() == [3] and q.quarantine_reasons.tolist() == ["CLN_DATE_UNRESOLVED"]
    assert "could be 2026-03-06 or 2026-06-03" in out.entries("CLN_DATE_UNRESOLVED").evidence.iloc[0]


def test_d4_does_not_resolve_when_the_lines_disagree_or_match_neither(tmp_path):
    add = {"sales": [sale("S0000005", "O0000009", "2026-03-05"), sale("S0000006", "O0000009", "2026-05-03"),
                     sale("S0000007", "O0000009", "05/03/2026"),
                     sale("S0000008", "O0000008", "2026-03-07"), sale("S0000009", "O0000008", "05/03/2026")]}
    out = clean_tiny(tmp_path, add=add)
    assert out.quarantine("sales").source_row.tolist() == [7, 9]
    assert out.entries("CLN_DATE_SIBLING").empty


def test_return_dates_are_never_resolved_from_other_records(tmp_path):
    out = clean_tiny(tmp_path, [("returns", 1, "return_date", "08/03/2026")])
    assert out.quarantine("returns").quarantine_reasons.tolist() == ["CLN_DATE_UNRESOLVED"]


# ---------- D5, D6: kept empty and flagged ----------

def test_d5_d6_missing_values_kept_empty_and_flagged(tmp_path):
    out = clean_tiny(tmp_path, [("sales", 0, "customer_id", ""), ("sales", 1, "payment_method", ""),
                                ("products", 0, "subcategory", ""), ("expenses", 0, "vendor", "")])
    s1, s2 = out.row("sales", 1), out.row("sales", 2)
    assert s1.customer_id is None and s1.dq_flags == "CLN_MISSING_KEEP" and s1.dq_status == L.FLAGGED
    assert s2.payment_method is None and s2.dq_flags == "CLN_MISSING_KEEP"
    assert out.row("products", 1).subcategory is None and out.row("expenses", 1).vendor is None
    assert out.ds("sales")["flags_by_rule"] == {"CLN_MISSING_KEEP": 2}
    assert (out.entries("CLN_MISSING_KEEP").evidence == "kept empty (never inferred)").all()
    assert all(out.ds(n)["quarantined_records"] == 0 for n in TABLES)


def test_other_missing_required_values_quarantine(tmp_path):
    out = clean_tiny(tmp_path, [("sales", 3, "channel", "")])
    assert out.quarantine("sales").quarantine_reasons.tolist() == ["CLN_MISSING_OTHER"]


# ---------- D7: cascade ----------

def test_d7_returns_of_a_quarantined_sale_are_quarantined(tmp_path):
    out = clean_tiny(tmp_path, [("sales", 0, "order_date", "05/03/2026"), ("sales", 1, "order_date", "2026-03-07")])
    assert out.quarantine("sales").source_row.tolist() == [1]
    q = out.quarantine("returns")
    assert q.source_row.tolist() == [1, 2] and set(q.quarantine_reasons) == {"CLN_PARENT_QUARANTINED"}
    assert q.finding_ids.tolist() == ["", ""]                                  # no finding of their own
    assert "sale_id S0000001 is quarantined in sales (source_row 1)" in out.entries("CLN_PARENT_QUARANTINED").evidence.iloc[0]
    assert out.processed("returns").empty


# ---------- D9 and D10 (synthetic: zero cases in the current data) ----------

def test_d9_every_record_of_a_conflicting_key_is_quarantined(tmp_path):
    conflicting = dict(TINY["customers"][2], city="Pune")
    out = clean_tiny(tmp_path, add={"customers": [conflicting]})
    q = out.quarantine("customers")
    assert q.source_row.tolist() == [3, 4] and set(q.quarantine_reasons) == {"CLN_DUP_CONFLICT"}
    assert q.city.tolist() == ["", "Pune"]                                      # both versions, raw
    ev = out.entries("CLN_DUP_CONFLICT").set_index("source_row").evidence
    assert "source_row 4" in ev[3] and "same key as source_row 3" in ev[4]
    assert out.quarantine("sales").quarantine_reasons.tolist() == ["CLN_PARENT_QUARANTINED"]   # S4 belongs to C3
    assert "C000003" not in out.processed("customers").customer_id.tolist()


def test_d10_unknown_category_emptied_flagged_and_original_logged(tmp_path):
    out = clean_tiny(tmp_path, [("customers", 0, "loyalty_tier", "Platinum")])
    c = out.row("customers", 1)
    assert c.loyalty_tier is None and c.dq_flags == "CLN_CATEGORY_UNKNOWN" and c.dq_status == L.FLAGGED
    e = out.entries("CLN_CATEGORY_UNKNOWN").iloc[0]
    assert (e.original_value, e.corrected_value, e.column) == ("Platinum", None, "loyalty_tier")


# ---------- duplicates, relationships, other handlings ----------

def test_exact_duplicates_are_removed_and_logged(tmp_path):
    out = clean_tiny(tmp_path, add={"sales": [TINY["sales"][0]], "marketing": [TINY["marketing"][1]]})
    assert len(out.processed("sales")) == 4 and out.quarantine("sales").empty
    e = out.entries("CLN_DUP_EXACT").set_index("dataset")
    assert (e.loc["sales", "source_row"], e.loc["sales", "evidence"]) == (5, "identical to source_row 1")
    assert e.loc["marketing", "action"] == R.REMOVE
    assert out.ds("sales")["removed_duplicates"] == 1 and len(out.processed("returns")) == 2


def test_orphans_and_other_businesses_are_quarantined(tmp_path):
    add = {"returns": [dict(TINY["returns"][0], return_id="R000009", sale_id="S0000099")],
           "expenses": [dict(TINY["expenses"][0], expense_id="E00099", business_id="cafe")]}
    out = clean_tiny(tmp_path, add=add)
    assert out.quarantine("returns").quarantine_reasons.tolist() == ["CLN_ORPHAN"]
    assert out.quarantine("expenses").quarantine_reasons.tolist() == ["CLN_BUSINESS_ID"]
    assert out.quarantine("expenses").business_id.tolist() == ["cafe"]


def test_invalid_values_flags_and_identifiers(tmp_path):
    out = clean_tiny(tmp_path, [("inventory", 0, "is_stockout", "maybe"), ("expenses", 1, "expense_date", "2026-02-30"),
                                ("expenses", 2, "expense_date", "2027-01-05"), ("products", 1, "sku", "FR-dre-2")])
    assert out.quarantine("inventory").quarantine_reasons.tolist() == ["CLN_BOOLEAN_INVALID"]
    assert out.quarantine("expenses").quarantine_reasons.tolist() == ["CLN_DATE_INVALID"]
    e3 = out.row("expenses", 3)
    assert e3.expense_date == pd.Timestamp("2027-01-05") and e3.dq_flags == "CLN_FLAG_ONLY"
    p = out.row("products", 2)
    assert p.sku == "FR-dre-2" and p.dq_flags == "CLN_ID_FORMAT"                 # not a key: kept and flagged
    assert out.entries("CLN_ID_FORMAT").original_value.tolist() == [L.HIDDEN]     # identifiers are not logged


def test_unexpected_column_is_flagged_and_kept_only_in_quarantine(tmp_path):
    out = clean_tiny(tmp_path, [("sales", 2, "order_date", "06/03/2026")], extra_columns={"sales": ["note"]})
    e = out.entries("CLN_DATASET").iloc[0]
    assert (e.log_id, e.column, e.action) == ("sales:d:CLN_DATASET:DS_UNEXPECTED_COLUMN:note", "note", R.FLAG)
    assert pd.isna(e.source_row) and e.finding_ids == "sales:d:DS_UNEXPECTED_COLUMN:note"
    assert "note" not in out.processed("sales").columns and out.quarantine("sales").note.tolist() == ["x"]


def test_missing_required_column_is_refused_before_anything_is_written(tmp_path):
    data_dir = write_dataset(tmp_path / "data", copy.deepcopy(TINY), drop_columns={"sales": ["channel"]})
    detect(data_dir)
    with pytest.raises(CleaningInputError, match="sales.channel"):
        clean(data_dir)
    assert not (data_dir / "processed").exists() and not (data_dir / "quality_reports" / B / "cleaning").exists()


# ---------- a messy dataset: exact counts, chunk-size independence ----------

MESSY_CHANGES = [
    ("sales", 0, "order_date", "05/03/2026"),            # D4 resolved (sale 2 has 2026-03-05)
    ("sales", 1, "unit_price", "199900.00"),             # D2
    ("sales", 2, "quantity", "-1"),                      # D1
    ("sales", 3, "payment_method", ""),                  # D6
    ("customers", 0, "city", "Bangalore"),               # alias
    ("returns", 1, "refund_amount", "-999.00"),          # D3
    ("expenses", 0, "vendor", ""),                       # D6
    ("expenses", 1, "amount", "Rs. 25,000"),             # number conversion
    ("inventory", 1, "snapshot_date", "06-03-2026"),     # ambiguous inventory date: quarantined
]
MESSY_ADD = {
    "customers": [dict(TINY["customers"][2], city="Pune")],              # D9: C000003 quarantined (both records)
    "sales": [sale("S0000005", "O0000005", "07/03/2026"),                # unresolved -> quarantined
              sale("S0000006", "O0000006", "2026-03-07", customer="C000002"),
              sale("S0000006", "O0000006", "2026-03-07", customer="C000002")],   # exact copy -> removed
    "returns": [dict(TINY["returns"][0], return_id="R000003", sale_id="S0000005"),   # D7 cascade
                dict(TINY["returns"][0], return_id="R000004", sale_id="S0000077")],  # orphan
    "marketing": [TINY["marketing"][0]],                                 # exact copy -> removed
}
MESSY_EXPECTED = {   # name: (processed, quarantined, removed)
    "products": (2, 0, 0), "customers": (2, 2, 0), "sales": (4, 2, 1), "returns": (2, 2, 0),
    "inventory": (3, 1, 0), "expenses": (8, 0, 0), "marketing": (2, 0, 1),
}


def _all_outputs(out):
    return [out.processed(n) for n in TABLES] + [out.quarantine(n) for n in TABLES] + [out.log]


def test_messy_dataset_exact_counts(tmp_path):
    out = clean_tiny(tmp_path, MESSY_CHANGES, MESSY_ADD)
    for name, expected in MESSY_EXPECTED.items():
        d = out.ds(name)
        assert (d["processed_records"], d["quarantined_records"], d["removed_duplicates"]) == expected, name
    assert out.ds("sales")["quarantined_records_by_reason"] == {"CLN_DATE_UNRESOLVED": 1, "CLN_PARENT_QUARANTINED": 1}
    assert out.ds("returns")["quarantined_records_by_reason"] == {"CLN_ORPHAN": 1, "CLN_PARENT_QUARANTINED": 1}
    assert out.ds("sales")["corrections_by_rule"] == {"CLN_DATE_SIBLING": 1, "CLN_PRICE_X100": 1,
                                                      "CLN_QTY_FROM_ARITHMETIC": 1}
    assert out.ds("returns")["corrections_by_rule"] == {"CLN_REFUND_SIGN": 1}
    assert out.summary["totals"]["raw_records"] == 32 and out.summary["totals"]["processed_records"] == 23
    assert out.summary["totals"]["quarantined_records"] == 7 and out.summary["totals"]["removed_duplicates"] == 2
    statuses = out.processed("sales").set_index("source_row").dq_status.to_dict()
    assert statuses == {1: L.CORRECTED, 2: L.CORRECTED, 3: L.CORRECTED, 6: L.CLEAN}
    q = out.quarantine("sales").set_index("source_row")
    assert q.quarantine_reasons.to_dict() == {4: "CLN_PARENT_QUARANTINED", 5: "CLN_DATE_UNRESOLVED"}
    assert q.loc[4, "finding_ids"] == "sales:r0000000004:GEN_MISSING_REQUIRED:payment_method"   # all its findings


@pytest.mark.parametrize("chunk_size", [1, 3, 1000])
def test_messy_dataset_does_not_depend_on_chunk_size_and_leaves_raw_untouched(tmp_path, chunk_size):
    reference = clean_tiny(tmp_path / "ref", MESSY_CHANGES, MESSY_ADD, chunk_size=2)
    before = raw_hashes(reference.data_dir)
    data_dir = make_data(tmp_path / "other", MESSY_CHANGES, MESSY_ADD)
    detect(data_dir, chunk_size)
    other = clean(data_dir, chunk_size)
    for a, b in zip(_all_outputs(reference), _all_outputs(other)):
        pd.testing.assert_frame_equal(a, b)
    assert reference.summary["totals"] == other.summary["totals"]
    assert raw_hashes(reference.data_dir) == before == raw_hashes(data_dir)


# ---------- inputs, overwrite, rollback ----------

def test_refuses_without_detection_outputs(tmp_path):
    data_dir = make_data(tmp_path)
    with pytest.raises(CleaningInputError, match="Run detection first"):
        clean(data_dir)
    assert not (data_dir / "processed").exists()


def test_refuses_when_raw_data_changed_since_detection(tmp_path):
    data_dir = make_data(tmp_path)
    detect(data_dir)
    with open(data_dir / "raw" / B / "marketing.csv", "a", encoding="utf-8", newline="") as handle:
        handle.write(f"{B},M00009,2026-03-06,email,email_x,100.00,10,1\n")
    with pytest.raises(CleaningInputError, match="marketing.csv changed since detection"):
        clean(data_dir)
    assert not (data_dir / "processed").exists()


def test_refuses_findings_from_another_contract_version(tmp_path):
    data_dir = make_data(tmp_path)
    detect(data_dir)
    path = data_dir / "quality_reports" / B / "detection" / "detection_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["contract_version"] = "1.1.0"
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(CleaningInputError, match="contract 1.1.0"):
        clean(data_dir)


def test_existing_outputs_need_overwrite(tmp_path):
    data_dir = make_data(tmp_path)
    detect(data_dir)
    clean(data_dir)
    with pytest.raises(FileExistsError, match="--overwrite"):
        clean(data_dir)
    clean(data_dir, overwrite=True)


def _snapshot(data_dir):
    return {p.relative_to(data_dir).as_posix(): p.read_bytes() for p in sorted(data_dir.rglob("*")) if p.is_file()}


def _fail_in(monkeypatch, where):
    if where == "summary":
        monkeypatch.setattr(clean_module, "build_summary",
                            lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
        return
    original = clean_module.TableCleaner.process

    def failing(self, chunk, plan_only=False):
        if self.name == where and not plan_only:
            raise OSError("disk full")
        return original(self, chunk, plan_only)
    monkeypatch.setattr(clean_module.TableCleaner, "process", failing)


@pytest.mark.parametrize("where", ["customers", "returns", "summary"])
def test_failure_leaves_previous_outputs_untouched(tmp_path, monkeypatch, where):
    data_dir = make_data(tmp_path, MESSY_CHANGES, MESSY_ADD)
    detect(data_dir)
    clean(data_dir)
    before = _snapshot(data_dir)
    _fail_in(monkeypatch, where)
    with pytest.raises(OSError, match="disk full"):
        clean(data_dir, overwrite=True)
    assert _snapshot(data_dir) == before
    leftovers = [p for p in (data_dir / "processed").iterdir()] + [p for p in (data_dir / "quality_reports").iterdir()]
    assert all(".staging-" not in p.name and ".backup-" not in p.name for p in leftovers)


def test_first_run_failure_creates_nothing(tmp_path, monkeypatch):
    data_dir = make_data(tmp_path)
    detect(data_dir)
    _fail_in(monkeypatch, "returns")
    with pytest.raises(OSError):
        clean(data_dir)
    assert not (data_dir / "processed" / B).exists() and not (data_dir / "quality_reports" / B / "cleaning").exists()
    assert [p.name for p in (data_dir / "quality_reports" / B).iterdir()] == ["detection"]


def test_raw_file_changing_during_the_run_publishes_nothing(tmp_path, monkeypatch):
    data_dir = make_data(tmp_path)
    detect(data_dir)
    original = clean_module.TableCleaner.process

    def tampering(self, chunk, plan_only=False):
        if self.name == "marketing":
            with open(data_dir / "raw" / B / "products.csv", "a", encoding="utf-8") as handle:
                handle.write("\n")
        return original(self, chunk, plan_only)
    monkeypatch.setattr(clean_module.TableCleaner, "process", tampering)
    with pytest.raises(CleaningIntegrityError, match="changed while cleaning was running"):
        clean(data_dir)
    assert not (data_dir / "processed" / B).exists()


def test_integrity_self_check_stops_the_run(tmp_path, monkeypatch):
    """If a kept record linked to a missing parent (a bug), the run stops and publishes nothing."""
    data_dir = make_data(tmp_path, add={"returns": [dict(TINY["returns"][0], return_id="R000009", sale_id="S0000099")]})
    detect(data_dir)
    monkeypatch.setitem(R.HANDLING, "GEN_ORPHAN", "flag")
    with pytest.raises(CleaningIntegrityError, match="returns: kept records do not link to a kept sales record"):
        clean(data_dir)
    assert not (data_dir / "processed" / B).exists()


# ---------- CSV, command line ----------

def test_csv_copies_match_the_main_outputs(tmp_path):
    data_dir = make_data(tmp_path, MESSY_CHANGES, MESSY_ADD)
    detect(data_dir)
    out = clean(data_dir, csv=True)
    sales_csv = pd.read_csv(data_dir / "processed" / B / "sales.csv", dtype=str, keep_default_na=False)
    assert sales_csv.source_row.astype(int).tolist() == out.processed("sales").source_row.tolist()
    assert sales_csv.order_date[0] == "2026-03-05"
    log_csv = pd.read_csv(data_dir / "quality_reports" / B / "cleaning" / "cleaning_log.csv", dtype=str)
    assert len(log_csv) == len(out.log)
    assert (data_dir / "processed" / B / "quarantine" / "sales.csv").is_file()
    assert (data_dir / "processed" / B / "quarantine" / "products.csv").read_text(encoding="utf-8").count("\n") == 1


def test_command_line_with_test_formats(tmp_path, monkeypatch, capsys):
    data_dir = make_data(tmp_path, MESSY_CHANGES, MESSY_ADD)
    detect(data_dir)
    monkeypatch.setattr(clean_module, "ParquetFormat", PickleFormat)
    monkeypatch.setattr(L, "ParquetTableFormat", L.PickleTableFormat)
    assert main(["--business", B, "--data-dir", str(data_dir)]) == 0
    printed = capsys.readouterr().out
    assert "Data cleaning - fashion_retail (contract 1.2.0)" in printed and "quarantined 7" in printed
    assert main(["--business", B, "--data-dir", str(data_dir)]) == 1           # exists, no --overwrite
    assert "--overwrite" in capsys.readouterr().err


def test_command_line_parquet(tmp_path):
    """Requires pyarrow (installed in the project environment): the production formats end to end."""
    data_dir = make_data(tmp_path, MESSY_CHANGES, MESSY_ADD)
    detect_business(B, data_dir, chunk_size=3)
    assert main(["--business", B, "--data-dir", str(data_dir), "--chunk-size", "3", "--csv"]) == 0
    summary = json.loads((data_dir / "quality_reports" / B / "cleaning" / "cleaning_summary.json").read_text("utf-8"))
    out = Outputs(data_dir, summary, L.ParquetTableFormat())
    sales = out.processed("sales")
    assert str(sales.order_date.dtype) == "datetime64[ns]" and str(sales.quantity.dtype) == "Int64"
    assert len(out.quarantine("sales")) == summary["datasets"]["sales"]["quarantined_records"]
    assert len(out.log) == summary["log_entries"]
    reference = clean_tiny(tmp_path / "pickle", MESSY_CHANGES, MESSY_ADD, chunk_size=3)
    for a, b in zip(_all_outputs(reference), _all_outputs(out)):
        pd.testing.assert_frame_equal(a, b)


# ---------- generated data ----------

def test_generated_data_accounting_and_chunk_independence(generated_data_dir, tmp_path):
    results = []
    for chunk_size in (1_000, 3_331):
        data_dir = tmp_path / str(chunk_size)
        shutil.copytree(generated_data_dir / "raw", data_dir / "raw")
        detect(data_dir, chunk_size)
        out = clean(data_dir, chunk_size)
        assert_accounting(out)
        results.append((_all_outputs(out), out.summary["totals"]))
    for a, b in zip(results[0][0], results[1][0]):
        pd.testing.assert_frame_equal(a, b)
    assert results[0][1] == results[1][1]


# ---------- full size (pytest -m slow) ----------

FULL_SIZE_EXPECTED = {   # dataset: (raw, processed, quarantined, removed, corrections, quarantine reasons, flags)
    "products": (405, 405, 0, 0, {"CLN_CATEGORY": 61}, {}, {"CLN_MISSING_KEEP": 8}),
    "customers": (12060, 12000, 0, 60, {"CLN_CATEGORY": 461}, {}, {}),
    "sales": (155201, 153054, 307, 1840,
              {"CLN_CATEGORY": 1530, "CLN_DATE_ISO": 3774, "CLN_DATE_SIBLING": 520, "CLN_NUMBER": 3061,
               "CLN_PRICE_X100": 77, "CLN_QTY_FROM_ARITHMETIC": 230},
              {"CLN_DATE_UNRESOLVED": 307}, {"CLN_MISSING_KEEP": 3827}),
    "returns": (13154, 12901, 188, 65, {"CLN_DATE_ISO": 176, "CLN_REFUND_SIGN": 26},
                {"CLN_DATE_UNRESOLVED": 85, "CLN_ORPHAN": 65, "CLN_PARENT_QUARANTINED": 38}, {}),
    "inventory": (73305, 73305, 0, 0, {}, {}, {}),
    "expenses": (412, 412, 0, 0, {"CLN_NUMBER": 12}, {}, {"CLN_FLAG_ONLY": 4, "CLN_MISSING_KEEP": 16}),
    "marketing": (724, 724, 0, 0, {"CLN_CATEGORY": 36}, {}, {}),
}
FULL_SIZE_TOTALS = {
    "corrections": 9964, "findings": 16592, "findings_corrected": 10297, "findings_flagged": 3855,
    "findings_quarantined": 475, "findings_removed_duplicate": 1965, "processed_records": 252801,
    "quarantined_records": 495, "raw_records": 255261, "removed_duplicates": 1965}


@pytest.mark.slow
def test_full_size_counts_invariants_memory_and_chunk_independence(tmp_path):
    """Full-size Fashion Retail data (default seed), generated here. Exact approved counts (D1 230, D2 77,
    D3 26, D4 520 resolved / 307 quarantined), every invariant, raw data untouched, identical outputs at
    two chunk sizes, and bounded memory: the tracemalloc peak follows the chunk size, not the data size."""
    import tracemalloc

    from pipeline.generate.run import generate

    source = tmp_path / "generated"
    generate(B, data_dir=source, write_samples=False, counterfactual=False)
    runs = {}
    for chunk_size in (50_000, 5_000):
        data_dir = tmp_path / str(chunk_size)
        shutil.copytree(source / "raw", data_dir / "raw")             # raw data only, nothing else
        before = raw_hashes(data_dir)
        detect_business(B, data_dir, part_format=PickleFormat())
        tracemalloc.start()
        try:
            out = clean(data_dir, chunk_size)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert raw_hashes(data_dir) == before
        runs[chunk_size] = (out, peak)

    out = runs[50_000][0]
    for name, (raw, processed, quarantined, removed, corrections, reasons, flags) in FULL_SIZE_EXPECTED.items():
        d = out.ds(name)
        assert (d["raw_records"], d["processed_records"], d["quarantined_records"], d["removed_duplicates"]) == \
            (raw, processed, quarantined, removed), name
        assert (d["corrections_by_rule"], d["quarantined_records_by_reason"], d["flags_by_rule"]) == \
            (corrections, reasons, flags), name
    assert out.summary["totals"] == FULL_SIZE_TOTALS and out.summary["log_entries"] == 16279
    assert_accounting(out)

    sales, products, returns = out.processed("sales"), out.processed("products"), out.processed("returns")
    assert sales.quantity.between(1, 10).all()
    assert ((sales.quantity * sales.unit_price - sales.discount_amount - sales.net_amount).abs() <= 0.01 + 1e-9).all()
    ratio = sales.unit_price / sales.product_id.map(products.set_index("product_id").list_price)
    assert ratio.between(0.5, 2.0).all()
    assert (returns.refund_amount > 0).all() and returns.sale_id.isin(sales.sale_id).all()
    assert out.processed("expenses").vendor.isna().sum() == 16                  # never inferred

    other = runs[5_000][0]
    for a, b in zip(_all_outputs(out), _all_outputs(other)):
        pd.testing.assert_frame_equal(a, b)
    # Measured: about 95 MB at chunk 50,000 and 54 MB at chunk 5,000. What remains at small chunks is the
    # documented per-record state (parent index of kept sales, quarantined keys, D4 dates, findings).
    peaks = {k: v[1] for k, v in runs.items()}
    assert peaks[5_000] < peaks[50_000] * 0.8 and peaks[50_000] < 200 * 2**20, peaks
