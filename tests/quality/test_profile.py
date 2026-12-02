"""Profiling: hand-made data with known answers, plus properties of a generated dataset."""

import json

import pandas as pd
import pytest

from pipeline.ingestion.raw_reader import RawTable, file_sha256, read_raw_file, read_raw_table
from pipeline.quality.config.fashion_retail import CONTRACT
from pipeline.quality.profile import (
    profile_business,
    profile_column,
    profile_duplicates,
    profile_relationships,
    profile_table,
    value_patterns,
)

SALES_HEADER = ("business_id,sale_id,order_id,order_date,customer_id,product_id,quantity,unit_price,"
                "discount_amount,net_amount,channel,payment_method")


def _raw(tmp_path, name, text) -> RawTable:
    path = tmp_path / f"{name}.csv"
    path.write_bytes(text.encode("utf-8"))
    return read_raw_file(path, name)


def _column(values, table="sales", column="quantity", period=None):
    spec = CONTRACT.table(table).column(column)
    return profile_column(pd.Series(values, dtype=str), spec, CONTRACT, period)


def test_missing_counts_treat_blank_and_spaces_as_empty():
    p = _column(["upi", "", "   ", "card"], column="payment_method")
    assert p["missing"] == {"count": 2, "percent": 50.0}
    assert p["distinct_values"] == 2


def test_numeric_profile():
    p = _column(["1", "2", "-3", "500", "abc", "2.5"])["numeric"]
    assert p["plain_numeric_values"] == 5 and p["non_numeric_values"] == 1
    assert p["negative_values"] == 1
    assert p["below_contract_minimum"] == 1          # -3 < 1
    assert p["above_contract_maximum"] == 1          # 500 > 10
    assert p["non_integer_numeric_values"] == 1      # 2.5 in an integer column
    assert p["statistics"]["min"] == -3 and p["statistics"]["max"] == 500


def test_iqr_count_is_not_reported_when_values_have_no_spread():
    p = _column(["1"] * 20 + ["2", "3"])["numeric"]
    assert p["outside_3_iqr_information_only"] is None        # not "2 unusual values"
    spread = _column(["1", "2", "3", "4", "5", "6", "7", "8", "1000"], column="unit_price")["numeric"]
    assert spread["outside_3_iqr_information_only"] == 1


def test_money_text_is_counted_not_parsed():
    p = _column(["₹1,299.00", "1299.00", "499.00", "Rs. 39,634"], column="unit_price")
    assert p["numeric"]["non_numeric_values"] == 2
    patterns = {x["value"]: x["count"] for x in p["numeric"]["non_numeric_patterns"]}
    assert patterns == {"₹9,999.99": 1, "Aa. 99,999": 1}


def test_date_profile_and_business_period():
    period = (pd.Timestamp("2026-01-01").date(), pd.Timestamp("2026-06-30").date())
    p = _column(["2026-01-05", "05/01/2026", "Jan 05, 2026", "2025-12-31", "2026-02-30", ""],
                column="order_date", period=period)["date"]
    assert p["iso_values"] == 3 and p["non_iso_values"] == 2
    assert p["iso_values_not_a_real_date"] == 1                      # 30 February
    assert p["iso_values_outside_business_period"] == 1             # 2025-12-31
    assert (p["min_iso_date"], p["max_iso_date"]) == ("2025-12-31", "2026-01-05")
    assert {x["value"] for x in p["non_iso_patterns"]} == {"99/99/9999", "Aaa 99, 9999"}


def test_category_profile_uses_exact_matching_plus_approved_aliases():
    p = _column(["store", " store ", "ONLINE", "web", "store"], column="channel")["category"]
    assert (p["canonical_values"], p["non_standard_spellings"], p["values_outside_vocabulary"]) == (2, 2, 1)
    assert p["spelling_groups"] == {"online": ["ONLINE"], "store": [" store "]}
    assert p["values_outside_vocabulary_top"] == [{"value": "web", "count": 1}]

    city = _column(["Bombay", "New Delhi", "Delhi", "Bangalore", "Dilli"], table="customers", column="city")
    c = city["category"]
    assert c["spelling_groups"] == {"Bengaluru": ["Bangalore"], "Mumbai": ["Bombay"]}
    assert c["values_outside_vocabulary_top"] == [{"value": "Dilli", "count": 1}]   # no fuzzy matching


def test_patterns_shape_values():
    shapes = value_patterns(pd.Series({"S0000123": 2, "S0000999": 1, " store ": 4}))
    assert shapes.to_dict() == {"A9999999": 3, " aaaaa ": 4}


def test_duplicates_exact_key_and_conflicting(tmp_path):
    rows = [
        "fashion_retail,S1,O1,2026-01-05,C1,P1,1,100.00,0.00,100.00,store,upi",
        "fashion_retail,S1,O1,2026-01-05,C1,P1,1,100.00,0.00,100.00,store,upi",    # exact copy
        "fashion_retail,S2,O2,2026-01-05,C1,P1,1,100.00,0.00,100.00,store,upi",
        "fashion_retail,S2,O2,2026-01-05,C1,P1,1,100.00,0.00,100.00,online,upi",   # same key, different content
        "cafe,S2,O9,2026-01-05,C1,P1,1,100.00,0.00,100.00,store,upi",              # same id, other business
    ]
    raw = _raw(tmp_path, "sales", SALES_HEADER + "\n" + "\n".join(rows) + "\n")
    d = profile_duplicates(raw.data, CONTRACT.table("sales"))
    assert d["exact_duplicate_records"] == 1
    assert d["duplicate_key_records"] == 2          # second S1 and second fashion_retail S2
    assert d["keys_with_conflicting_content"] == 1  # fashion_retail S2 only; cafe S2 is a different key
    assert d["key_columns"] == ["business_id", "sale_id"]


def test_relationships_match_on_business_id_and_id(tmp_path):
    sales = _raw(tmp_path, "sales", SALES_HEADER + "\n"
                 "fashion_retail,S1,O1,2026-01-05,C1,P1,1,100.00,0.00,100.00,store,upi\n"
                 "fashion_retail,S2,O2,2026-01-05,C2,P1,1,100.00,0.00,100.00,store,upi\n"
                 "fashion_retail,S3,O3,2026-01-05,,P1,1,100.00,0.00,100.00,store,upi\n")
    customers = _raw(tmp_path, "customers", "business_id,customer_id,signup_date,city,age_band,loyalty_tier,"
                     "acquisition_channel\nfashion_retail,C1,2025-01-01,Pune,18-24,Gold,email\n"
                     "cafe,C2,2025-01-01,Pune,18-24,Gold,email\n")                 # C2 belongs to another business
    products = _raw(tmp_path, "products", "business_id,product_id,sku,name,category,subcategory,unit_cost,"
                    "list_price\nfashion_retail,P1,SKU1,Item,Tops,Shirt,10.00,20.00\n")
    returns = _raw(tmp_path, "returns", "business_id,return_id,sale_id,return_date,quantity,refund_amount,reason\n"
                   "fashion_retail,R1,S1,2026-01-07,1,100.00,size_issue\n"
                   "fashion_retail,R2,S9,2026-01-07,1,100.00,size_issue\n")
    inventory = _raw(tmp_path, "inventory", ",".join(CONTRACT.table("inventory").column_names) + "\n")
    tables = {"sales": sales, "customers": customers, "products": products, "returns": returns,
              "inventory": inventory}
    rel = profile_relationships(tables, _only(CONTRACT, tables))
    s = rel["sales.customer_id -> customers"]
    assert s == {"join_columns": ["business_id", "customer_id"], "references_checked": 2, "matched": 1,
                 "unmatched": 1, "empty_reference": 1}
    assert rel["returns.sale_id -> sales"]["unmatched"] == 1


def _only(contract, tables):
    """The real contract restricted to the given tables (for small tests)."""
    from dataclasses import replace
    return replace(contract, tables={k: v for k, v in contract.tables.items() if k in tables})


def test_id_and_text_values_are_never_listed(tmp_path):
    raw = _raw(tmp_path, "products", "business_id,product_id,sku,name,category,subcategory,unit_cost,list_price\n"
               "fashion_retail,P0042,FR-TOP-0042,Secret Product Name,Tops,Shirt,10.00,20.00\n")
    text = json.dumps(profile_table(raw, CONTRACT.table("products"), CONTRACT))
    for value in ("P0042", "FR-TOP-0042", "Secret Product Name"):
        assert value not in text
    assert "Tops" in text                                    # category values are listed


# ---------- Generated dataset ----------


def test_full_profile_on_generated_data(raw_tables, generated_data_dir, contract):
    hashes = {n: file_sha256(t.path) for n, t in raw_tables.items()}
    report = profile_business(raw_tables, contract)
    again = profile_business(raw_tables, contract)
    assert report == again                                   # deterministic
    json.dumps(report)                                       # plain JSON types only
    assert list(report["tables"]) == contract.load_order
    for name, table in report["tables"].items():
        raw = raw_tables[name]
        assert table["records"] == raw.records
        assert table["source_row_range"] == [1, raw.records]
        assert table["sha256"] == raw.sha256
        assert table["header"]["missing"] == [] and table["header"]["unexpected"] == []
        assert table["business_id"]["records_with_other_value"] == 0
        assert set(table["column_profiles"]) == set(contract.table(name).column_names)
    assert report["summary"]["records"] == sum(t.records for t in raw_tables.values())
    assert {n: file_sha256(t.path) for n, t in raw_tables.items()} == hashes      # raw files untouched


def test_profile_counts_agree_with_direct_counts(raw_tables, contract):
    """Cross-check a few numbers against straightforward pandas on the same raw text."""
    report = profile_business(raw_tables, contract)
    sales = raw_tables["sales"].data
    returns = raw_tables["returns"].data
    p = report["tables"]["sales"]
    assert p["duplicates"]["exact_duplicate_records"] == int(sales.drop(columns="source_row").duplicated().sum())
    assert p["column_profiles"]["payment_method"]["missing"]["count"] == int((sales["payment_method"].str.strip() == "").sum())
    rel = report["relationships"]["returns.sale_id -> sales"]
    direct = int((~returns["sale_id"].isin(sales["sale_id"])).sum())
    assert rel["unmatched"] == direct
    inventory = report["tables"]["inventory"]
    assert inventory["duplicates"]["duplicate_key_records"] == 0


# ---------- Profiling and detection read raw values the same way ----------

PRICES = ["999.00", "₹1,299.00", "Rs. 39,634", " 12 ", "1,2,3", "100,", "+5", "１２", "١٢٣", "12\n", "1\n2",
          "abc", "1e5", "₹12,34,567.00"]
DATES = ["2026-03-05", " 2026-03-05", "2026/03/05", "05/03/2026", "13/03/2026", "2026-02-30", "2026-03-05\n",
         "\n2026-03-05", "2026-03\n-05", "٢٠٢٦-03-05", "Mar 5, 2026", "05/03-2026", "2026-3-5"]


def _agreement_dataset(tmp_path):
    import copy
    from tests.quality.test_detect_table import TINY, write_dataset
    data = copy.deepcopy(TINY)
    base = data["sales"][0]
    for i, (price, date) in enumerate(zip(PRICES, DATES + DATES[: len(PRICES) - len(DATES)])):
        data["sales"].append(dict(base, sale_id=f"S{100 + i:07d}", order_id=f"O{100 + i:07d}",
                                  unit_price=price, order_date=date))
    return write_dataset(tmp_path / "data", data)


def test_profiling_and_detection_agree_on_representative_values(tmp_path):
    from pipeline.quality.detect import detect_business
    from pipeline.quality.findings import PickleFormat
    data_dir = _agreement_dataset(tmp_path)
    hashes = {p.name: file_sha256(p) for p in (data_dir / "raw" / "fashion_retail").iterdir()}
    findings = PickleFormat.read(detect_business("fashion_retail", data_dir, part_format=PickleFormat()).findings_path)
    sales = read_raw_table("fashion_retail", "sales", data_dir).data
    table = CONTRACT.table("sales")

    def found(rule, column):
        return int(((findings["rule_id"] == rule) & (findings["column"] == column)).sum())

    price = profile_column(sales["unit_price"], table.column("unit_price"), CONTRACT)["numeric"]
    assert price["detection_reading"] == {"standard": price["plain_numeric_values"],
                                          "nonstandard": found("GEN_NUMBER_NONSTANDARD", "unit_price"),
                                          "invalid": found("GEN_NUMBER_INVALID", "unit_price")}
    assert price["detection_reading"]["invalid"] == 9            # 1,2,3  100,  +5  １２  ١٢٣  12\n  1\n2  abc  1e5
    assert price["detection_reading"]["nonstandard"] == 4        # ₹1,299.00  Rs. 39,634  " 12 "  ₹12,34,567.00
    plain = [float(v) for v in sales["unit_price"] if v.replace(".", "", 1).isdigit() and v.isascii()]
    assert price["statistics"]["max"] == max(plain) < 39_634   # only plain values in the statistics

    date = profile_column(sales["order_date"], table.column("order_date"), CONTRACT)["date"]
    assert date["detection_reading"] == {"standard": date["iso_values"] - date["iso_values_not_a_real_date"],
                                         "nonstandard": found("GEN_DATE_NONSTANDARD", "order_date"),
                                         "ambiguous": found("GEN_DATE_AMBIGUOUS", "order_date"),
                                         "invalid": found("GEN_DATE_INVALID", "order_date")}
    assert date["detection_reading"]["ambiguous"] == 1           # 05/03/2026 is never read as a date
    assert date["iso_values_not_a_real_date"] == 1               # 2026-02-30
    assert {file_sha256(p) for p in (data_dir / "raw" / "fashion_retail").iterdir()} == set(hashes.values())


@pytest.mark.parametrize("value,shape", [("12", "integer"), ("-3", "integer"), ("2.50", "decimal"), ("+5", "text"),
                                         ("１２", "text"), ("12\n", "text"), ("1,2,3", "text"), ("2026-03-05", "iso_date"),
                                         ("2026-02-30", "iso_date"), ("٢٠٢٦-03-05", "text"), ("2026-03-05\n", "text"),
                                         ("TRUE", "boolean"), (" true", "text")])
def test_inferred_kind_uses_the_strict_rules(value, shape):
    p = _column([value] * 3, column="unit_price")
    assert p["inferred_kind"] == shape, repr(value)


def test_profiling_never_changes_values(tmp_path):
    values = pd.Series(PRICES, dtype=str)
    before = values.copy()
    _ = profile_column(values, CONTRACT.table("sales").column("unit_price"), CONTRACT)
    pd.testing.assert_series_equal(values, before)
