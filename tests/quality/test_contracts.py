"""Shared contract infrastructure and the Fashion Retail contract."""

import dataclasses

import pytest

from core.businesses import BUSINESSES
from pipeline.quality.config import get_contract
from pipeline.quality.config.fashion_retail import CONTRACT, SUBCATEGORIES_BY_CATEGORY
from pipeline.quality.contracts import (
    BUSINESS_ID,
    GENERIC_RULES,
    BusinessContract,
    CleaningAction,
    ColumnSpec,
    DateWindow,
    Dimension,
    ForeignKey,
    IssueCategory,
    Kind,
    Level,
    RuleSpec,
    Severity,
    TableContract,
    Vocabulary,
    normalise_label,
    validate_cleaning,
    validate_contract,
)

# ---------- Shared infrastructure ----------


def _mini_contract(**changes):
    vocab = Vocabulary("colour", ("Red", "Blue"), {"Crimson": "Red"})
    parent = TableContract("parent", (ColumnSpec("parent_id", Kind.ID),), key=("parent_id",))
    child = TableContract("child", (ColumnSpec("child_id", Kind.ID), ColumnSpec("parent_id", Kind.ID),
                                    ColumnSpec("colour", Kind.CATEGORY, vocabulary="colour")),
                          key=("child_id",),
                          foreign_keys=(ForeignKey(("parent_id",), "parent", ("parent_id",)),))
    base = dict(business_id="fashion_retail", contract_version="t", tables={"child": child, "parent": parent},
                vocabularies={"colour": vocab}, thresholds={})
    base.update(changes)
    return BusinessContract(**base)


def test_business_id_is_added_first_and_in_every_key():
    contract = _mini_contract()
    child = contract.table("child")
    assert child.column_names[0] == BUSINESS_ID
    assert child.key_columns == (BUSINESS_ID, "child_id")
    fk = child.foreign_keys[0]
    assert fk.full_columns == (BUSINESS_ID, "parent_id")
    assert fk.full_references_columns == (BUSINESS_ID, "parent_id")


def test_load_order_puts_referenced_tables_first():
    assert _mini_contract().load_order == ["parent", "child"]


def test_valid_mini_contract_has_no_problems():
    assert validate_contract(_mini_contract()) == []


@pytest.mark.parametrize("breakage, message", [
    (dict(business_id="no_such_business"), "not registered"),
    (dict(vocabularies={"colour": Vocabulary("colour", ("Red",), {"Crimson": "Scarlet"})}), "unknown 'Scarlet'"),
    (dict(vocabularies={"colour": Vocabulary("colour", ("Red", "Blue"), {"red ": "Red"})}), "already a canonical"),
    (dict(vocabularies={"colour": Vocabulary("colour", ("Red", "RED"))}), "collide"),
])
def test_contract_validation_catches_mistakes(breakage, message):
    problems = validate_contract(_mini_contract(**breakage))
    assert any(message in p for p in problems), problems


def test_contract_validation_catches_bad_tables():
    bad_child = TableContract("child", (ColumnSpec("child_id", Kind.ID), ColumnSpec("colour", Kind.CATEGORY)),
                              key=("missing_col",),
                              foreign_keys=(ForeignKey(("parent_id",), "nowhere", ("x",)),))
    problems = validate_contract(_mini_contract(tables={"child": bad_child}))
    joined = " | ".join(problems)
    for expected in ("key column 'missing_col'", "need a vocabulary", "unknown table 'nowhere'"):
        assert expected in joined


def test_declaring_business_id_or_source_row_is_rejected():
    table = TableContract("t", (ColumnSpec("business_id", Kind.ID), ColumnSpec("source_row", Kind.INTEGER)),
                          key=("business_id",))
    assert any("added automatically" in p for p in validate_contract(_mini_contract(tables={"t": table})))


def test_normalise_label_is_exact_apart_from_spaces_and_case():
    assert normalise_label("  Ethnic   WEAR ") == "ethnic wear"
    assert normalise_label("Dress") != normalise_label("Dresses")       # no fuzzy matching
    assert normalise_label("Foot Wear") != normalise_label("Footwear")


def test_generic_rules_each_belong_to_one_dimension():
    ids = [r.rule_id for r in GENERIC_RULES]
    assert len(ids) == len(set(ids))
    assert {r.dimension for r in GENERIC_RULES} == set(Dimension)


def test_contracts_are_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        CONTRACT.table("sales").key = ("x",)


# ---------- Fashion Retail contract ----------


def test_fashion_retail_contract_is_valid_and_registered():
    assert get_contract("fashion_retail") is CONTRACT
    assert CONTRACT.business_id in BUSINESSES
    assert validate_contract(CONTRACT) == []
    with pytest.raises(ValueError):
        get_contract("cafe")                       # other businesses are not implemented yet


def test_contract_columns_match_raw_headers(raw_tables):
    assert set(raw_tables) == set(CONTRACT.tables)
    for name, raw in raw_tables.items():
        assert list(CONTRACT.table(name).column_names) == raw.header, name
        assert CONTRACT.table(name).check_header(raw.header) == {"missing": [], "unexpected": [], "order_differs": []}


def test_relationships_and_load_order():
    assert CONTRACT.load_order == ["products", "customers", "sales", "returns", "inventory", "expenses",
                                   "marketing"]
    links = {(t.name, fk.columns, fk.references_table) for t in CONTRACT.tables.values() for fk in t.foreign_keys}
    assert links == {("sales", ("customer_id",), "customers"), ("sales", ("product_id",), "products"),
                     ("returns", ("sale_id",), "sales"), ("inventory", ("product_id",), "products")}
    assert CONTRACT.table("inventory").key_columns == ("business_id", "snapshot_date", "product_id")


def test_approved_city_aliases_only():
    city = CONTRACT.vocabularies["city"]
    assert dict(city.aliases) == {"Bombay": "Mumbai", "Bangalore": "Bengaluru"}
    assert "New Delhi" in city.canonical and "Delhi" in city.canonical
    lookup = city.lookup_table()
    assert lookup[normalise_label("new delhi")] == "New Delhi"     # not merged into Delhi
    assert lookup[normalise_label(" BOMBAY ")] == "Mumbai"


def test_every_alias_targets_a_canonical_value():
    for vocab in CONTRACT.vocabularies.values():
        for alias, target in vocab.aliases.items():
            assert target in vocab.canonical, (vocab.name, alias)


def test_subcategories_belong_to_known_categories():
    categories = set(CONTRACT.vocabularies["product_category"].canonical)
    assert set(SUBCATEGORIES_BY_CATEGORY) == categories
    flat = [s for subs in SUBCATEGORIES_BY_CATEGORY.values() for s in subs]
    assert len(flat) == len(set(flat)), "a subcategory must belong to exactly one category"
    assert set(CONTRACT.vocabularies["product_subcategory"].canonical) == set(flat)


def test_no_vendor_mapping_is_approved():
    assert CONTRACT.extra["vendor_by_description"] == {}


def test_thresholds_are_present():
    t = CONTRACT.thresholds
    assert t["max_units_per_sales_line"] == 10
    assert t["unit_price_to_list_price_range"] == (0.5, 2.0)
    assert t["expense_outlier_ratio"] == 5.0
    assert t["expense_outlier_excluded_categories"] == ("other",)
    assert t["date_order_min_agreement"] == 0.95
    assert t["expense_outlier_min_observations"] == 5
    assert CONTRACT.table("sales").column("quantity").max_value == t["max_units_per_sales_line"]


def test_every_category_column_has_a_vocabulary():
    for table in CONTRACT.tables.values():
        for spec in table.columns:
            if spec.kind is Kind.CATEGORY:
                assert spec.vocabulary in CONTRACT.vocabularies, (table.name, spec.name)


# ---------- Detection metadata (Checkpoint 2.2) ----------

EXPECTED_GENERIC = {
    "DS_MISSING_COLUMN": ("invalid_format", "critical", "dataset"),
    "DS_UNEXPECTED_COLUMN": ("invalid_format", "low", "dataset"),
    "GEN_BUSINESS_ID": ("invalid_format", "critical", "record"),
    "GEN_KEY_MISSING": ("missing_value", "critical", "record"),
    "GEN_MISSING_REQUIRED": ("missing_value", "medium", "cell"),      # raised to high per column kind
    "GEN_ID_FORMAT": ("invalid_format", "high", "cell"),
    "GEN_DATE_NONSTANDARD": ("invalid_format", "medium", "cell"),
    "GEN_DATE_AMBIGUOUS": ("invalid_format", "medium", "cell"),
    "GEN_DATE_INVALID": ("invalid_format", "high", "cell"),
    "GEN_DATE_OUTSIDE_WINDOW": ("outlier", "high", "cell"),
    "GEN_NUMBER_NONSTANDARD": ("invalid_format", "medium", "cell"),
    "GEN_NUMBER_INVALID": ("invalid_format", "high", "cell"),
    "GEN_BOOLEAN_INVALID": ("invalid_format", "high", "cell"),
    "GEN_CATEGORY_VARIANT": ("inconsistent_category", "medium", "cell"),
    "GEN_CATEGORY_UNKNOWN": ("inconsistent_category", "high", "cell"),
    "GEN_RANGE": ("outlier", "high", "cell"),
    "GEN_DUPLICATE_EXACT": ("duplicate_record", "high", "record"),
    "GEN_DUPLICATE_CONFLICT": ("duplicate_record", "critical", "record"),
    "GEN_ORPHAN": ("orphan_record", "critical", "record"),
    "GEN_INVALID_REFERENCE": ("invalid_reference", "medium", "cell"),
}

EXPECTED_TABLE_RULES = {
    "PRD_COST_BELOW_PRICE": "high", "PRD_SUBCATEGORY_IN_CATEGORY": "medium", "SAL_LINE_ARITHMETIC": "high",
    "SAL_PRICE_VS_LIST": "high", "SAL_ORDER_SAME_DATE": "medium", "RET_AFTER_SALE": "high",
    "RET_TOTAL_QTY_NOT_ABOVE_SALE": "high", "RET_REFUND_MATCHES_SALE": "high", "INV_BALANCE": "high",
    "INV_STOCKOUT_FLAG": "medium", "INV_CARRY_FORWARD": "high", "EXP_AMOUNT_TYPICAL": "medium",
    "MKT_CLICKS_LE_IMPRESSIONS": "high", "MKT_CHANNEL_MATCHES_CAMPAIGN": "medium",
}


def test_generic_rule_catalogue():
    got = {r.rule_id: (r.issue_category.value, r.severity.value, r.level.value) for r in GENERIC_RULES}
    assert got == EXPECTED_GENERIC


def test_table_rule_catalogue():
    got = {r.rule_id: r.severity.value for t in CONTRACT.tables.values() for r in t.rules}
    assert got == EXPECTED_TABLE_RULES
    assert CONTRACT.rule("EXP_AMOUNT_TYPICAL").issue_subtype == "statistical"
    assert CONTRACT.rule("SAL_PRICE_VS_LIST").issue_subtype == "business_rule"
    assert CONTRACT.rule("RET_AFTER_SALE").issue_category is IssueCategory.INCONSISTENT_VALUES


def test_rule_lookup():
    assert CONTRACT.rule("GEN_RANGE").rule_id == "GEN_RANGE"
    assert CONTRACT.rule("INV_CARRY_FORWARD").level is Level.RECORD
    with pytest.raises(KeyError):
        CONTRACT.rule("RET_QTY_NOT_ABOVE_SALE")            # renamed to RET_TOTAL_QTY_NOT_ABOVE_SALE


def test_required_and_optional_fields():
    optional = {(t.name, c.name) for t in CONTRACT.tables.values() for c in t.columns if not c.required}
    assert optional == {("customers", "city"), ("customers", "age_band")}
    assert CONTRACT.table("sales").column("customer_id").required
    assert CONTRACT.table("expenses").column("vendor").required


def test_all_relationships_are_mandatory():
    assert all(fk.mandatory for t in CONTRACT.tables.values() for fk in t.foreign_keys)


def test_id_formats_and_date_windows():
    patterns = {(t.name, c.name): c.id_pattern for t in CONTRACT.tables.values() for c in t.columns
                if c.kind is Kind.ID}
    assert all(patterns.values()), patterns
    assert patterns[("products", "sku")] == r"FR-[A-Z]{3}-\d{4,}"
    windows = {(t.name, c.name): c.date_window for t in CONTRACT.tables.values() for c in t.columns
               if c.kind is Kind.DATE}
    assert windows.pop(("customers", "signup_date")) is DateWindow.NOT_AFTER_END
    assert set(windows.values()) == {DateWindow.WITHIN}


@pytest.mark.parametrize("column, message", [
    (ColumnSpec("x", Kind.TEXT, id_pattern=r"A\d"), "only allowed on ID columns"),
    (ColumnSpec("x", Kind.ID, id_pattern=r"A(\d"), "does not compile"),
    (ColumnSpec("x", Kind.TEXT, date_window=DateWindow.WITHIN), "only allowed on DATE columns"),
])
def test_column_metadata_validation(column, message):
    table = TableContract("t", (ColumnSpec("t_id", Kind.ID), column), key=("t_id",))
    assert any(message in p for p in validate_contract(_mini_contract(tables={"t": table})))


def test_mandatory_link_needs_a_required_column():
    contract = _mini_contract()
    child = contract.table("child")
    optional = TableContract("child", (ColumnSpec("child_id", Kind.ID), ColumnSpec("parent_id", Kind.ID, required=False),
                                       ColumnSpec("colour", Kind.CATEGORY, vocabulary="colour")),
                             key=("child_id",), foreign_keys=child.foreign_keys)
    problems = validate_contract(_mini_contract(tables={"child": optional, "parent": contract.table("parent")}))
    assert any("mandatory relationship column 'parent_id' must be required" in p for p in problems)


def test_optional_key_column_is_rejected():
    table = TableContract("t", (ColumnSpec("t_id", Kind.ID, required=False),), key=("t_id",))
    assert any("key column 't_id' must be required" in p for p in validate_contract(_mini_contract(tables={"t": table})))


@pytest.mark.parametrize("rule, message", [
    (RuleSpec("R1", Dimension.CONSISTENCY, "no metadata"), "are required"),
    (RuleSpec("R2", Dimension.UNIQUENESS, "wrong dimension", (), IssueCategory.INCONSISTENT_VALUES,
              Severity.LOW, Level.RECORD), "does not fit"),
    (RuleSpec("R3", Dimension.VALIDITY, "outlier without subtype", (), IssueCategory.OUTLIER,
              Severity.LOW, Level.RECORD), "subtype"),
])
def test_rule_metadata_validation(rule, message):
    table = TableContract("t", (ColumnSpec("t_id", Kind.ID),), key=("t_id",), rules=(rule,))
    assert any(message in p for p in validate_contract(_mini_contract(tables={"t": table})))


# ---------- Cleaning settings (Stage 2.3) ----------


def test_contract_version_and_cleaning_section():
    assert CONTRACT.contract_version == "1.2.0"
    assert CONTRACT.cleaning is not None and validate_contract(CONTRACT) == []
    assert {a.value for a in CleaningAction} == {"corrected", "flagged", "quarantined", "removed_duplicate"}


def _with_cleaning(**changes):
    return dataclasses.replace(CONTRACT, cleaning=dataclasses.replace(CONTRACT.cleaning, **changes))


def _replace_part(part, **changes):
    return _with_cleaning(**{part: dataclasses.replace(getattr(CONTRACT.cleaning, part), **changes)})


@pytest.mark.parametrize("contract, message", [
    (lambda: _replace_part("quantity_from_arithmetic", table="nope"), "unknown table 'nope'"),
    (lambda: _replace_part("quantity_from_arithmetic", net="nope"), "sales has no column 'nope'"),
    (lambda: _replace_part("quantity_from_arithmetic", quantity="channel"), "sales.channel must be integer"),
    (lambda: _replace_part("price_scale", factor=1.0), "factor must be greater than 1"),
    (lambda: _replace_part("price_scale", link_column="customer_id"), "is not a relationship to products"),
    (lambda: _replace_part("refund_sign", sale_net="nope"), "sales has no column 'nope'"),
    (lambda: _replace_part("refund_sign", link_column="return_id"), "is not a relationship to sales"),
    (lambda: _replace_part("group_dates", date_column="channel"), "sales.channel must be date"),
    (lambda: _with_cleaning(keep_when_missing=(("sales", "sale_id"),)), "sales.sale_id is a key column"),
    (lambda: _with_cleaning(keep_when_missing=(("sales", "nope"),)), "sales has no column 'nope'"),
    (lambda: dataclasses.replace(CONTRACT, thresholds={k: v for k, v in CONTRACT.thresholds.items()
                                                       if k != "unit_price_to_list_price_range"}),
     "threshold 'unit_price_to_list_price_range' is required"),
    (lambda: dataclasses.replace(CONTRACT, thresholds={k: v for k, v in CONTRACT.thresholds.items()
                                                       if k != "money_tolerance"}),
     "threshold 'money_tolerance' is required"),
])
def test_cleaning_validation_catches_mistakes(contract, message):
    problems = validate_contract(contract())
    assert any(message in p for p in problems), problems


def test_cleaning_settings_are_optional_and_immutable():
    assert validate_cleaning(dataclasses.replace(CONTRACT, cleaning=None)) == []
    assert validate_contract(_mini_contract()) == []                      # contracts without cleaning stay valid
    with pytest.raises(dataclasses.FrozenInstanceError):
        CONTRACT.cleaning.keep_when_missing = ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        CONTRACT.cleaning.price_scale.factor = 10.0


def test_cleaning_does_not_change_detection_settings():
    assert CONTRACT.thresholds["unit_price_to_list_price_range"] == (0.5, 2.0)
    assert CONTRACT.extra["vendor_by_description"] == {}
    assert CONTRACT.table("sales").column("quantity").max_value == 10
