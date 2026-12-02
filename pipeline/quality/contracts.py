"""Shared contract infrastructure, used by every business.

A *contract* describes what a business's raw datasets should look like:
tables, columns, keys, relationships, allowed values, thresholds and the
validation rules that apply. This module only provides the building blocks
and the checks that every contract must pass. The contracts themselves are
business-specific and live in ``pipeline/quality/config/<business_id>.py``,
so each business can have its own tables and rules (a cafe does not need the
same schema as a fashion retailer).

What every business shares:
- every table has a ``business_id`` column as its first column;
- every table key and every relationship starts with ``business_id``, so ids
  never need to be unique across businesses;
- every column has a kind (type), and may reference a named vocabulary;
- every validation rule belongs to exactly one quality dimension and one
  issue category, and has a fixed severity and level.

Cleaning (Stage 2.3) adds an optional ``cleaning`` section to a contract
(``CleaningSettings``): the approved, business-specific value corrections and
the required columns that may stay empty. ``validate_cleaning`` checks that
section against the tables. Detection does not use it.
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from core.businesses import BUSINESSES
from pipeline.ingestion.raw_reader import SOURCE_ROW

BUSINESS_ID = "business_id"


class Kind(str, Enum):
    """How a column's values should be interpreted."""

    ID = "id"                 # identifier text, e.g. S0000123
    TEXT = "text"             # free text, e.g. a product name
    CATEGORY = "category"     # value from a controlled vocabulary
    DATE = "date"             # calendar date, stored as ISO YYYY-MM-DD after cleaning
    MONEY = "money"           # amount in the business currency
    INTEGER = "integer"
    DECIMAL = "decimal"
    BOOLEAN = "boolean"


class Dimension(str, Enum):
    """Quality dimensions. Every rule and every finding belongs to exactly one."""

    COMPLETENESS = "completeness"
    VALIDITY = "validity"
    CONSISTENCY = "consistency"
    UNIQUENESS = "uniqueness"
    REFERENTIAL_INTEGRITY = "referential_integrity"


class IssueCategory(str, Enum):
    """What kind of problem a finding describes."""

    MISSING_VALUE = "missing_value"
    DUPLICATE_RECORD = "duplicate_record"
    INVALID_FORMAT = "invalid_format"
    INCONSISTENT_CATEGORY = "inconsistent_category"
    OUTLIER = "outlier"                          # subtype: business_rule or statistical
    INVALID_REFERENCE = "invalid_reference"      # broken OPTIONAL relationship
    ORPHAN_RECORD = "orphan_record"              # broken MANDATORY relationship
    INCONSISTENT_VALUES = "inconsistent_values"  # cross-field / cross-record business rules


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Level(str, Enum):
    DATASET = "dataset"            # about the file as a whole (e.g. a missing column)
    RECORD = "record"              # about one record as a whole
    CELL = "cell"                  # about one value in one record
    CROSS_DATASET = "cross_dataset"  # about one record, judged against another dataset


class Method(str, Enum):
    DETERMINISTIC = "deterministic_rule"
    STATISTICAL = "statistical"
    CROSS_DATASET = "cross_dataset_lookup"


class CleaningAction(str, Enum):
    """What cleaning did with a value or a record (the cleaning log's ``action`` column)."""

    CORRECT = "corrected"              # value fixed; record kept
    FLAG = "flagged"                   # record kept, value kept or emptied, listed in dq_flags
    QUARANTINE = "quarantined"         # whole record moved to quarantine with its raw values
    REMOVE = "removed_duplicate"       # exact duplicate copy dropped; its primary is kept


class DateWindow(str, Enum):
    """How a date column is checked against the business data window (core.businesses)."""

    WITHIN = "within_window"                    # start <= date <= end
    NOT_AFTER_END = "not_after_window_end"      # date <= end (e.g. signups may predate the data)


# Which dimensions each issue category may count against.
CATEGORY_DIMENSIONS = {
    IssueCategory.MISSING_VALUE: {Dimension.COMPLETENESS},
    IssueCategory.DUPLICATE_RECORD: {Dimension.UNIQUENESS},
    IssueCategory.INVALID_FORMAT: {Dimension.VALIDITY},
    IssueCategory.INCONSISTENT_CATEGORY: {Dimension.CONSISTENCY, Dimension.VALIDITY},  # variant / unknown
    IssueCategory.OUTLIER: {Dimension.VALIDITY},
    IssueCategory.INVALID_REFERENCE: {Dimension.REFERENTIAL_INTEGRITY},
    IssueCategory.ORPHAN_RECORD: {Dimension.REFERENTIAL_INTEGRITY},
    IssueCategory.INCONSISTENT_VALUES: {Dimension.CONSISTENCY},
}


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: Kind
    required: bool = True            # an empty value counts against completeness
    vocabulary: str | None = None    # name of a Vocabulary in the business contract
    min_value: float | None = None   # inclusive
    max_value: float | None = None   # inclusive
    log_values: bool = True          # may original values appear in the cleaning log?
    description: str = ""
    id_pattern: str | None = None    # ID columns: full-string regular expression (no trimming)
    date_window: DateWindow | None = None   # DATE columns: how to check against the data window


@dataclass(frozen=True)
class ForeignKey:
    """A relationship. ``business_id`` is always part of it and is added automatically."""

    columns: tuple[str, ...]
    references_table: str
    references_columns: tuple[str, ...]
    mandatory: bool = True     # True: broken link = orphan record; False: invalid reference

    @property
    def full_columns(self) -> tuple[str, ...]:
        return (BUSINESS_ID, *self.columns)

    @property
    def full_references_columns(self) -> tuple[str, ...]:
        return (BUSINESS_ID, *self.references_columns)


@dataclass(frozen=True)
class RuleSpec:
    """A named validation rule: its dimension, category, severity and level are fixed here."""

    rule_id: str
    dimension: Dimension
    description: str
    columns: tuple[str, ...] = ()
    issue_category: IssueCategory | None = None
    severity: Severity | None = None
    level: Level | None = None
    issue_subtype: str | None = None          # outliers: "business_rule" or "statistical"
    method: Method = Method.DETERMINISTIC


_D, _C, _S, _L, _M = Dimension, IssueCategory, Severity, Level, Method

# Rules that apply to every business, driven by the column specs, keys and relationships.
GENERIC_RULES = (
    RuleSpec("DS_MISSING_COLUMN", _D.VALIDITY, "A column required by the contract is missing from the file",
             issue_category=_C.INVALID_FORMAT, severity=_S.CRITICAL, level=_L.DATASET),
    RuleSpec("DS_UNEXPECTED_COLUMN", _D.VALIDITY, "The file has a column that is not in the contract",
             issue_category=_C.INVALID_FORMAT, severity=_S.LOW, level=_L.DATASET),
    RuleSpec("GEN_BUSINESS_ID", _D.VALIDITY, "business_id is not the business being processed",
             issue_category=_C.INVALID_FORMAT, severity=_S.CRITICAL, level=_L.RECORD),
    RuleSpec("GEN_KEY_MISSING", _D.COMPLETENESS, "A part of the record key is empty",
             issue_category=_C.MISSING_VALUE, severity=_S.CRITICAL, level=_L.RECORD),
    RuleSpec("GEN_MISSING_REQUIRED", _D.COMPLETENESS,
             "A required value is empty (high for date, amount, number and reference columns)",
             issue_category=_C.MISSING_VALUE, severity=_S.MEDIUM, level=_L.CELL),
    RuleSpec("GEN_ID_FORMAT", _D.VALIDITY, "Identifier does not match its declared format (no trimming)",
             issue_category=_C.INVALID_FORMAT, severity=_S.HIGH, level=_L.CELL),
    RuleSpec("GEN_DATE_NONSTANDARD", _D.VALIDITY, "Date is readable but not in ISO YYYY-MM-DD form",
             issue_category=_C.INVALID_FORMAT, severity=_S.MEDIUM, level=_L.CELL),
    RuleSpec("GEN_DATE_AMBIGUOUS", _D.VALIDITY,
             "Numeric date that gives two different valid dates (day-first and month-first)",
             issue_category=_C.INVALID_FORMAT, severity=_S.MEDIUM, level=_L.CELL),
    RuleSpec("GEN_DATE_INVALID", _D.VALIDITY, "Not a recognisable date, or an impossible calendar date",
             issue_category=_C.INVALID_FORMAT, severity=_S.HIGH, level=_L.CELL),
    RuleSpec("GEN_DATE_OUTSIDE_WINDOW", _D.VALIDITY, "Valid date outside the business data window",
             issue_category=_C.OUTLIER, severity=_S.HIGH, level=_L.CELL, issue_subtype="business_rule"),
    RuleSpec("GEN_NUMBER_NONSTANDARD", _D.VALIDITY, "Number stored as text that can be converted (e.g. ₹1,299.00)",
             issue_category=_C.INVALID_FORMAT, severity=_S.MEDIUM, level=_L.CELL),
    RuleSpec("GEN_NUMBER_INVALID", _D.VALIDITY, "Not a number, or a fraction in a whole-number column",
             issue_category=_C.INVALID_FORMAT, severity=_S.HIGH, level=_L.CELL),
    RuleSpec("GEN_BOOLEAN_INVALID", _D.VALIDITY, "Not true or false (any capitalisation)",
             issue_category=_C.INVALID_FORMAT, severity=_S.HIGH, level=_L.CELL),
    RuleSpec("GEN_CATEGORY_VARIANT", _D.CONSISTENCY,
             "Category value differs from the standard only by spaces/capitals, or is an approved alias",
             issue_category=_C.INCONSISTENT_CATEGORY, severity=_S.MEDIUM, level=_L.CELL),
    RuleSpec("GEN_CATEGORY_UNKNOWN", _D.VALIDITY, "Category value is not in the vocabulary or approved aliases",
             issue_category=_C.INCONSISTENT_CATEGORY, severity=_S.HIGH, level=_L.CELL),
    RuleSpec("GEN_RANGE", _D.VALIDITY, "Number outside the contract's minimum or maximum",
             issue_category=_C.OUTLIER, severity=_S.HIGH, level=_L.CELL, issue_subtype="business_rule"),
    RuleSpec("GEN_DUPLICATE_EXACT", _D.UNIQUENESS, "Same key and identical content as an earlier record",
             issue_category=_C.DUPLICATE_RECORD, severity=_S.HIGH, level=_L.RECORD),
    RuleSpec("GEN_DUPLICATE_CONFLICT", _D.UNIQUENESS, "Same key as an earlier record but different content",
             issue_category=_C.DUPLICATE_RECORD, severity=_S.CRITICAL, level=_L.RECORD),
    RuleSpec("GEN_ORPHAN", _D.REFERENTIAL_INTEGRITY, "Mandatory relationship points to a record that does not exist",
             issue_category=_C.ORPHAN_RECORD, severity=_S.CRITICAL, level=_L.RECORD,
             method=_M.CROSS_DATASET),
    RuleSpec("GEN_INVALID_REFERENCE", _D.REFERENTIAL_INTEGRITY,
             "Optional relationship points to a record that does not exist",
             issue_category=_C.INVALID_REFERENCE, severity=_S.MEDIUM, level=_L.CELL,
             method=_M.CROSS_DATASET),
)
GENERIC_RULES_BY_ID = {r.rule_id: r for r in GENERIC_RULES}


@dataclass(frozen=True)
class TableContract:
    name: str
    columns: tuple[ColumnSpec, ...]      # excluding business_id, which is added automatically
    key: tuple[str, ...]                 # excluding business_id
    foreign_keys: tuple[ForeignKey, ...] = ()
    rules: tuple[RuleSpec, ...] = ()
    date_column: str | None = None       # the date that places a record in the business period
    description: str = ""

    @property
    def all_columns(self) -> tuple[ColumnSpec, ...]:
        return (ColumnSpec(BUSINESS_ID, Kind.ID, description="Owning business"), *self.columns)

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.all_columns)

    @property
    def key_columns(self) -> tuple[str, ...]:
        return (BUSINESS_ID, *self.key)

    def column(self, name: str) -> ColumnSpec:
        for spec in self.all_columns:
            if spec.name == name:
                return spec
        raise KeyError(f"{self.name} has no column '{name}'")

    def check_header(self, header: list[str]) -> dict[str, list[str]]:
        """Compare a raw file header with the contract. Order is reported but not required."""
        expected = list(self.column_names)
        return {
            "missing": [c for c in expected if c not in header],
            "unexpected": [c for c in header if c not in expected],
            "order_differs": [] if header == expected else ["column order differs from contract"],
        }


def normalise_label(value: str) -> str:
    """Deterministic comparison form of a label: trim, collapse inner spaces, ignore case.

    This is NOT fuzzy matching: two labels are treated as the same only if they are
    identical apart from surrounding/repeated spaces and letter case.
    """
    return " ".join(str(value).split()).casefold()


@dataclass(frozen=True)
class Vocabulary:
    """Allowed values of a category column plus explicitly approved aliases."""

    name: str
    canonical: tuple[str, ...]
    aliases: Mapping[str, str] = field(default_factory=dict)   # alias -> canonical value

    def lookup_table(self) -> dict[str, str]:
        """normalised label -> canonical value, for canonical values and approved aliases."""
        table = {normalise_label(v): v for v in self.canonical}
        for alias, target in self.aliases.items():
            table[normalise_label(alias)] = target
        return table


# ---------- Cleaning settings (Stage 2.3) ----------


@dataclass(frozen=True)
class QuantityFromArithmetic:
    """Out-of-range quantity set to (net + discount) / unit_price when that is a whole number within
    the quantity column's range and the line arithmetic then holds (money tolerance)."""

    table: str
    quantity: str
    unit_price: str
    discount: str
    net: str


@dataclass(frozen=True)
class PriceScale:
    """unit_price divided by ``factor`` when the result is within the approved ratio of the linked
    list price AND the line arithmetic then holds."""

    table: str
    unit_price: str
    quantity: str
    discount: str
    net: str
    link_column: str           # relationship column to the table that holds the list price
    list_table: str
    list_price: str
    factor: float = 100.0


@dataclass(frozen=True)
class RefundSign:
    """A negative refund made positive when its absolute value equals the expected refund
    (sale net x returned quantity / sold quantity, rounded to 2 decimals)."""

    table: str
    refund: str
    quantity: str
    link_column: str
    sale_table: str
    sale_quantity: str
    sale_net: str


@dataclass(frozen=True)
class GroupDates:
    """An ambiguous date resolved when the other kept records of the same group agree on exactly one
    readable date that is one of its two readings."""

    table: str
    date_column: str
    group_column: str


@dataclass(frozen=True)
class CleaningSettings:
    """Approved cleaning switches of one business. A correction that is None is not applied."""

    quantity_from_arithmetic: QuantityFromArithmetic | None = None
    price_scale: PriceScale | None = None
    refund_sign: RefundSign | None = None
    group_dates: GroupDates | None = None
    # required (table, column) pairs that are kept empty and flagged instead of quarantined
    keep_when_missing: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class BusinessContract:
    business_id: str
    contract_version: str
    tables: Mapping[str, TableContract]
    vocabularies: Mapping[str, Vocabulary]
    thresholds: Mapping[str, Any]
    description: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)   # business-specific approved mappings
    cleaning: CleaningSettings | None = None                  # Stage 2.3 cleaning switches

    def table(self, name: str) -> TableContract:
        try:
            return self.tables[name]
        except KeyError:
            raise KeyError(f"Contract '{self.business_id}' has no table '{name}'") from None

    def rule(self, rule_id: str) -> RuleSpec:
        """A generic or table-specific rule by id."""
        if rule_id in GENERIC_RULES_BY_ID:
            return GENERIC_RULES_BY_ID[rule_id]
        for table in self.tables.values():
            for rule in table.rules:
                if rule.rule_id == rule_id:
                    return rule
        raise KeyError(f"Contract '{self.business_id}' has no rule '{rule_id}'")

    @property
    def load_order(self) -> list[str]:
        """Tables in declaration order, except that a referenced table always comes first."""
        order: list[str] = []
        pending = list(self.tables)
        while pending:
            for name in pending:
                if all(fk.references_table in order or fk.references_table == name
                       for fk in self.tables[name].foreign_keys):
                    order.append(name)
                    pending.remove(name)
                    break
            else:
                raise ValueError(f"Circular relationships between tables: {sorted(pending)}")
        return order


def validate_contract(contract: BusinessContract) -> list[str]:
    """Return a list of problems with a contract (empty list = valid)."""
    problems = []
    if contract.business_id not in BUSINESSES:
        problems.append(f"business_id '{contract.business_id}' is not registered in core.businesses")

    for vocab in contract.vocabularies.values():
        canonical = {normalise_label(v) for v in vocab.canonical}
        if len(canonical) != len(vocab.canonical):
            problems.append(f"vocabulary {vocab.name}: canonical values collide after normalisation")
        for alias, target in vocab.aliases.items():
            if target not in vocab.canonical:
                problems.append(f"vocabulary {vocab.name}: alias '{alias}' points to unknown '{target}'")
            if normalise_label(alias) in canonical:
                problems.append(f"vocabulary {vocab.name}: alias '{alias}' is already a canonical value")

    for name, table in contract.tables.items():
        if table.name != name:
            problems.append(f"table registered as '{name}' is named '{table.name}'")
        names = [c.name for c in table.columns]
        if BUSINESS_ID in names or SOURCE_ROW in names:
            problems.append(f"{name}: '{BUSINESS_ID}'/'{SOURCE_ROW}' are added automatically; do not declare them")
        if len(set(names)) != len(names):
            problems.append(f"{name}: duplicate column names")
        for col in table.key:
            if col not in names:
                problems.append(f"{name}: key column '{col}' is not a column")
        if table.date_column and table.date_column not in names:
            problems.append(f"{name}: date_column '{table.date_column}' is not a column")
        for spec in table.columns:
            if spec.vocabulary and spec.vocabulary not in contract.vocabularies:
                problems.append(f"{name}.{spec.name}: unknown vocabulary '{spec.vocabulary}'")
            if spec.kind is Kind.CATEGORY and not spec.vocabulary:
                problems.append(f"{name}.{spec.name}: category columns need a vocabulary")
            if spec.id_pattern is not None:
                if spec.kind is not Kind.ID:
                    problems.append(f"{name}.{spec.name}: id_pattern is only allowed on ID columns")
                try:
                    re.compile(spec.id_pattern)
                except re.error as error:
                    problems.append(f"{name}.{spec.name}: id_pattern does not compile ({error})")
            if spec.date_window is not None and spec.kind is not Kind.DATE:
                problems.append(f"{name}.{spec.name}: date_window is only allowed on DATE columns")
        for col in table.key:
            if col in names and not table.column(col).required:
                problems.append(f"{name}: key column '{col}' must be required")
        for fk in table.foreign_keys:
            target = contract.tables.get(fk.references_table)
            if target is None:
                problems.append(f"{name}: relationship to unknown table '{fk.references_table}'")
                continue
            if len(fk.columns) != len(fk.references_columns):
                problems.append(f"{name}: relationship column counts differ")
            for col in fk.columns:
                if col not in names:
                    problems.append(f"{name}: relationship column '{col}' is not a column")
                elif fk.mandatory and not table.column(col).required:
                    problems.append(f"{name}: mandatory relationship column '{col}' must be required")
            if tuple(fk.references_columns) != tuple(target.key):
                problems.append(f"{name}: relationship must reference the key of '{target.name}'")
        rule_ids = [r.rule_id for r in table.rules]
        if len(set(rule_ids)) != len(rule_ids):
            problems.append(f"{name}: duplicate rule ids")
        for rule in table.rules:
            for col in rule.columns:
                if col not in names:
                    problems.append(f"{name}: rule {rule.rule_id} uses unknown column '{col}'")

    for rule in [*GENERIC_RULES, *(r for t in contract.tables.values() for r in t.rules)]:
        if rule.issue_category is None or rule.severity is None or rule.level is None:
            problems.append(f"rule {rule.rule_id}: issue_category, severity and level are required")
        elif rule.dimension not in CATEGORY_DIMENSIONS[rule.issue_category]:
            problems.append(f"rule {rule.rule_id}: dimension {rule.dimension.value} does not fit "
                            f"category {rule.issue_category.value}")
        if rule.issue_category is IssueCategory.OUTLIER and rule.issue_subtype not in ("business_rule", "statistical"):
            problems.append(f"rule {rule.rule_id}: outliers need subtype 'business_rule' or 'statistical'")

    all_rules = [r.rule_id for r in GENERIC_RULES] + [r.rule_id for t in contract.tables.values() for r in t.rules]
    if len(set(all_rules)) != len(all_rules):
        problems.append("rule ids must be unique across the whole contract")
    try:
        contract.load_order
    except ValueError as error:
        problems.append(str(error))
    problems.extend(validate_cleaning(contract))
    return problems


_NUMBERS = (Kind.MONEY, Kind.DECIMAL, Kind.INTEGER)


def validate_cleaning(contract: BusinessContract) -> list[str]:
    """Problems with a contract's cleaning section (empty list = valid, or no section)."""
    cleaning = contract.cleaning
    if cleaning is None:
        return []
    problems = []

    def column(label, table, name, kinds):
        target = contract.tables.get(table)
        if target is None:
            problems.append(f"cleaning {label}: unknown table '{table}'")
            return False
        if name not in target.column_names:
            problems.append(f"cleaning {label}: {table} has no column '{name}'")
            return False
        if target.column(name).kind not in kinds:
            problems.append(f"cleaning {label}: {table}.{name} must be {'/'.join(k.value for k in kinds)}")
            return False
        return True

    def link(label, table, link_column, target):
        fks = contract.tables[table].foreign_keys if table in contract.tables else ()
        if not any(fk.columns == (link_column,) and fk.references_table == target for fk in fks):
            problems.append(f"cleaning {label}: {table}.{link_column} is not a relationship to {target}")

    q = cleaning.quantity_from_arithmetic
    if q is not None:
        ok = all([column("quantity_from_arithmetic", q.table, q.quantity, (Kind.INTEGER,)),
                  *(column("quantity_from_arithmetic", q.table, c, _NUMBERS) for c in (q.unit_price, q.discount, q.net))])
        if ok:
            spec = contract.tables[q.table].column(q.quantity)
            if spec.min_value is None or spec.max_value is None:
                problems.append("cleaning quantity_from_arithmetic: the quantity column needs a minimum and maximum")
    p = cleaning.price_scale
    if p is not None:
        ok = all([column("price_scale", p.table, c, _NUMBERS) for c in (p.unit_price, p.discount, p.net)]
                 + [column("price_scale", p.table, p.quantity, (Kind.INTEGER,)),
                    column("price_scale", p.list_table, p.list_price, _NUMBERS),
                    column("price_scale", p.table, p.link_column, (Kind.ID,))])
        if ok:
            link("price_scale", p.table, p.link_column, p.list_table)
        if not p.factor > 1:
            problems.append("cleaning price_scale: factor must be greater than 1")
        if "unit_price_to_list_price_range" not in contract.thresholds:
            problems.append("cleaning price_scale: threshold 'unit_price_to_list_price_range' is required")
    r = cleaning.refund_sign
    if r is not None:
        ok = all([column("refund_sign", r.table, r.refund, _NUMBERS),
                  column("refund_sign", r.table, r.quantity, (Kind.INTEGER,)),
                  column("refund_sign", r.table, r.link_column, (Kind.ID,)),
                  column("refund_sign", r.sale_table, r.sale_quantity, (Kind.INTEGER,)),
                  column("refund_sign", r.sale_table, r.sale_net, _NUMBERS)])
        if ok:
            link("refund_sign", r.table, r.link_column, r.sale_table)
    g = cleaning.group_dates
    if g is not None:
        column("group_dates", g.table, g.date_column, (Kind.DATE,))
        column("group_dates", g.table, g.group_column, (Kind.ID,))
    for table, name in cleaning.keep_when_missing:
        if column("keep_when_missing", table, name, tuple(Kind)):
            if name in contract.tables[table].key_columns:
                problems.append(f"cleaning keep_when_missing: {table}.{name} is a key column and cannot be kept empty")
    if any(x is not None for x in (q, p, r)) and "money_tolerance" not in contract.thresholds:
        problems.append("cleaning: threshold 'money_tolerance' is required")
    return problems
