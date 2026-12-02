"""Profiling: describe raw datasets without changing or judging them.

The profile answers "what does this data look like?" (counts, patterns,
ranges, spellings, duplicates, relationships). It makes no cleaning
decisions; detection rules (Checkpoint 2.3) do that. Counts such as
"outside 3x IQR" are information only.

Privacy: values of ID and free-text columns are never listed, only their
counts and shapes ("patterns"). Category values are listed, because they come
from small controlled vocabularies.

Interpretation: every value is read with the same strict parsers as detection
(pipeline/quality/parsers.py: parse_column, value_shapes), so profiling and
detection always agree on what a raw value is. In particular "+5", "１２",
"1,2,3" or "12\n" are never counted as plain numbers, a line break makes a
date or number invalid, and ambiguous dates (05/03/2026) are counted as
ambiguous, never as valid dates. Profiling only reads: raw values are never
changed (the parsers work on copies).

This module writes nothing: it returns a dictionary. Writing reports is done
by outputs.py, through run.py (Checkpoint 2.6).
"""

import numpy as np
import pandas as pd

from core.businesses import get_business
from pipeline.ingestion.raw_reader import SOURCE_ROW, RawTable
from pipeline.quality.contracts import (
    BUSINESS_ID,
    BusinessContract,
    ColumnSpec,
    Kind,
    TableContract,
    normalise_label,
)
from pipeline.quality.parsers import (
    AMBIGUOUS,
    INVALID,
    ISO_DATE,
    NONSTANDARD,
    STANDARD,
    matches,
    parse_boolean,
    parse_column,
    parse_number,
    value_shapes,
)

PATTERN_LIMIT = 10
VALUE_LIMIT = 25

_NUMERIC_KINDS = {Kind.INTEGER, Kind.DECIMAL, Kind.MONEY}


def _py(value):
    """Convert numpy/pandas scalars to plain Python for JSON."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else round(float(value), 4)
    return value


def _ranked(counts: pd.Series, limit: int) -> list[dict]:
    """Top values by count, ties broken by value, as [{"value", "count"}]."""
    frame = counts.rename("count").rename_axis("value").reset_index()
    frame = frame.sort_values(["count", "value"], ascending=[False, True], kind="stable").head(limit)
    return [{"value": str(v), "count": int(c)} for v, c in zip(frame["value"], frame["count"])]


def value_patterns(counts: pd.Series) -> pd.Series:
    """Shape of each value: digits -> 9, upper-case letters -> A, lower-case letters -> a.

    ``counts`` is value -> count; returns pattern -> total count.
    """
    if counts.empty:
        return counts
    shapes = (counts.index.to_series().astype(str)
              .str.replace(r"[0-9]", "9", regex=True)
              .str.replace(r"[A-Z]", "A", regex=True)
              .str.replace(r"[a-z]", "a", regex=True)
              .str.slice(0, 40))
    return counts.groupby(shapes.to_numpy()).sum()


def _distinct(counts: pd.Series) -> pd.Series:
    """The distinct raw values (as plain strings), aligned with ``counts``."""
    return pd.Series([str(v) for v in counts.index], index=range(len(counts)), dtype=object)


def _status_counts(status: pd.Series, counts: pd.Series, statuses: tuple) -> dict:
    """How many values (weighted by count) the detection parser gives each status."""
    weights = pd.Series(counts.to_numpy(), index=status.index)
    return {s: int(weights[status.eq(s)].sum()) for s in statuses}


def _numeric_profile(values: pd.Series, counts: pd.Series, spec: ColumnSpec,
                     contract: BusinessContract) -> dict:
    distinct = _distinct(counts)
    plain_mask = parse_number(distinct).status.eq(STANDARD).to_numpy()   # plain: -12, 3, 4.50 (strict)
    plain = counts[plain_mask]
    numbers = np.repeat(parse_number(distinct[plain_mask]).value.to_numpy(dtype=float), plain.to_numpy())
    result = {
        "plain_numeric_values": int(plain.sum()),
        "non_numeric_values": int(counts.sum() - plain.sum()),
        "non_numeric_patterns": _ranked(value_patterns(counts[~plain_mask]), PATTERN_LIMIT),
        # Exactly how detection reads this column (same parser): standard / nonstandard / invalid.
        "detection_reading": _status_counts(parse_column(distinct, spec, contract).status, counts,
                                            (STANDARD, NONSTANDARD, INVALID)),
    }
    if spec.kind is Kind.INTEGER:
        whole = parse_number(distinct, integer=True).status.eq(STANDARD).to_numpy()
        result["non_integer_numeric_values"] = int(counts[plain_mask & ~whole].sum())
    if len(numbers):
        q1, q3 = np.percentile(numbers, [25, 75])
        iqr = q3 - q1
        result["statistics"] = {
            "min": _py(numbers.min()),
            "p01": _py(np.percentile(numbers, 1)),
            "p25": _py(q1),
            "median": _py(np.median(numbers)),
            "p75": _py(q3),
            "p99": _py(np.percentile(numbers, 99)),
            "max": _py(numbers.max()),
            "mean": _py(numbers.mean()),
        }
        result["negative_values"] = int((numbers < 0).sum())
        result["zero_values"] = int((numbers == 0).sum())
        result["below_contract_minimum"] = (int((numbers < spec.min_value).sum())
                                            if spec.min_value is not None else None)
        result["above_contract_maximum"] = (int((numbers > spec.max_value).sum())
                                            if spec.max_value is not None else None)
        # With no spread (e.g. almost every quantity is 1) an IQR fence would call every
        # other value unusual, so the count is reported as not meaningful instead.
        result["outside_3_iqr_information_only"] = (
            int(((numbers < q1 - 3 * iqr) | (numbers > q3 + 3 * iqr)).sum()) if iqr > 0 else None)
    return result


def _date_profile(counts: pd.Series, spec: ColumnSpec, contract: BusinessContract, period: tuple | None) -> dict:
    distinct = _distinct(counts)
    reading = parse_column(distinct, spec, contract)
    iso_mask = matches(distinct, ISO_DATE).to_numpy()                   # YYYY-MM-DD shape, ASCII digits only
    standard = reading.status.eq(STANDARD).to_numpy()                   # ISO shape AND a real calendar date
    iso = counts[iso_mask]
    valid = counts[standard]
    valid_dates = pd.Series(reading.value[standard].to_numpy(), dtype="datetime64[ns]")
    result = {
        "iso_values": int(iso.sum()),
        "iso_values_not_a_real_date": int(iso.sum() - valid.sum()),
        "non_iso_values": int(counts.sum() - iso.sum()),
        "non_iso_patterns": _ranked(value_patterns(counts[~iso_mask]), PATTERN_LIMIT),
        "min_iso_date": valid_dates.min().date().isoformat() if len(valid_dates) else None,
        "max_iso_date": valid_dates.max().date().isoformat() if len(valid_dates) else None,
        # Exactly how detection reads this column (same parser). Ambiguous dates are counted as such,
        # never as valid; a line break makes a date invalid.
        "detection_reading": _status_counts(reading.status, counts, (STANDARD, NONSTANDARD, AMBIGUOUS, INVALID)),
    }
    if period is not None:
        start, end = pd.Timestamp(period[0]), pd.Timestamp(period[1])
        outside = valid[((valid_dates < start) | (valid_dates > end)).to_numpy()]
        result["iso_values_outside_business_period"] = int(outside.sum())
    return result


def _category_profile(counts: pd.Series, spec: ColumnSpec, contract: BusinessContract) -> dict:
    vocab = contract.vocabularies[spec.vocabulary]
    lookup = vocab.lookup_table()
    canonical = set(vocab.canonical)
    exact, variant, unknown = 0, 0, 0
    groups: dict[str, set] = {}
    unknown_counts = {}
    for value, count in counts.items():
        value = str(value)
        if value in canonical:
            exact += count
            continue
        target = lookup.get(normalise_label(value))
        if target is None:
            unknown += count
            unknown_counts[value] = count
        else:
            variant += count
            groups.setdefault(target, set()).add(value)
    return {
        "vocabulary": vocab.name,
        "canonical_values": int(exact),
        "non_standard_spellings": int(variant),
        "values_outside_vocabulary": int(unknown),
        "spelling_groups": {k: sorted(v) for k, v in sorted(groups.items())},
        "values_outside_vocabulary_top": _ranked(pd.Series(unknown_counts, dtype="int64"), VALUE_LIMIT),
        "top_values": _ranked(counts, VALUE_LIMIT),
    }


def profile_column(values: pd.Series, spec: ColumnSpec, contract: BusinessContract,
                   period: tuple | None = None) -> dict:
    blank = values.str.strip() == ""
    non_empty = values[~blank]
    counts = non_empty.value_counts(sort=False)
    total = len(values)
    classes = value_shapes(_distinct(counts))
    breakdown = counts.groupby(classes.to_numpy()).sum() if len(counts) else pd.Series(dtype="int64")
    result = {
        "contract_kind": spec.kind.value,
        "required": spec.required,
        "missing": {"count": int(blank.sum()), "percent": round(float(blank.mean() * 100), 3) if total else 0.0},
        "distinct_values": int(len(counts)),
        "inferred_kind": str(breakdown.idxmax()) if len(breakdown) else None,
        "inferred_kind_breakdown": {str(k): int(v) for k, v in sorted(breakdown.items())},
        "values_with_surrounding_spaces": int((non_empty != non_empty.str.strip()).sum()),
    }
    if spec.kind not in (Kind.TEXT,):
        result["patterns"] = _ranked(value_patterns(counts), PATTERN_LIMIT)
    if spec.kind in _NUMERIC_KINDS:
        result["numeric"] = _numeric_profile(non_empty, counts, spec, contract)
    elif spec.kind is Kind.DATE:
        result["date"] = _date_profile(counts, spec, contract, period)
    elif spec.kind is Kind.BOOLEAN:
        readable = parse_boolean(_distinct(counts)).status.eq(STANDARD).to_numpy()
        result["boolean"] = {"values": _ranked(counts, VALUE_LIMIT),
                             "not_true_or_false": int(counts[~readable].sum())}
    elif spec.kind is Kind.CATEGORY:
        result["category"] = _category_profile(counts, spec, contract)
    return result


def profile_duplicates(data: pd.DataFrame, table: TableContract) -> dict:
    content = data.drop(columns=[SOURCE_ROW])
    keys = list(table.key_columns)
    key_dupes = content.duplicated(subset=keys, keep="first")
    distinct = content.drop_duplicates()
    conflicting = distinct[distinct.duplicated(subset=keys, keep=False)]
    return {
        "exact_duplicate_records": int(content.duplicated(keep="first").sum()),
        "duplicate_key_records": int(key_dupes.sum()),
        "keys_with_conflicting_content": int(conflicting[keys].drop_duplicates().shape[0]),
        "records_with_empty_key_part": int((content[keys].apply(lambda s: s.str.strip() == "")).any(axis=1).sum()),
        "key_columns": keys,
    }


def profile_relationships(raw_tables: dict[str, RawTable], contract: BusinessContract) -> dict:
    """Exact-text matching of relationships, before any cleaning (business_id + id)."""
    result = {}
    for name, table in contract.tables.items():
        data = raw_tables[name].data
        for fk in table.foreign_keys:
            target = raw_tables[fk.references_table].data
            child = data[list(fk.full_columns)]
            empty = (child.apply(lambda s: s.str.strip() == "")).any(axis=1)
            target_keys = pd.MultiIndex.from_frame(target[list(fk.full_references_columns)].drop_duplicates())
            present = pd.MultiIndex.from_frame(child[~empty]).isin(target_keys)
            result[f"{name}.{'+'.join(fk.columns)} -> {fk.references_table}"] = {
                "join_columns": list(fk.full_columns),
                "references_checked": int((~empty).sum()),
                "matched": int(present.sum()),
                "unmatched": int((~present).sum()),
                "empty_reference": int(empty.sum()),
            }
    return result


def profile_table(raw: RawTable, table: TableContract, contract: BusinessContract) -> dict:
    business = get_business(contract.business_id)
    period = (business.start_date, business.end_date)
    data = raw.data
    header_check = table.check_header(raw.header)
    columns = {}
    for spec in table.all_columns:
        if spec.name not in data.columns:
            continue
        columns[spec.name] = profile_column(data[spec.name], spec, contract,
                                            period if spec.name == table.date_column else None)
    business_ids = data[BUSINESS_ID] if BUSINESS_ID in data.columns else pd.Series(dtype=str)
    return {
        "file": raw.path.name,
        "sha256": raw.sha256,
        "records": int(raw.records),
        "columns": len(raw.header),
        "source_row_range": [int(data[SOURCE_ROW].min()), int(data[SOURCE_ROW].max())] if raw.records else None,
        "header": header_check,
        "business_id": {
            "expected": contract.business_id,
            "records_with_other_value": int((business_ids != contract.business_id).sum()),
        },
        "duplicates": profile_duplicates(data, table) if not header_check["missing"] else None,
        "column_profiles": columns,
    }


def profile_business(raw_tables: dict[str, RawTable], contract: BusinessContract) -> dict:
    missing = [t for t in contract.tables if t not in raw_tables]
    if missing:
        raise ValueError(f"Missing raw tables for profiling: {missing}")
    business = get_business(contract.business_id)
    tables = {name: profile_table(raw_tables[name], contract.tables[name], contract)
              for name in contract.load_order}
    headers_ok = all(not t["header"]["missing"] for t in tables.values())
    return {
        "report_type": "profiling",
        "stage": "raw",
        "business_id": contract.business_id,
        "contract_version": contract.contract_version,
        "currency": business.currency,
        "business_period": [business.start_date.isoformat(), business.end_date.isoformat()],
        "notes": [
            "Counts describe the data only; detection rules decide what is a problem.",
            "source_row is the 1-based CSV data-record number, header excluded.",
            "Relationship matching here is exact text on business_id + id, before cleaning.",
            "Values of ID and free-text columns are never listed.",
        ],
        "summary": {
            "tables": len(tables),
            "records": sum(t["records"] for t in tables.values()),
            "empty_cells": sum(c["missing"]["count"] for t in tables.values()
                               for c in t["column_profiles"].values()),
            "exact_duplicate_records": sum((t["duplicates"] or {}).get("exact_duplicate_records", 0)
                                           for t in tables.values()),
        },
        "tables": tables,
        "relationships": profile_relationships(raw_tables, contract) if headers_ok else None,
    }
