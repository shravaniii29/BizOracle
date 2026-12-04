"""Trusted access to the processed data. The ONLY module that reads processed tables (roadmap principle 2).

Usage:
    from analytics.data import load_dataset
    ds = load_dataset("fashion_retail")            # refuses unless the data passed validation unchanged

Before reading anything, ``load_dataset`` checks (and refuses with AnalyticsInputError, listing every problem):
1. data/quality_reports/<b>/validation/validation_summary.json exists, is a validation report for this business;
2. its gate is PASS or PASS_WITH_WARNINGS (FAIL, or anything else, refuses);
3. its contract version, the live contract's version and SUPPORTED_CONTRACT_VERSION are all equal (1.2.0);
4. every file read here (processed and quarantine table of each dataset, and the cleaning log) exists and has the
   SHA-256 recorded by validation. After loading, the files are hashed again; a change during the load refuses.

Reads:  data/processed/<b>/<table>{.parquet|.pkl}, data/processed/<b>/quarantine/<table>{...},
        data/quality_reports/<b>/cleaning/cleaning_log{...} (removed-duplicate entries only),
        data/quality_reports/<b>/validation/validation_summary.json
Never:  writes anything, reads raw files, or reads the evaluation answer key.

Coverage (docs/stage-3-kpi-catalogue.md §3): quarantined records are excluded from every KPI and reported in each
result's scope. Their raw text is read with the Stage 2 parsers (pipeline.quality.parsers, the same rules that
validation used). A quarantined record is placed in a period by its readable date; a record whose date is
ambiguous or unreadable is never placed (P-5) and is reported separately, across the window. A record whose filter
attribute cannot be determined is reported as unattributable (P-6). Removed exact duplicates are placed through
the record they copy (the "identical to source_row N" evidence of the cleaning log, checked against the key);
when that cannot be established, they are counted window-wide, never guessed (P-7). Duplicates are counts only.

Expenses and marketing (CP 3.2b, Q-8): when a KPI lists these tables among its coverage tables, coverage also counts
their flags and approved empty values (empty vendor) for the rows in scope, by expense_date / spend_date (and the
marketing_channel filter for marketing). Flagged expense records stay in every total and are reported, never
removed. No other table gains entries, so the coverage of every earlier KPI is unchanged.

CP 3.3 additions (additive): the dataset keeps the validation check summary it already read (``validation``: failed
counts by severity and the per-check results, for the data_quality_context tool) and the table format it was loaded
with (``table_format``, so persisted marts are written in the same format without naming a format class).
``verify_inputs_unchanged`` re-checks, just before outputs are published, that the validation summary still
accepts the data and that every input still has the fingerprint recorded at load.
"""

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from core.businesses import BusinessInfo, get_business
from core.paths import DATA_DIR, processed_dir
from pipeline.ingestion.raw_reader import SOURCE_ROW, file_sha256
from pipeline.quality import clean_log as L
from pipeline.quality import validate_rules as V
from pipeline.quality.clean import cleaning_dir
from pipeline.quality.clean_rules import date_readings
from pipeline.quality.config import get_contract
from pipeline.quality.contracts import Kind
from pipeline.quality.parsers import EMPTY, READABLE, parse_column
from pipeline.quality.validate import stored_schema, validation_dir

SUPPORTED_CONTRACT_VERSION = "1.2.0"
ACCEPTED_GATES = (V.PASS, V.PASS_WITH_WARNINGS)
UNKNOWN = "unknown"                                    # filter value for an approved empty subcategory / payment method
FILTER_KEYS = ("category", "subcategory", "product_id", "channel", "payment_method")
UNKNOWN_ALLOWED = ("subcategory", "payment_method")
DATED, AMBIGUOUS_DATE, UNREADABLE_DATE = "dated", "ambiguous", "unreadable"
TRANSACTION, COHORT = "transaction", "cohort"         # coverage timing: by own date, or by the linked sale's date

APPROVED_EMPTY_TREATMENT = {                           # catalogue §3
    "customer_id": "included in revenue, excluded from customer KPIs",
    "payment_method": "reported as unknown",
    "subcategory": "reported as unknown",
    "vendor": "no effect on totals",
}
_DUPLICATE_EVIDENCE = re.compile(r"identical to source_row (\d+)")
FLAG_ONLY = "CLN_FLAG_ONLY"                            # flagged for review, value kept in totals (cleaning rule)
SPEND_TABLES = {"expenses": "expense_date", "marketing": "spend_date"}   # CP 3.2b coverage additions (Q-8)


class AnalyticsInputError(ValueError):
    """The processed data cannot be trusted for analytics (not validated, changed or inconsistent)."""


@dataclass(frozen=True)
class AnalyticsDataset:
    """Verified processed tables of one business, with the coverage indexes. Treat every frame as read-only
    (pandas copy-on-write keeps derived frames from changing them)."""
    business: BusinessInfo
    contract_version: str
    gate: str
    warnings: int
    tables: MappingProxyType            # processed tables by name
    sale_attributes: pd.DataFrame       # one row per processed sale: sale_id, order_date, attributes, quantity
    return_attributes: pd.DataFrame     # one row per processed return: return fields plus its sale's attributes
    quarantine: MappingProxyType        # coverage index per dataset (see _quarantine_index)
    removed: pd.DataFrame               # removed exact duplicates, placed where reliably possible
    vocabularies: MappingProxyType      # canonical values per filter key (contract vocabularies, product ids)
    subcategories_by_category: MappingProxyType
    fingerprint: dict
    validation: MappingProxyType = field(default_factory=lambda: MappingProxyType({}))  # CP 3.3: check summary
    table_format: object = None                          # CP 3.3: the format the tables were read with

    @property
    def business_id(self) -> str:
        return self.business.business_id

    @property
    def window(self) -> tuple:
        return self.business.start_date, self.business.end_date

    def table(self, name: str) -> pd.DataFrame:
        try:
            return self.tables[name]
        except KeyError:
            raise KeyError(f"no processed table '{name}'") from None


# ---------- loading ----------

def _input_paths(contract, data_dir: Path, suffix: str) -> dict:
    b = contract.business_id
    paths = {}
    for name in contract.load_order:
        paths[f"processed/{name}"] = processed_dir(b, data_dir) / f"{name}{suffix}"
        paths[f"quarantine/{name}"] = processed_dir(b, data_dir) / "quarantine" / f"{name}{suffix}"
    paths["cleaning_log"] = cleaning_dir(b, data_dir) / f"cleaning_log{suffix}"
    return paths


def _digest(obj) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_summary(business_id: str, contract, data_dir: Path) -> tuple[dict, list]:
    path = validation_dir(business_id, data_dir) / "validation_summary.json"
    if not path.is_file():
        raise AnalyticsInputError(f"Analytics refused: no validation summary at {path}. Run validation first.")
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AnalyticsInputError(f"Analytics refused: the validation summary cannot be read ({error})") from None
    problems = []
    if summary.get("report_type") != "validation":
        problems.append(f"{path.name} is not a validation report")
    if summary.get("business_id") != business_id:
        problems.append(f"the validation summary is for '{summary.get('business_id')}', not '{business_id}'")
    if summary.get("gate") not in ACCEPTED_GATES:
        problems.append(f"the validation gate is {summary.get('gate')!r}; analytics needs PASS or PASS_WITH_WARNINGS")
    versions = {"validation summary": summary.get("contract_version"), "live contract": contract.contract_version,
                "analytics": SUPPORTED_CONTRACT_VERSION}
    if len(set(versions.values())) != 1:
        problems.append("contract versions differ: " + ", ".join(f"{k} {v}" for k, v in versions.items()))
    return summary, problems


def load_dataset(business_id: str, data_dir: Path = DATA_DIR, table_format=None) -> AnalyticsDataset:
    """Verify, then load. ``table_format`` defaults to Parquet; PickleTableFormat is for tests only."""
    data_dir = Path(data_dir)
    business = get_business(business_id)
    contract = get_contract(business_id)
    table_format = table_format or L.ParquetTableFormat()
    summary, problems = _check_summary(business_id, contract, data_dir)
    recorded = summary.get("inputs_sha256", {}) if isinstance(summary.get("inputs_sha256"), dict) else {}
    paths = _input_paths(contract, data_dir, table_format.suffix)
    hashes = {}
    for key, path in paths.items():
        if not path.is_file():
            problems.append(f"missing input {key}: {path}")
            continue
        hashes[key] = file_sha256(path)
        if recorded.get(key) is None:
            problems.append(f"the validation summary records no fingerprint for {key}")
        elif hashes[key] != recorded[key]:
            problems.append(f"{key} changed since validation (SHA-256 differs); re-run validation")
    if problems:
        raise AnalyticsInputError("Analytics refused to load the data: " + "; ".join(problems))

    processed, quarantined = {}, {}
    for name in contract.load_order:
        table = contract.table(name)
        processed[name] = table_format.read(paths[f"processed/{name}"], L.processed_columns(table))
        quarantined[name] = _read_quarantine(paths[f"quarantine/{name}"], table_format, table)
    log = table_format.read(paths["cleaning_log"], L.LOG_COLUMNS)
    removed_log = log[log["action"] == "removed_duplicate"].reset_index(drop=True)
    del log

    changed = [key for key, path in paths.items() if file_sha256(path) != hashes[key]]
    if changed:
        raise AnalyticsInputError(f"Analytics refused: inputs changed while loading: {changed}")

    sale_attributes = _sale_attributes(processed["sales"], processed["products"])
    return_attributes = _return_attributes(processed["returns"], sale_attributes)
    quarantine = {name: _quarantine_index(name, quarantined[name], contract, processed, sale_attributes,
                                          quarantined.get("sales"))
                  for name in contract.load_order}
    removed = _removed_index(removed_log, contract, processed, sale_attributes, return_attributes, quarantine)
    vocabularies = {
        "category": tuple(contract.vocabularies["product_category"].canonical),
        "subcategory": tuple(contract.vocabularies["product_subcategory"].canonical) + (UNKNOWN,),
        "channel": tuple(contract.vocabularies["sales_channel"].canonical),
        "payment_method": tuple(contract.vocabularies["payment_method"].canonical) + (UNKNOWN,),
        "product_id": tuple(sorted(processed["products"]["product_id"].dropna().astype(str))),
        "return_reason": tuple(contract.vocabularies["return_reason"].canonical),
    }
    verified = {key: hashes[key] for key in sorted(hashes)}
    fingerprint = {"contract_version": contract.contract_version, "inputs_sha256": verified,
                   "digest": _digest({"contract_version": contract.contract_version, "inputs_sha256": verified})}
    subcategories = {k: tuple(v) for k, v in contract.extra.get("subcategories_by_category", {}).items()}
    return AnalyticsDataset(
        business=business, contract_version=contract.contract_version, gate=summary["gate"],
        warnings=int(summary.get("failed_by_severity", {}).get(V.WARNING, 0)),
        tables=MappingProxyType(processed), sale_attributes=sale_attributes, return_attributes=return_attributes,
        quarantine=MappingProxyType(quarantine), removed=removed, vocabularies=MappingProxyType(vocabularies),
        subcategories_by_category=MappingProxyType(subcategories), fingerprint=fingerprint,
        validation=_validation_view(summary), table_format=table_format)


def _validation_view(summary: dict) -> MappingProxyType:
    """The parts of the validation summary the tools report: failed counts by severity and per-check results."""
    checks = summary.get("checks") if isinstance(summary.get("checks"), dict) else {}
    view = {"failed_by_severity": dict(summary.get("failed_by_severity") or {}),
            "checks": {name: {key: checks[name].get(key) for key in ("severity", "description", "checked", "failed",
                                                                     "not_checkable") if key in checks[name]}
                       for name in sorted(checks) if isinstance(checks[name], dict)}}
    return MappingProxyType(view)


def verify_inputs_unchanged(ds: AnalyticsDataset, data_dir: Path = DATA_DIR) -> None:
    """Refuse (AnalyticsInputError) unless the validation summary still accepts the data and every input file
    still has the SHA-256 recorded when ``ds`` was loaded. Used just before publishing persisted outputs."""
    data_dir = Path(data_dir)
    contract = get_contract(ds.business_id)
    summary, problems = _check_summary(ds.business_id, contract, data_dir)
    recorded = summary.get("inputs_sha256", {}) if isinstance(summary.get("inputs_sha256"), dict) else {}
    expected = ds.fingerprint["inputs_sha256"]
    suffix = (ds.table_format or L.ParquetTableFormat()).suffix
    for key, path in _input_paths(contract, data_dir, suffix).items():
        if not path.is_file():
            problems.append(f"missing input {key}: {path}")
        elif file_sha256(path) != expected.get(key):
            problems.append(f"{key} changed since it was loaded")
        elif recorded.get(key) != expected.get(key):
            problems.append(f"the validation summary no longer records the loaded fingerprint for {key}")
    if problems:
        raise AnalyticsInputError("Analytics refused: inputs changed: " + "; ".join(problems))


def _read_quarantine(path: Path, table_format, table) -> pd.DataFrame:
    """Quarantine tables keep the raw columns as text; their columns are taken from the stored file."""
    schema = stored_schema(path, table_format)
    reserved = (SOURCE_ROW, L.QUARANTINE_REASONS, L.FINDING_IDS)
    header = ([name for name, _ in schema if name not in reserved] if schema
              else [spec.name for spec in table.all_columns])
    return table_format.read(path, L.quarantine_columns(header))


# ---------- attributes of processed sales and returns ----------

def _sale_attributes(sales: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Per processed sale: the attributes used by filters (empty subcategory and payment method as 'unknown')."""
    product_info = products.drop_duplicates("product_id")[["product_id", "category", "subcategory"]]
    out = sales[["sale_id", "order_id", "order_date", "product_id", "channel", "payment_method", "customer_id",
                 "quantity", SOURCE_ROW, L.DQ_FLAGS]].merge(product_info, on="product_id", how="left")
    out["subcategory"] = out["subcategory"].where(out["subcategory"].notna(), UNKNOWN)
    out["payment_method"] = out["payment_method"].where(out["payment_method"].notna(), UNKNOWN)
    out["order_date"] = pd.to_datetime(out["order_date"])
    return out.reset_index(drop=True)


def _return_attributes(returns: pd.DataFrame, sale_attributes: pd.DataFrame) -> pd.DataFrame:
    """Per processed return: its fields plus the attributes and order_date of the sale it reverses
    (inner join on sale_id, as core.metrics does)."""
    sale_cols = ["sale_id", "order_date", "product_id", "category", "subcategory", "channel", "payment_method"]
    out = returns[["return_id", "sale_id", "return_date", "quantity", "refund_amount", "reason", SOURCE_ROW,
                   L.DQ_FLAGS]].merge(sale_attributes[sale_cols].drop_duplicates("sale_id"), on="sale_id",
                                      how="inner")
    out["return_date"] = pd.to_datetime(out["return_date"])
    return out.reset_index(drop=True)


# ---------- coverage indexes ----------

def _parsed(frame: pd.DataFrame, table, column: str, contract):
    raw = frame[column].fillna("").astype(str)
    return raw, parse_column(raw, table.column(column), contract)


def _quarantine_index(name, frame, contract, processed, sale_attributes, quarantined_sales) -> pd.DataFrame:
    """One row per quarantined record: its date (or why it has none), readable amounts, filter attributes and,
    for returns, the order date of the linked sale. Unreadable values stay missing; nothing is guessed."""
    table = contract.table(name)
    n = len(frame)
    out = pd.DataFrame({"dataset": [name] * n, SOURCE_ROW: frame[SOURCE_ROW].astype("int64").to_numpy()})
    date_column = table.date_column
    if date_column and n:
        raw, parsed = _parsed(frame, table, date_column, contract)
        dates, status = [], []
        for value, s, text in zip(parsed.value, parsed.status, raw):
            if s in READABLE and pd.notna(value):
                dates.append(pd.Timestamp(value)), status.append(DATED)
            else:
                dates.append(pd.NaT), status.append(AMBIGUOUS_DATE if date_readings(text) else UNREADABLE_DATE)
        out["date"], out["date_status"] = pd.to_datetime(pd.Series(dates, dtype="datetime64[ns]")), status
    else:
        out["date"], out["date_status"] = pd.Series([pd.NaT] * n, dtype="datetime64[ns]"), [UNREADABLE_DATE] * n
    for spec in table.columns:
        if spec.kind in (Kind.MONEY, Kind.INTEGER) and n:
            _, parsed = _parsed(frame, table, spec.name, contract)
            values = pd.to_numeric(parsed.value, errors="coerce").astype("float64").to_numpy()
            out[spec.name] = np.where(parsed.status.isin(READABLE).to_numpy(), values, np.nan)
    if name == "sales":
        out = _with_sale_attributes(out, frame, table, contract, processed["products"])
        if n and {"unit_price", "quantity"} <= set(out.columns):
            out["gross"] = out["unit_price"] * out["quantity"]
    elif name == "returns":
        out["sale_id"] = frame["sale_id"].fillna("").astype(str).str.strip().replace("", None).to_numpy()
        if "reason" in frame and n:
            _, parsed = _parsed(frame, table, "reason", contract)
            out["reason"] = [v if s in READABLE else None for v, s in zip(parsed.value, parsed.status)]
        linked = _linked_sales(sale_attributes, quarantined_sales, contract, processed["products"])
        out = out.merge(linked, on="sale_id", how="left")
    return out


def _with_sale_attributes(out, frame, table, contract, products) -> pd.DataFrame:
    """Filter attributes of quarantined sales. Empty payment method -> 'unknown' (approved empty value);
    an unreadable value -> None (unattributable). Category and subcategory come from the processed product."""
    n = len(frame)
    if n == 0:
        for column in FILTER_KEYS:
            out[column] = pd.Series([], dtype=object)
        return out
    out["product_id"] = frame["product_id"].fillna("").astype(str).str.strip().replace("", None).to_numpy()
    for column in ("channel", "payment_method"):
        _, parsed = _parsed(frame, table, column, contract)
        values = []
        for v, s in zip(parsed.value, parsed.status):
            if s in READABLE:
                values.append(v)
            elif s == EMPTY and column in UNKNOWN_ALLOWED:
                values.append(UNKNOWN)
            else:
                values.append(None)
        out[column] = values
    info = products.drop_duplicates("product_id").set_index("product_id")
    category = info["category"].to_dict()
    subcategory = info["subcategory"].where(info["subcategory"].notna(), UNKNOWN).to_dict()
    out["category"] = [category.get(p) for p in out["product_id"]]
    out["subcategory"] = [subcategory.get(p) for p in out["product_id"]]
    return out


def _linked_sales(sale_attributes, quarantined_sales, contract, products) -> pd.DataFrame:
    """sale_id -> attributes and order date of the sale a return reverses: the processed sale, otherwise the
    first quarantined record with that sale_id (lowest source_row)."""
    columns = ["product_id", "category", "subcategory", "channel", "payment_method"]
    kept = sale_attributes[["sale_id", "order_date"] + columns].drop_duplicates("sale_id").copy()
    kept = kept.rename(columns={"order_date": "sale_date"})
    kept["sale_date_status"] = DATED
    parts = [kept]
    if quarantined_sales is not None and len(quarantined_sales):
        q = _quarantine_index("sales", quarantined_sales, contract, {"products": products}, sale_attributes, None)
        q["sale_id"] = quarantined_sales["sale_id"].fillna("").astype(str).str.strip().replace("", None).to_numpy()
        q = q[q["sale_id"].notna() & ~q["sale_id"].isin(kept["sale_id"])].sort_values(SOURCE_ROW, kind="stable")
        q = q.drop_duplicates("sale_id").rename(columns={"date": "sale_date", "date_status": "sale_date_status"})
        parts.append(q[["sale_id", "sale_date", "sale_date_status"] + columns])
    return pd.concat(parts, ignore_index=True)


def _removed_index(log, contract, processed, sale_attributes, return_attributes, quarantine) -> pd.DataFrame:
    """Removed exact duplicates, each placed through the record it copies when that is certain: the log's
    evidence names exactly one source_row, a kept (processed or quarantined) record of the same dataset has that
    source_row, and its key equals the duplicate's record_key. Otherwise placed = False (counted window-wide)."""
    rows = []
    attr_columns = list(FILTER_KEYS) + ["date", "sale_date", "sale_date_status"]
    named = {}                                          # dataset -> source_rows named by the evidence
    for entry in log.itertuples(index=False):
        match = _DUPLICATE_EVIDENCE.fullmatch(str(entry.evidence or ""))
        if match:
            named.setdefault(entry.dataset, set()).add(int(match.group(1)))
    lookups = {}                                        # dataset -> {source_row: key text} for named records only
    for name in contract.load_order:
        table = contract.table(name)
        frame = processed[name]
        frame = frame[frame[SOURCE_ROW].isin(named.get(name, set()))]
        keys = [ "|".join(str(v) for v in values) for values in frame[list(table.key)].itertuples(index=False)]
        lookups[name] = dict(zip(frame[SOURCE_ROW].astype("int64"), keys))
    sale_by_row = sale_attributes.set_index(SOURCE_ROW)
    return_by_row = return_attributes.set_index(SOURCE_ROW)
    for entry in log.itertuples(index=False):
        name = entry.dataset
        record = {"dataset": name, SOURCE_ROW: getattr(entry, SOURCE_ROW), "placed": False}
        record.update({c: None for c in attr_columns})
        match = _DUPLICATE_EVIDENCE.fullmatch(str(entry.evidence or ""))
        if match and name in lookups:
            primary = int(match.group(1))
            if lookups[name].get(primary) is not None and lookups[name][primary] == entry.record_key:
                record.update(_placement(name, primary, contract, processed, sale_by_row, return_by_row))
            else:
                q = quarantine.get(name)
                hit = q[q[SOURCE_ROW] == primary] if q is not None and len(q) else None
                if hit is not None and len(hit) == 1 and hit.iloc[0].get("date_status") == DATED:
                    row = hit.iloc[0]
                    record.update({c: row.get(c) for c in attr_columns if c in row.index})
                    record["placed"] = True
        rows.append(record)
    columns = ["dataset", SOURCE_ROW, "placed"] + attr_columns
    out = pd.DataFrame(rows, columns=columns)
    for column in ("date", "sale_date"):
        out[column] = pd.to_datetime(out[column])
    return out


def _placement(name, primary, contract, processed, sale_by_row, return_by_row) -> dict:
    if name == "sales" and primary in sale_by_row.index:
        row = sale_by_row.loc[primary]
        return {"placed": True, "date": row["order_date"], **{c: row[c] for c in FILTER_KEYS}}
    if name == "returns" and primary in return_by_row.index:
        row = return_by_row.loc[primary]
        return {"placed": True, "date": row["return_date"], "sale_date": row["order_date"],
                "sale_date_status": DATED, **{c: row[c] for c in FILTER_KEYS}}
    table = contract.table(name)
    frame = processed[name]
    if table.date_column:
        hit = frame[frame[SOURCE_ROW] == primary]
        if len(hit) == 1 and pd.notna(hit.iloc[0][table.date_column]):
            return {"placed": True, "date": pd.Timestamp(hit.iloc[0][table.date_column])}
    return {"placed": False}


# ---------- scope helpers ----------

def filter_match(frame: pd.DataFrame, filters: dict) -> tuple[np.ndarray, np.ndarray]:
    """(matches, undetermined) per row. A missing attribute (None) is undetermined, never a match."""
    n = len(frame)
    match, undetermined = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
    for key, value in filters.items():
        if key not in frame.columns:
            undetermined |= True
            match &= False
            continue
        column = frame[key]
        missing = column.isna().to_numpy()
        undetermined |= missing
        match &= (column.astype(object) == value).to_numpy() & ~missing
    return match, undetermined & ~match


def _in_period(dates: pd.Series, period) -> np.ndarray:
    """Inclusive date test; missing dates are never in a period."""
    values = dates.to_numpy(dtype="datetime64[ns]") if len(dates) else np.array([], dtype="datetime64[ns]")
    start, end = np.datetime64(period.start, "ns"), np.datetime64(period.end, "ns")
    return (values >= start) & (values <= end)          # NaT compares False


def _money(values) -> float:
    values = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(math.fsum(values), 2)


def _amounts(frame: pd.DataFrame, measures: tuple) -> dict:
    out = {}
    for column in measures:
        if column not in frame.columns:
            continue
        values = frame[column]
        out[column] = {"readable_total": _money(values.dropna()), "unreadable_records": int(values.isna().sum())}
    return out


_MEASURES = {"sales": ("net_amount", "gross", "discount_amount", "quantity"),
             "returns": ("refund_amount", "quantity")}


def scope_coverage(ds: AnalyticsDataset, tables: tuple, period, filters: dict, timing: str = TRANSACTION) -> dict:
    """The coverage block of one result (catalogue §3), for its own period and filters.

    ``tables`` are the datasets the KPI reads (``sales``, ``returns``). With ``timing`` = cohort, returns are in
    scope when the sale they reverse is in the period (the cohort KPIs); otherwise by their own date.
    """
    quarantined, ambiguous, unattributable, removed, notes = {}, {}, {}, {}, []
    for name in tables:
        q = ds.quarantine.get(name)
        if q is None:
            continue
        use_sale_date = timing == COHORT and name == "returns"
        date_col, status_col = ("sale_date", "sale_date_status") if use_sale_date else ("date", "date_status")
        if len(q) == 0:
            quarantined[name] = {"records": 0, "amounts": _amounts(q, _MEASURES.get(name, ()))}
            continue
        status = q[status_col].fillna(UNREADABLE_DATE).to_numpy()
        dated = status == DATED
        match, undetermined = filter_match(q, filters)
        in_period = _in_period(q[date_col], period) & dated
        chosen = q[in_period & match]
        quarantined[name] = {"records": int(len(chosen)), "amounts": _amounts(chosen, _MEASURES.get(name, ()))}
        undated_mask = ~dated & (match | undetermined)
        undated = q[undated_mask]
        if len(undated):
            counts = Counter(undated[status_col].fillna(UNREADABLE_DATE))
            ambiguous[name] = {"records": int(len(undated)), "ambiguous_date": int(counts.get(AMBIGUOUS_DATE, 0)),
                               "unreadable_date": int(counts.get(UNREADABLE_DATE, 0)),
                               "attribute_undetermined": int((~dated & undetermined).sum()),
                               "amounts": _amounts(undated, _MEASURES.get(name, ()))}
            amount_col = _MEASURES.get(name, ("",))[0]
            amount = _money(undated[amount_col].dropna()) if amount_col in undated else 0.0
            which = "sale date" if use_sale_date else "date"
            notes.append(f"{len(undated):,} quarantined {name} have an ambiguous or unreadable {which} and cannot "
                         f"be placed in a period: {amount_col} ₹{amount:,.2f} across the window")
        if filters:
            unknown = q[in_period & undetermined]
            unattributable[name] = {"records": int(len(unknown)), "amounts": _amounts(unknown, _MEASURES.get(name, ()))}
        r = ds.removed[ds.removed["dataset"] == name]
        if len(r):
            r_dates = r["sale_date"] if use_sale_date else r["date"]
            placed = r["placed"].to_numpy(dtype=bool) & r_dates.notna().to_numpy()
            r_match, r_undetermined = filter_match(r, filters)
            in_scope = placed & _in_period(r_dates, period) & r_match
            not_placed = ~placed | (placed & _in_period(r_dates, period) & r_undetermined)
            removed[name] = {"in_scope": int(in_scope.sum()), "not_placed_window_wide": int(not_placed.sum())}
        else:
            removed[name] = {"in_scope": 0, "not_placed_window_wide": 0}
    if "expenses" in tables:
        rows = spend_rows_in_scope(ds, "expenses", period, filters)
        mask = rows[L.DQ_FLAGS].fillna("").astype(str).str.split(";").apply(lambda t: FLAG_ONLY in t)
        flagged = rows[mask.to_numpy(dtype=bool)]
        if len(flagged):
            notes.append(f"includes {len(flagged):,} flagged expense records (kept in totals): "
                         f"₹{_money(flagged['amount']):,.2f}")
    coverage = {"quarantined_excluded": quarantined, "undated_quarantined": ambiguous,
                "removed_exact_duplicates": removed, "approved_empty_values": _approved_empty(ds, tables, period, filters, timing),
                "flags_in_scope": _flags(ds, tables, period, filters, timing), "notes": notes}
    if filters:
        coverage["unattributable_quarantined"] = unattributable
    return coverage


def sales_in_scope(ds: AnalyticsDataset, period, filters: dict) -> pd.DataFrame:
    """Processed sale attributes whose order_date is in the period and whose attributes match the filters."""
    a = ds.sale_attributes
    match, _ = filter_match(a, filters)
    return a[_in_period(a["order_date"], period) & match]


def returns_in_scope(ds: AnalyticsDataset, period, filters: dict, timing: str = TRANSACTION) -> pd.DataFrame:
    """Processed returns (with their sale's attributes) in scope: by return_date, or by the sale's order_date
    for cohort KPIs. Filters apply to the attributes of the sale (refund attribution)."""
    a = ds.return_attributes
    match, _ = filter_match(a, filters)
    dates = a["order_date"] if timing == COHORT else a["return_date"]
    return a[_in_period(dates, period) & match]


def spend_rows_in_scope(ds, name: str, period, filters: dict) -> pd.DataFrame:
    """Expense or marketing rows dated in the period; marketing rows also by the marketing_channel filter."""
    frame = ds.table(name)
    rows = frame[_in_period(pd.to_datetime(frame[SPEND_TABLES[name]]), period)]
    if name == "marketing" and "marketing_channel" in filters:
        rows = rows[rows["channel"] == filters["marketing_channel"]]
    return rows


def _approved_empty(ds, tables, period, filters, timing) -> dict:
    out = {}
    contract = get_contract(ds.business_id)
    sales = sales_in_scope(ds, period, filters) if "sales" in tables or "returns" in tables else None
    for table, column in contract.cleaning.keep_when_missing:
        treatment = APPROVED_EMPTY_TREATMENT.get(column, "kept empty and flagged")
        if table == "sales" and "sales" in tables:
            values = sales[column]
            empty = int((values == UNKNOWN).sum()) if column in UNKNOWN_ALLOWED else int(values.isna().sum())
            out[f"sales.{column}"] = {"records_in_scope": empty, "treatment": treatment}
        elif table == "products" and "sales" in tables:
            out[f"products.{column}"] = {"sales_lines_in_scope": int((sales[column] == UNKNOWN).sum()),
                                         "treatment": treatment}
        elif table in SPEND_TABLES and table in tables:
            rows = spend_rows_in_scope(ds, table, period, filters)
            out[f"{table}.{column}"] = {"records_in_scope": int(rows[column].isna().sum()), "treatment": treatment}
    return out


def _flags(ds, tables, period, filters, timing) -> dict:
    out = {}
    frames = {}
    if "sales" in tables:
        frames["sales"] = sales_in_scope(ds, period, filters)
    if "returns" in tables:
        frames["returns"] = returns_in_scope(ds, period, filters, timing)
    for name in SPEND_TABLES:
        if name in tables:
            frames[name] = spend_rows_in_scope(ds, name, period, filters)
    for name, frame in frames.items():
        counts = Counter()
        for text in frame[L.DQ_FLAGS].dropna():
            counts.update(t for t in str(text).split(";") if t)
        out[name] = dict(sorted(counts.items()))
    return out
