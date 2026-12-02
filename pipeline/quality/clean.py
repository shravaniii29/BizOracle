"""Data cleaning and quarantine for one business (Stage 2.3), driven by the detection findings.

Usage (from the project root, after detection):
    python -m pipeline.quality.clean --business fashion_retail
    python -m pipeline.quality.clean --business fashion_retail --chunk-size 20000 --csv --overwrite

Reads:   data/raw/<business_id>/*.csv                        (read-only, in chunks)
         data/quality_reports/<business_id>/detection/        (findings + detection_summary.json)
Writes:  data/processed/<business_id>/<table>.parquet          kept records, typed, dq_status, dq_flags
         data/processed/<business_id>/quarantine/<table>.parquet   quarantined records, raw values
         data/quality_reports/<business_id>/cleaning/cleaning_log.parquet, cleaning_summary.json
         (+ CSV copies with --csv)
Never:   changes raw files, writes anywhere else, or reads the evaluation answer key.

Each raw record gets exactly one outcome: processed (kept), quarantined, or removed as an exact
duplicate. Every change refers to the detection finding(s) it handles; each finding_id appears in
exactly one log entry. See docs/data-cleaning-rules.md for the rules and pipeline/quality/
clean_rules.py for the catalogue.

Tables are processed in the contract's load order (parents first), each streamed in chunks; every
output is written one batch per chunk. Results do not depend on the chunk size. All outputs are
staged and published together (both targets) only when every check has passed.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from core.paths import DATA_DIR, processed_dir, quality_reports_dir
from pipeline.ingestion.raw_reader import (
    SOURCE_ROW,
    check_record_shapes,
    file_sha256,
    iter_raw_chunks,
    raw_table_path,
    read_header,
)
from pipeline.quality import clean_log as L
from pipeline.quality import clean_rules as R
from pipeline.quality.config import get_contract
from pipeline.quality.contracts import BUSINESS_ID, Kind, validate_contract
from pipeline.quality.detect import detection_dir
from pipeline.quality.detect_keys import KEY_SEPARATOR, composite_key
from pipeline.quality.detect_references import ParentIndex
from pipeline.quality.findings import ParquetFormat
from pipeline.quality.outputs import InterruptedRunFound, OutputReplaceError, StagedOutputs, write_json
from pipeline.quality.parsers import EMPTY, READABLE, parse_column

DEFAULT_CHUNK_SIZE = 50_000
CLEANING_FOLDER = "cleaning"
FINDINGS_BATCH = 10_000
NUMERIC_KINDS = (Kind.INTEGER, Kind.DECIMAL, Kind.MONEY)


class CleaningInputError(ValueError):
    """The inputs cannot be cleaned (missing, stale or inconsistent). Nothing was written."""


class CleaningIntegrityError(RuntimeError):
    """A self-check failed during cleaning (a bug or an unexpected input). Nothing was published."""


def cleaning_dir(business_id: str, data_dir: Path = DATA_DIR) -> Path:
    return quality_reports_dir(business_id, data_dir) / CLEANING_FOLDER


@dataclass
class CleaningResult:
    processed_dir: Path
    reports_dir: Path
    summary: dict


# ---------- findings of one dataset ----------

@dataclass(frozen=True)
class Finding:
    finding_id: str
    rule_id: str
    column: str | None
    related_row: int | None


@dataclass
class DatasetFindings:
    by_row: dict = field(default_factory=dict)          # source_row -> [Finding] (detection order)
    dataset_level: list = field(default_factory=list)
    conflict_primaries: dict = field(default_factory=dict)   # primary source_row -> [copy source_rows]
    count: int = 0


def read_findings(path: Path, findings_format, dataset: str) -> DatasetFindings:
    """The findings of one dataset in compact form (streamed in batches from the findings file)."""
    out = DatasetFindings()
    for batch in findings_format.iter_part(path, FINDINGS_BATCH):
        batch = batch[batch["dataset"] == dataset]
        for fid, rule, column, row, related in zip(batch["finding_id"], batch["rule_id"], batch["column"],
                                                    batch["source_row"], batch["related_source_row"]):
            column = column if isinstance(column, str) and column else None
            related = None if pd.isna(related) else int(related)
            finding = Finding(str(fid), str(rule), column, related)
            out.count += 1
            if pd.isna(row):
                out.dataset_level.append(finding)
                continue
            out.by_row.setdefault(int(row), []).append(finding)
            if rule == "GEN_DUPLICATE_CONFLICT" and related is not None:
                out.conflict_primaries.setdefault(related, []).append(int(row))
    return out


# ---------- per-table statistics ----------

@dataclass
class TableStats:
    raw_records: int = 0
    processed: int = 0
    quarantined: int = 0
    removed: int = 0
    by_status: Counter = field(default_factory=Counter)
    corrections_by_rule: Counter = field(default_factory=Counter)
    flags_by_rule: Counter = field(default_factory=Counter)
    flags_by_detection_rule: Counter = field(default_factory=Counter)
    quarantine_by_reason: Counter = field(default_factory=Counter)
    findings_by_outcome: Counter = field(default_factory=Counter)
    findings_handled: int = 0
    log_entries: int = 0
    quarantined_amounts: Counter = field(default_factory=Counter)
    last_row: int = 0


def _fmt(value) -> str | None:
    """Text form of a typed value for the log."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.2f}"
    return str(value)


def _whole(value) -> str:
    return str(int(round(float(value))))


class TableCleaner:
    """Decides and applies the outcome of every record of one table, chunk by chunk."""

    def __init__(self, name, contract, header, findings: DatasetFindings, parents: dict, quarantined_keys: dict,
                 referenced: bool):
        self.name = name
        self.contract = contract
        self.table = contract.table(name)
        self.settings = contract.cleaning
        self.header = header
        self.findings = findings
        self.parents = parents                   # table -> ParentIndex of kept records (frozen)
        self.quarantined_keys = quarantined_keys  # table -> {composite key: source_row} of quarantined records
        self.tolerance = contract.thresholds.get("money_tolerance", 0.01)
        self.specs = {s.name: s for s in self.table.all_columns}
        self.columns = L.processed_columns(self.table)
        self.quarantine_cols = L.quarantine_columns(header)
        self.keep_missing = {c for t, c in self.settings.keep_when_missing if t == name}
        self.mandatory = [fk for fk in self.table.foreign_keys if fk.mandatory]
        self.mandatory_link_columns = {c for fk in self.mandatory for c in fk.columns}
        self.key_columns = list(self.table.key_columns)
        self.rule_columns = {r.rule_id: r.columns for r in self.table.rules}
        self.parent = ParentIndex(name) if referenced else None
        self.own_quarantined: dict = {}
        self.stats = TableStats()
        self.group_cfg = self._cfg("group_dates")
        self.group_dates: dict = {}              # group value -> {day: example source_row} (D4 planning)
        self.group_resolution: dict = {}         # source_row -> (date, example sibling source_row)

    def _cfg(self, attr):
        cfg = getattr(self.settings, attr)
        return cfg if cfg is not None and cfg.table == self.name else None

    # ---------- per chunk ----------

    def process(self, chunk: pd.DataFrame, plan_only: bool = False):
        rows = chunk.reset_index(drop=True)
        n = len(rows)
        if not plan_only:
            first = int(rows[SOURCE_ROW].iloc[0]) if n else self.stats.last_row + 1
            if first != self.stats.last_row + 1:
                raise CleaningIntegrityError(f"{self.name}: records arrived out of order (source_row {first})")
            if n:
                self.stats.last_row = int(rows[SOURCE_ROW].iloc[-1])
            self.stats.raw_records += n

        parsed = {s.name: parse_column(rows[s.name], s, self.contract) for s in self.table.all_columns}
        typed = pd.DataFrame({SOURCE_ROW: rows[SOURCE_ROW]})
        for spec in self.table.all_columns:
            p = parsed[spec.name]
            if spec.kind in (Kind.ID, Kind.TEXT):
                raw = rows[spec.name]
                typed[spec.name] = pd.Series([None if s == EMPTY else v for v, s in zip(raw, p.status)],
                                             dtype=object)
            else:
                typed[spec.name] = p.value.reset_index(drop=True)
        readable = {c: p.status.isin(READABLE).to_numpy() for c, p in parsed.items()}
        keys = composite_key(rows, self.key_columns)
        record_key = pd.Series([k.replace(KEY_SEPARATOR, "|") if isinstance(k, str) else None
                                for k in composite_key(rows, list(self.table.key))], dtype=object)
        links = {fk: composite_key(rows, list(fk.full_columns)) for fk in self.table.foreign_keys}

        source_rows = rows[SOURCE_ROW].to_numpy(dtype="int64")
        by_row = self.findings.by_row
        conflict = self.findings.conflict_primaries
        attention = np.zeros(n, dtype=bool)
        for i, row in enumerate(source_rows):
            if row in by_row or row in conflict:
                attention[i] = True
        parent_q = {}
        for fk in self.mandatory:
            quarantined = self.quarantined_keys.get(fk.references_table, {})
            if quarantined:
                hit = links[fk].map(lambda k: k in quarantined if isinstance(k, str) else False).to_numpy(dtype=bool)
                parent_q[fk] = hit
                attention |= hit

        outcome = np.array(["keep"] * n, dtype=object)
        overrides: dict[int, dict] = {}
        flags_of: dict[int, list] = {}
        corrected = np.zeros(n, dtype=bool)
        problem_cols: dict[int, set] = {}
        log, quarantine_rows = [], []
        ctx = _Context(rows, typed, parsed, readable, record_key, links, parent_q)
        for i in np.flatnonzero(attention):
            decision = self._decide(i, ctx, plan_only)
            outcome[i] = decision.outcome
            if decision.outcome == "keep":
                overrides[i] = decision.overrides
                flags_of[i] = decision.flags
                corrected[i] = decision.corrected
                problem_cols[i] = decision.problem_cols
            elif decision.outcome == "quarantine":
                quarantine_rows.append((i, decision.reasons, decision.finding_ids))
            log.extend(decision.log)

        keep = outcome == "keep"
        if plan_only:
            self._collect_group_dates(rows, typed, readable, keep)
            return None

        # Apply corrections and emptied values to kept records.
        for i, values in overrides.items():
            for column, value in values.items():
                typed.at[i, column] = value
        status = np.full(n, L.CLEAN, dtype=object)
        dq_flags = np.full(n, "", dtype=object)
        for i in np.flatnonzero(keep & attention):
            flags = sorted(set(flags_of.get(i, ())))
            dq_flags[i] = ";".join(flags)
            status[i] = (L.CORRECTED_FLAGGED if corrected[i] and flags else L.CORRECTED if corrected[i]
                         else L.FLAGGED if flags else L.CLEAN)
        typed[L.DQ_STATUS] = status
        typed[L.DQ_FLAGS] = dq_flags
        processed = typed[keep]

        self._check_links(processed, rows, keep, links)
        if self.parent is not None:
            self._add_to_parent(processed, keys[keep], readable, keep, problem_cols)
        for i, _, _ in quarantine_rows:
            if isinstance(keys.iloc[i], str):
                self.own_quarantined.setdefault(keys.iloc[i], int(source_rows[i]))

        if quarantine_rows:
            index = [i for i, _, _ in quarantine_rows]
            quarantine = rows.loc[index, [SOURCE_ROW] + list(self.header)].reset_index(drop=True)
            quarantine[L.QUARANTINE_REASONS] = [";".join(r) for _, r, _ in quarantine_rows]
            quarantine[L.FINDING_IDS] = [";".join(f) for _, _, f in quarantine_rows]
            for spec in self.table.columns:
                if spec.kind is Kind.MONEY:
                    values = parsed[spec.name].value.reset_index(drop=True).loc[index]
                    self.stats.quarantined_amounts[spec.name] += float(values.sum(skipna=True))
        else:
            quarantine = None

        s = self.stats
        s.processed += int(keep.sum())
        s.quarantined += len(quarantine_rows)
        s.removed += int((outcome == "remove").sum())
        s.by_status.update(status[keep])
        s.log_entries += len(log)
        for entry in log:
            fids = entry[L.FINDING_IDS].split(";") if entry[L.FINDING_IDS] else []
            s.findings_handled += len(fids)
            s.findings_by_outcome[entry["action"]] += len(fids)
            if entry["action"] == R.CORRECT:
                s.corrections_by_rule[entry["cleaning_rule"]] += 1
            elif entry["action"] == R.FLAG:
                s.flags_by_rule[entry["cleaning_rule"]] += 1
                s.flags_by_detection_rule[entry["detection_rule"]] += 1
        for _, reasons, _ in quarantine_rows:
            s.quarantine_by_reason.update(reasons)
        log_frame = pd.DataFrame(log, columns=list(L.LOG_COLUMNS)) if log else None
        return processed, quarantine, log_frame

    # ---------- one record ----------

    def _decide(self, i: int, ctx, plan_only: bool) -> "_Decision":
        row = int(ctx.rows.at[i, SOURCE_ROW])
        findings = (self.findings.by_row.get(row, []) if plan_only else self.findings.by_row.pop(row, []))
        d = _Decision(self, ctx, i, row, findings)

        # 1. Exact duplicate copies are removed (they carry only the duplicate finding).
        exact = [f for f in findings if R.HANDLING[f.rule_id] == "remove"]
        if exact:
            if len(findings) != 1:
                raise CleaningIntegrityError(f"{self.name} source_row {row}: a duplicate copy has other findings")
            d.outcome = "remove"
            d.add_entry(R.REMOVE, "CLN_DUP_EXACT", exact, None, evidence=f"identical to source_row {exact[0].related_row}")
            return d.finish()

        # 2. Quarantine reasons and value handling, finding by finding.
        if row in self.findings.conflict_primaries:
            copies = ", ".join(str(c) for c in self.findings.conflict_primaries[row])
            d.reason("CLN_DUP_CONFLICT", f"later record(s) with the same key but different content: source_row {copies}")
        for fk, hit in ctx.parent_q.items():
            if hit[i]:
                key = ctx.links[fk].iloc[i]
                parent_row = self.quarantined_keys[fk.references_table][key]
                d.reason("CLN_PARENT_QUARANTINED",
                         f"{'+'.join(fk.columns)} {key.split(KEY_SEPARATOR, 1)[-1]} is quarantined in "
                         f"{fk.references_table} (source_row {parent_row})")

        for f in findings:
            handling = R.HANDLING.get(f.rule_id)
            if handling is None:
                raise CleaningIntegrityError(f"no cleaning handling for {f.rule_id}")
            if handling not in R.RESOLVED_BY_CORRECTION:
                d.problem_cols.update([f.column] if f.column else self.rule_columns.get(f.rule_id, ()))
        for f in findings:
            self._handle(f, d, ctx)

        # 3. Value corrections (D2, D1, D3) only for records that are not already quarantined.
        if not d.reasons:
            self._correct_values(d, ctx)
        if d.reasons:
            d.outcome = "quarantine"
            d.quarantine_entry()
        return d.finish()

    def _handle(self, f: Finding, d: "_Decision", ctx) -> None:
        handling, column = R.HANDLING[f.rule_id], f.column
        raw = ctx.rows.at[d.i, column] if column in ctx.rows.columns else None
        if handling == "conflict":
            d.reason("CLN_DUP_CONFLICT", f"same key as source_row {f.related_row} but different content", f)
        elif handling == "quarantine":
            evidence = {"GEN_ORPHAN": f"no parent record for {column} {str(raw)}" if column else None,
                        "GEN_BUSINESS_ID": "business_id is not " + self.contract.business_id,
                        "GEN_KEY_MISSING": "part of the record key is empty"}.get(f.rule_id)
            d.reason(R.QUARANTINE_RULE_FOR[f.rule_id], evidence, f)
        elif handling == "missing":
            if column in self.keep_missing:
                d.flag("CLN_MISSING_KEEP", f, column, raw, None, "kept empty (never inferred)")
            else:
                d.reason("CLN_MISSING_OTHER", f"{column} is empty", f)
        elif handling == "id_format":
            if column in self.table.key_columns or column in self.mandatory_link_columns:
                d.reason("CLN_ID_FORMAT", f"{column} is not a valid identifier", f)
            else:
                d.flag("CLN_ID_FORMAT", f, column, raw, raw, "value kept unchanged")
        elif handling == "convert":
            value = ctx.typed.at[d.i, column]
            d.correct(R.CONVERSIONS[f.rule_id], [f], column, raw, value, None)
        elif handling == "ambiguous_date":
            self._ambiguous(f, d, ctx, raw)
        elif handling == "invalid_value":
            if self.specs[column].required:
                d.reason(R.INVALID_RULE_FOR[f.rule_id], f"{column} cannot be read", f)
            else:
                d.flag(R.INVALID_RULE_FOR[f.rule_id], f, column, raw, None,
                       "value emptied in processed data; original kept here")
        elif handling == "unknown_category":
            d.flag("CLN_CATEGORY_UNKNOWN", f, column, raw, None, "value emptied in processed data; original kept here")
        elif handling == "invalid_reference":
            d.overrides[column] = None
            d.flag("CLN_INVALID_REF", f, column, raw, None, "link emptied in processed data; original kept here")
        elif handling == "flag":
            d.flag("CLN_FLAG_ONLY", f, column, None, None, "value unchanged; for post-cleaning validation")
        elif handling in ("range", "arithmetic", "price_ratio", "refund_match"):
            d.pending.append(f)
        else:                                          # refuse / dataset_flag never reach a record
            raise CleaningIntegrityError(f"{self.name}: {f.rule_id} cannot be handled on a record")

    def _ambiguous(self, f, d, ctx, raw) -> None:
        g = self.group_cfg
        readings = " or ".join(f"{x:%Y-%m-%d}" for x in sorted(R.date_readings(raw)))
        if g is not None and f.column == g.date_column:
            resolved = self.group_resolution.get(d.row)
            group = ctx.rows.at[d.i, g.group_column]
            if resolved is not None:
                date, sibling = resolved
                d.overrides[f.column] = date
                d.correct("CLN_DATE_SIBLING", [f], f.column, raw, date,
                          f"other kept lines of {g.group_column} {group} (e.g. source_row {sibling}) have "
                          f"{date:%Y-%m-%d}, one of the two readings ({readings})")
                return
            d.reason("CLN_DATE_UNRESOLVED", f"{f.column} {str(raw).strip()} could be {readings}; the other kept lines "
                                            f"of {g.group_column} {group} do not settle it", f)
            return
        d.reason("CLN_DATE_UNRESOLVED", f"{f.column} {str(raw).strip()} could be {readings}", f)

    def _value(self, d, ctx, column):
        """Current value of a column (after corrections) and whether it is clean (readable, no other finding)."""
        if column in d.overrides:
            return d.overrides[column], True
        value = ctx.typed.at[d.i, column]
        return value, bool(ctx.readable[column][d.i]) and column not in d.problem_cols

    def _correct_values(self, d: "_Decision", ctx) -> None:
        by_rule = defaultdict(list)
        for f in d.pending:
            by_rule[(R.HANDLING[f.rule_id], f.column)].append(f)
        arithmetic = [f for (h, _), fs in by_rule.items() if h == "arithmetic" for f in fs]
        consumed, applied = set(), []

        # D2: unit_price / factor
        p = self._cfg("price_scale")
        for f in by_rule.get(("price_ratio", p.unit_price if p else None), []):
            price, _ = self._value(d, ctx, p.unit_price)
            supports = [self._value(d, ctx, c) for c in (p.quantity, p.discount, p.net)]
            fk_key = self._link_key(ctx, d.i, p.link_column)
            index = self.parents.get(p.list_table)
            list_price = list_row = None
            if fk_key is not None and index is not None and bool(index.contains(pd.Series([fk_key])).iloc[0]):
                one = pd.Series([fk_key])
                if bool(index.get(one, f"_clean_{p.list_price}").iloc[0]):
                    list_price = index.get(one, p.list_price).iloc[0]
                list_row = index.get(one, SOURCE_ROW).iloc[0]
            new = None
            if all(ok for _, ok in supports) and list_price is not None:
                (qty, _), (disc, _), (net, _) = supports
                new = R.scaled_price(price, qty, disc, net, list_price, p.factor,
                                     self.contract.thresholds["unit_price_to_list_price_range"], self.tolerance)
            if new is None:
                continue
            d.overrides[p.unit_price] = new
            d.problem_cols.discard(p.unit_price)
            entry = d.correct("CLN_PRICE_X100", [f], p.unit_price, ctx.rows.at[d.i, p.unit_price], new,
                              f"{_fmt(price)} / {p.factor:g} = {new:.2f}, {new / float(list_price):.2f} x "
                              f"{p.list_price} {float(list_price):.2f} ({p.list_table} source_row {int(list_row)}); "
                              f"{_whole(qty)} x {new:.2f} - {_fmt(disc)} = {_fmt(net)}")
            consumed.add(f.finding_id)
            applied.append(entry)

        # D1: quantity from the line arithmetic
        q = self._cfg("quantity_from_arithmetic")
        for f in by_rule.get(("range", q.quantity if q else None), []):
            observed, _ = self._value(d, ctx, q.quantity) if ctx.readable[q.quantity][d.i] else (None, False)
            supports = [self._value(d, ctx, c) for c in (q.unit_price, q.discount, q.net)]
            spec = self.specs[q.quantity]
            new = None
            if all(ok for _, ok in supports):
                (price, _), (disc, _), (net, _) = supports
                new = R.derive_quantity(net, disc, price, observed, spec.min_value, spec.max_value, self.tolerance)
            if new is None:
                continue
            d.overrides[q.quantity] = new
            d.problem_cols.discard(q.quantity)
            entry = d.correct("CLN_QTY_FROM_ARITHMETIC", [f], q.quantity, ctx.rows.at[d.i, q.quantity], new,
                              f"({q.net} {_fmt(net)} + {q.discount} {_fmt(disc)}) / {q.unit_price} {_fmt(price)} "
                              f"= {new}")
            consumed.add(f.finding_id)
            applied.append(entry)

        # Line arithmetic: resolved when it now holds and a correction was applied.
        for f in arithmetic:
            cols = self.rule_columns.get(f.rule_id, ())
            values = [self._value(d, ctx, c)[0] for c in cols]
            if applied and len(cols) == 4 and None not in [R._number(v) for v in values]:
                qty, price, disc, net = (float(v) for v in values)
                if R.close(qty * price - disc, net, self.tolerance):
                    d.attach(applied[0], f)
                    consumed.add(f.finding_id)
                    continue
            d.reason("CLN_ARITH_OTHER", "quantity x unit_price - discount_amount still differs from net_amount", f)

        # D3: refund sign
        r = self._cfg("refund_sign")
        refund_match = [f for (h, _), fs in by_rule.items() if h == "refund_match" for f in fs]
        for f in by_rule.get(("range", r.refund if r else None), []):
            refund, _ = self._value(d, ctx, r.refund) if ctx.readable[r.refund][d.i] else (None, False)
            returned, returned_ok = self._value(d, ctx, r.quantity)
            key = self._link_key(ctx, d.i, r.link_column)
            index = self.parents.get(r.sale_table)
            new = None
            if returned_ok and key is not None and index is not None and bool(index.contains(pd.Series([key])).iloc[0]):
                one = pd.Series([key])
                clean = all(bool(index.get(one, f"_clean_{c}").iloc[0]) for c in (r.sale_quantity, r.sale_net))
                sold, sale_net = index.get(one, r.sale_quantity).iloc[0], index.get(one, r.sale_net).iloc[0]
                sale_row = int(index.get(one, SOURCE_ROW).iloc[0])
                if clean:
                    new = R.fixed_refund(refund, returned, sold, sale_net, self.tolerance)
            if new is None:
                continue
            d.overrides[r.refund] = new
            d.problem_cols.discard(r.refund)
            entry = d.correct("CLN_REFUND_SIGN", [f], r.refund, ctx.rows.at[d.i, r.refund], new,
                              f"{r.sale_table} source_row {sale_row}: {r.sale_net} {float(sale_net):.2f} x returned "
                              f"{_whole(returned)} / sold {_whole(sold)} = {new:.2f}")
            consumed.add(f.finding_id)
            for m in refund_match:
                d.attach(entry, m)
                consumed.add(m.finding_id)

        for f in d.pending:
            if f.finding_id in consumed:
                continue
            handling = R.HANDLING[f.rule_id]
            if handling == "range":
                d.reason("CLN_RANGE_OTHER", f"{f.column} is outside its allowed range", f)
            elif handling == "price_ratio":
                d.flag("CLN_PRICE_OTHER", f, f.column, None, None, "value unchanged; no approved correction applies")
            elif handling == "refund_match":
                d.flag("CLN_FLAG_ONLY", f, f.column, None, None, "value unchanged; for post-cleaning validation")

    def _link_key(self, ctx, i, column):
        for fk, keys in ctx.links.items():
            if fk.columns == (column,):
                key = keys.iloc[i]
                return key if isinstance(key, str) else None
        return None

    # ---------- D4 planning ----------

    def _collect_group_dates(self, rows, typed, readable, keep) -> None:
        g = self.group_cfg
        use = keep & readable[g.date_column] & (rows[g.group_column].str.strip() != "").to_numpy()
        for group, date, row in zip(rows.loc[use, g.group_column], typed.loc[use, g.date_column],
                                    rows.loc[use, SOURCE_ROW]):
            dates = self.group_dates.setdefault(group, {})
            if len(dates) < 2:                     # two different dates already settle "not resolvable"
                dates.setdefault(pd.Timestamp(date), int(row))

    def plan_groups(self, chunk: pd.DataFrame) -> None:
        """Planning pass (D4): which ambiguous dates the other kept lines of their group resolve."""
        g = self.group_cfg
        rows = chunk.reset_index(drop=True)
        self.process(rows, plan_only=True)
        for row, value, group in zip(rows[SOURCE_ROW], rows[g.date_column], rows[g.group_column]):
            findings = self.findings.by_row.get(int(row), ())
            if any(f.rule_id == "GEN_DATE_AMBIGUOUS" and f.column == g.date_column for f in findings):
                self._pending_ambiguous[int(row)] = (group, value)

    def start_planning(self) -> None:
        self._pending_ambiguous = {}

    def resolve_groups(self) -> None:
        for row, (group, value) in self._pending_ambiguous.items():
            dates = self.group_dates.get(group, {})
            date = R.resolve_from_group(value, set(dates))
            if date is not None:
                self.group_resolution[row] = (date, dates[date])
        self._pending_ambiguous = {}
        self.group_dates = {}

    # ---------- checks and parent index ----------

    def _check_links(self, processed, rows, keep, links) -> None:
        """Every mandatory link of a kept record resolves to a kept parent (or is an approved empty value)."""
        for fk in self.mandatory:
            keys = links[fk][keep]
            column = fk.columns[0]
            empty = keys.isna()
            if empty.any():
                if column not in self.keep_missing:
                    raise CleaningIntegrityError(f"{self.name}: kept records with an empty {column}")
                values = processed.loc[empty.to_numpy(), column]
                if values.notna().any():
                    raise CleaningIntegrityError(f"{self.name}: kept records with an unusable {column}")
            index = self.parents.get(fk.references_table)
            found = index.contains(keys) if index is not None else pd.Series(False, index=keys.index)
            if (~found & ~empty).any():
                raise CleaningIntegrityError(f"{self.name}: kept records do not link to a kept "
                                             f"{fk.references_table} record")

    def _add_to_parent(self, processed, keys, readable, keep, problem_cols) -> None:
        attrs = pd.DataFrame({SOURCE_ROW: processed[SOURCE_ROW].to_numpy()})
        positions = np.flatnonzero(keep)
        for spec in self.table.columns:
            if spec.kind not in NUMERIC_KINDS:
                continue
            attrs[spec.name] = pd.to_numeric(processed[spec.name], errors="coerce").to_numpy(dtype="float64")
            clean = readable[spec.name][positions].copy()
            for j, i in enumerate(positions):
                if i in problem_cols:
                    clean[j] = spec.name not in problem_cols[i]
            attrs[f"_clean_{spec.name}"] = clean & ~np.isnan(attrs[spec.name].to_numpy())
        usable = keys.notna().to_numpy()
        self.parent.add(keys[usable].reset_index(drop=True), attrs[usable].reset_index(drop=True))

    def dataset_entries(self) -> pd.DataFrame | None:
        """Log entries for dataset-level findings (flagged)."""
        out = []
        for f in self.findings.dataset_level:
            handling = R.HANDLING.get(f.rule_id)
            if handling != "dataset_flag":
                raise CleaningInputError(f"{self.name}: {f.rule_id} on '{f.column}' cannot be cleaned")
            out.append({
                "log_id": f"{self.name}:d:CLN_DATASET:{f.rule_id}:{f.column or '-'}", "dataset": self.name,
                "business_id": self.contract.business_id, SOURCE_ROW: None, "record_key": None,
                "column": f.column, "action": R.FLAG, "cleaning_rule": "CLN_DATASET", "detection_rule": f.rule_id,
                L.FINDING_IDS: f.finding_id, "original_value": None, "corrected_value": None,
                "reason": R.CLEANING_RULES_BY_ID["CLN_DATASET"].description,
                "evidence": f"column {f.column} is not carried to processed data; it is kept in quarantine"})
            self.stats.flags_by_rule["CLN_DATASET"] += 1
            self.stats.flags_by_detection_rule[f.rule_id] += 1
            self.stats.findings_by_outcome[R.FLAG] += 1
            self.stats.findings_handled += 1
            self.stats.log_entries += 1
        self.findings.dataset_level = []
        return pd.DataFrame(out, columns=list(L.LOG_COLUMNS)) if out else None


@dataclass
class _Context:
    rows: pd.DataFrame
    typed: pd.DataFrame
    parsed: dict
    readable: dict
    record_key: pd.Series
    links: dict
    parent_q: dict


class _Decision:
    """Outcome of one record: log entries, quarantine reasons, value overrides and flags."""

    def __init__(self, cleaner: TableCleaner, ctx: _Context, i: int, row: int, findings: list):
        self.cleaner, self.ctx, self.i, self.row, self.findings = cleaner, ctx, i, row, findings
        self.outcome = "keep"
        self.log: list[dict] = []
        self.reasons: list[str] = []
        self.evidence: list[str] = []
        self.quarantine_findings: list[Finding] = []
        self.overrides: dict = {}
        self.flags: list[str] = []
        self.corrected = False
        self.pending: list[Finding] = []
        self.problem_cols: set = set()
        self.finding_ids: list[str] = []
        self._handled: set = set()

    def _shown(self, column, value):
        text = _fmt(value)
        if text is None or text == "" or column is None:
            return text
        spec = self.cleaner.specs.get(column)
        if spec is not None and (not spec.log_values or spec.kind in (Kind.ID, Kind.TEXT)):
            return L.HIDDEN
        return text

    def _mark(self, findings) -> None:
        for f in findings:
            if f.finding_id in self._handled:
                raise CleaningIntegrityError(f"finding {f.finding_id} was handled twice")
            self._handled.add(f.finding_id)

    def add_entry(self, action, rule, findings, column, original=None, corrected=None, evidence=None) -> dict:
        self._mark(findings)
        c = self.cleaner
        detection = findings[0].rule_id if findings else None
        entry = {
            "log_id": f"{c.name}:r{self.row:010d}:{rule}:{detection or '-'}:{column or '-'}",
            "dataset": c.name, "business_id": str(self.ctx.rows.at[self.i, BUSINESS_ID]),
            SOURCE_ROW: self.row, "record_key": self.ctx.record_key.iloc[self.i],
            "column": column, "action": action, "cleaning_rule": rule,
            "detection_rule": ";".join(dict.fromkeys(f.rule_id for f in findings)) or None,
            L.FINDING_IDS: ";".join(f.finding_id for f in findings) or None,
            "original_value": self._shown(column, original), "corrected_value": self._shown(column, corrected),
            "reason": R.CLEANING_RULES_BY_ID[rule].description, "evidence": evidence,
        }
        self.log.append(entry)
        return entry

    def attach(self, entry: dict, finding: Finding) -> None:
        """A further finding resolved by the same correction (e.g. the line arithmetic resolved by D1)."""
        self._mark([finding])
        entry[L.FINDING_IDS] += ";" + finding.finding_id
        rules = entry["detection_rule"].split(";")
        if finding.rule_id not in rules:
            entry["detection_rule"] += ";" + finding.rule_id

    def correct(self, rule, findings, column, original, value, evidence) -> dict:
        self.corrected = True
        return self.add_entry(R.CORRECT, rule, findings, column, original, value, evidence)

    def flag(self, rule, finding, column, original, corrected, evidence) -> None:
        if rule in ("CLN_MISSING_KEEP", "CLN_CATEGORY_UNKNOWN") or rule in R.INVALID_RULE_FOR.values():
            self.overrides[column] = None
        self.flags.append(rule)
        self.add_entry(R.FLAG, rule, [finding], column, original, corrected, evidence)

    def reason(self, rule, evidence, finding=None) -> None:
        if rule not in self.reasons:
            self.reasons.append(rule)
        if evidence:
            self.evidence.append(evidence)
        if finding is not None:
            self.quarantine_findings.append(finding)

    def quarantine_entry(self) -> None:
        """One log entry for the whole record, listing every finding of the record (all or nothing)."""
        c = self.cleaner
        ordered = sorted(self.reasons, key=R.RULE_ORDER.get)
        self.reasons = ordered
        self.log = []                         # corrections and flags of a quarantined record are not applied
        self.overrides, self.flags, self.corrected = {}, [], False
        self._handled = set()
        self._mark(self.findings)
        self.finding_ids = [f.finding_id for f in self.findings]
        self.log.append({
            "log_id": f"{c.name}:r{self.row:010d}:{ordered[0]}:-:-", "dataset": c.name,
            "business_id": str(self.ctx.rows.at[self.i, BUSINESS_ID]), SOURCE_ROW: self.row,
            "record_key": self.ctx.record_key.iloc[self.i], "column": None, "action": R.QUARANTINE,
            "cleaning_rule": ordered[0],
            "detection_rule": ";".join(dict.fromkeys(f.rule_id for f in self.findings)) or None,
            L.FINDING_IDS: ";".join(self.finding_ids) or None, "original_value": None, "corrected_value": None,
            "reason": "; ".join(f"{r}: {R.CLEANING_RULES_BY_ID[r].description}" for r in ordered),
            "evidence": "; ".join(dict.fromkeys(self.evidence)) or None,
        })

    def finish(self) -> "_Decision":
        if self.outcome != "quarantine":
            missing = [f.finding_id for f in self.findings if f.finding_id not in self._handled]
            if missing:
                raise CleaningIntegrityError(f"findings not handled: {missing}")
        return self


# ---------- inputs ----------

def _check_inputs(contract, data_dir: Path, findings_format) -> tuple[dict, Path, dict]:
    folder = detection_dir(contract.business_id, data_dir)
    summary_path = folder / "detection_summary.json"
    findings_path = folder / f"findings{findings_format.suffix}"
    missing = [str(p) for p in (summary_path, findings_path) if not p.is_file()]
    if missing:
        raise CleaningInputError(f"Detection outputs not found: {missing}. Run detection first.")
    detection = json.loads(summary_path.read_text(encoding="utf-8"))
    problems = []
    if detection.get("business_id") != contract.business_id:
        problems.append(f"the detection summary is for '{detection.get('business_id')}'")
    if detection.get("contract_version") != contract.contract_version:
        problems.append(f"the findings were produced under contract {detection.get('contract_version')}, the current "
                        f"contract is {contract.contract_version}; run detection again with --overwrite")
    paths = {}
    for name in contract.load_order:
        path = raw_table_path(contract.business_id, name, data_dir)
        recorded = detection.get("raw_files", {}).get(name)
        if not path.is_file():
            problems.append(f"raw file not found: {path}")
        elif recorded is None:
            problems.append(f"the detection summary has no entry for {name}")
        elif file_sha256(path) != recorded["sha256"]:
            problems.append(f"{path.name} changed since detection (SHA-256 differs); run detection again with "
                            "--overwrite")
        paths[name] = path
    if problems:
        raise CleaningInputError("Cleaning stopped before writing anything: " + "; ".join(problems))
    return detection, findings_path, paths


def clean_business(business_id: str, data_dir: Path = DATA_DIR, chunk_size: int = DEFAULT_CHUNK_SIZE,
                   overwrite: bool = False, write_csv: bool = False, findings_format=None,
                   table_format=None) -> CleaningResult:
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    data_dir = Path(data_dir)
    contract = get_contract(business_id)
    problems = validate_contract(contract) + R.check_coverage(contract)
    if contract.cleaning is None:
        problems.append("the contract has no cleaning section")
    if problems:
        raise ValueError("Contract problems: " + "; ".join(problems))
    findings_format = findings_format or ParquetFormat()
    table_format = table_format or L.ParquetTableFormat()
    detection, findings_path, paths = _check_inputs(contract, data_dir, findings_format)
    missing_columns = []
    for name, path in paths.items():
        check_record_shapes(path)
        missing = contract.table(name).check_header(read_header(path))["missing"]
        missing_columns += [f"{name}.{c}" for c in missing]
    if missing_columns:
        raise CleaningInputError("Cleaning stopped before writing anything: required columns are missing from the raw "
                                 f"files (DS_MISSING_COLUMN): {missing_columns}")
    finding_counts = {}
    referenced = {fk.references_table for t in contract.tables.values() for fk in t.foreign_keys}
    processed_target, reports_target = processed_dir(business_id, data_dir), cleaning_dir(business_id, data_dir)
    raw_hashes = {name: detection["raw_files"][name]["sha256"] for name in contract.load_order}
    suffix = table_format.suffix

    with StagedOutputs(business_id, data_dir, overwrite=overwrite,
                       targets=(processed_target, reports_target)) as staged:
        processed_folder, reports_folder = staged.staged(processed_target), staged.staged(reports_target)
        csv = (lambda p: p.with_suffix(".csv")) if write_csv else (lambda p: None)
        log_path = reports_folder / f"cleaning_log{suffix}"
        log_writer = L.TableWriter(log_path, table_format, L.LOG_COLUMNS, csv(log_path))
        parents, quarantined_keys, cleaners = {}, {}, {}
        try:
            for name in contract.load_order:
                path = paths[name]
                header = read_header(path)
                dataset_findings = read_findings(findings_path, findings_format, name)
                finding_counts[name] = dataset_findings.count
                cleaner = TableCleaner(name, contract, header, dataset_findings, parents, quarantined_keys,
                                       name in referenced)
                log_writer.append(cleaner.dataset_entries())
                if cleaner.group_cfg is not None:
                    cleaner.start_planning()
                    for chunk in iter_raw_chunks(path, chunk_size):
                        cleaner.plan_groups(chunk)
                    cleaner.resolve_groups()
                p_path = processed_folder / f"{name}{suffix}"
                q_path = processed_folder / "quarantine" / f"{name}{suffix}"
                p_writer = L.TableWriter(p_path, table_format, cleaner.columns, csv(p_path))
                q_writer = L.TableWriter(q_path, table_format, cleaner.quarantine_cols, csv(q_path))
                try:
                    for chunk in iter_raw_chunks(path, chunk_size):
                        processed, quarantine, log = cleaner.process(chunk)
                        p_writer.append(processed)
                        q_writer.append(quarantine)
                        log_writer.append(log)
                finally:
                    p_writer.close()
                    q_writer.close()
                if cleaner.findings.by_row:
                    raise CleaningIntegrityError(f"{name}: findings for source_rows that were not read: "
                                                 f"{sorted(cleaner.findings.by_row)[:5]}")
                if file_sha256(path) != raw_hashes[name]:
                    raise CleaningIntegrityError(f"{path.name} changed while cleaning was running; nothing was published")
                if cleaner.parent is not None:
                    parents[name] = cleaner.parent.freeze()
                quarantined_keys[name] = cleaner.own_quarantined
                cleaner.findings = None
                cleaners[name] = cleaner
        finally:
            log_writer.close()
        _accounting(cleaners, finding_counts, detection)
        summary = build_summary(contract, cleaners, finding_counts, detection, findings_path, log_writer.rows)
        write_json(summary, reports_folder / "cleaning_summary.json", business_id, data_dir)
        changed = [p.name for name, p in paths.items() if file_sha256(p) != raw_hashes[name]]
        if changed:
            raise CleaningIntegrityError(f"raw files changed while cleaning was running: {changed}")
        staged.commit()
    return CleaningResult(processed_target, reports_target, summary)


def _accounting(cleaners: dict, finding_counts: dict, detection: dict) -> None:
    for name, c in cleaners.items():
        s = c.stats
        recorded = detection["raw_files"][name]["records"]
        if s.processed + s.quarantined + s.removed != s.raw_records or s.raw_records != recorded:
            raise CleaningIntegrityError(
                f"{name}: accounting failed: processed {s.processed} + quarantined {s.quarantined} + removed "
                f"{s.removed} != raw records {s.raw_records} (detection recorded {recorded})")
        if s.findings_handled != finding_counts[name]:
            raise CleaningIntegrityError(f"{name}: {s.findings_handled} findings logged, {finding_counts[name]} detected")


def _counter(counter) -> dict:
    return {str(k): int(v) for k, v in sorted(counter.items())}


def build_summary(contract, cleaners: dict, finding_counts: dict, detection: dict, findings_path: Path,
                  log_entries: int) -> dict:
    datasets = {}
    totals = Counter()
    for name, c in cleaners.items():
        s = c.stats
        datasets[name] = {
            "raw_records": s.raw_records,
            "processed_records": s.processed,
            "quarantined_records": s.quarantined,
            "removed_duplicates": s.removed,
            "accounted": s.processed + s.quarantined + s.removed == s.raw_records,
            "processed_records_by_status": _counter(s.by_status),
            "processed_records_corrected": int(s.by_status[L.CORRECTED] + s.by_status[L.CORRECTED_FLAGGED]),
            "processed_records_flagged": int(s.by_status[L.FLAGGED] + s.by_status[L.CORRECTED_FLAGGED]),
            "corrections_by_rule": _counter(s.corrections_by_rule),
            "flags_by_rule": _counter(s.flags_by_rule),
            "flags_by_detection_rule": _counter(s.flags_by_detection_rule),
            "quarantined_records_by_reason": _counter(s.quarantine_by_reason),
            "findings": finding_counts[name],
            "findings_by_outcome": _counter(s.findings_by_outcome),
            "quarantined_amounts": {k: round(v, 2) for k, v in sorted(s.quarantined_amounts.items())},
            "postponed_to_post_cleaning_validation":
                detection.get("datasets", {}).get(name, {}).get("postponed_to_post_cleaning_validation", {}),
            "log_entries": s.log_entries,
        }
        totals.update({"raw_records": s.raw_records, "processed_records": s.processed,
                       "quarantined_records": s.quarantined, "removed_duplicates": s.removed,
                       "corrections": sum(s.corrections_by_rule.values()), "findings": finding_counts[name]})
        for outcome, n in s.findings_by_outcome.items():
            totals[f"findings_{outcome}"] += n
    settings = asdict(contract.cleaning)
    return {
        "report_type": "cleaning",
        "business_id": contract.business_id,
        "contract_version": contract.contract_version,
        "inputs": {
            "raw_files": {n: {"file": d["file"], "sha256": d["sha256"], "records": d["records"]}
                          for n, d in detection["raw_files"].items()},
            "findings_file": findings_path.name,
            "findings_sha256": file_sha256(findings_path),
            "detection_contract_version": detection.get("contract_version"),
        },
        "settings": settings,
        "decisions": {
            "D1": "out-of-range quantity set from the line arithmetic (exact, clean supporting fields)",
            "D2": "unit_price divided by the factor when the list-price ratio and the arithmetic both hold",
            "D3": "negative refund made positive only when it equals the expected refund",
            "D4": "ambiguous sales date resolved from the other kept lines of the same order; otherwise quarantined",
            "D5": "missing customer_id kept empty and flagged",
            "D6": "missing payment_method, subcategory and vendor kept empty and flagged; never inferred",
            "D7": "records whose mandatory parent is quarantined are quarantined",
            "D8": "dq_status and dq_flags added to processed records",
            "D9": "every record of a conflicting duplicate key quarantined",
            "D10": "unknown category values emptied and flagged; original kept in the log",
        },
        "totals": dict(sorted((k, int(v)) for k, v in totals.items())),
        "log_entries": int(log_entries),
        "datasets": datasets,
        "notes": [
            "Every raw record is processed, quarantined or removed as an exact duplicate, exactly once.",
            "Every detection finding_id appears in exactly one cleaning log entry.",
            "Quarantined records keep their raw values; no partial corrections are applied to them.",
            "Corrections counts are log entries (one per corrected value).",
            "Checks postponed by detection belong to post-cleaning validation (Stage 2.4).",
            "Quality scoring is a separate stage and is not part of cleaning.",
        ],
    }


def _print_summary(summary: dict) -> None:
    t = summary["totals"]
    print(f"\nData cleaning - {summary['business_id']} (contract {summary['contract_version']})")
    print(f"Raw records {t['raw_records']:,}: processed {t['processed_records']:,}, quarantined "
          f"{t['quarantined_records']:,}, removed duplicates {t['removed_duplicates']:,}")
    print(f"Corrections {t['corrections']:,}; log entries {summary['log_entries']:,}\n")
    print(f"{'dataset':<12}{'raw':>10}{'processed':>11}{'quarantined':>13}{'removed':>9}{'corrected':>11}"
          f"{'flagged':>9}")
    for name, d in summary["datasets"].items():
        print(f"{name:<12}{d['raw_records']:>10,}{d['processed_records']:>11,}{d['quarantined_records']:>13,}"
              f"{d['removed_duplicates']:>9,}{d['processed_records_corrected']:>11,}{d['processed_records_flagged']:>9,}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean raw data using the detection findings.")
    parser.add_argument("--business", required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--csv", action="store_true", help="also write CSV copies")
    parser.add_argument("--overwrite", action="store_true", help="replace previous cleaning outputs")
    args = parser.parse_args(argv)
    try:
        result = clean_business(args.business, args.data_dir, args.chunk_size, args.overwrite, args.csv)
    except (FileExistsError, FileNotFoundError, ValueError, InterruptedRunFound, OutputReplaceError,
            CleaningIntegrityError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    _print_summary(result.summary)
    print(f"\nOutputs: {result.processed_dir} and {result.reports_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
