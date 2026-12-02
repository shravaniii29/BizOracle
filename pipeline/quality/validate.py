"""Post-cleaning validation for one business (Stage 2.4). Read-only: it reports, it never changes data.

Usage (from the project root, after cleaning):
    python -m pipeline.quality.validate --business fashion_retail
    python -m pipeline.quality.validate --business fashion_retail --csv --overwrite

Reads:   data/processed/<business_id>/ (processed and quarantine tables)
         data/quality_reports/<business_id>/cleaning/ (cleaning_log, cleaning_summary.json)
         data/raw/<business_id>/*.csv (streamed, for the totals reconciliation)
         the detection findings file is checksummed only
Writes:  data/quality_reports/<business_id>/validation/validation_results.parquet
         data/quality_reports/<business_id>/validation/validation_summary.json   (+ CSV with --csv)
Never:   changes any input, writes anywhere else, or reads the evaluation answer key.

Refuses to run (ValidationInputError, nothing written) unless the cleaning summary was produced under
the current contract version, the raw files and the findings file still have the SHA-256 recorded by
cleaning, and the processed and quarantine row counts equal the cleaning summary. The processed
tables are small (they are read whole); the raw files are streamed in chunks.

Gate: FAIL if a blocking check fails, PASS_WITH_WARNINGS if only warnings fail, PASS otherwise.
Exit codes: 0 PASS or PASS_WITH_WARNINGS, 3 FAIL, 1 input or run error.
See docs/data-validation-rules.md and pipeline/quality/validate_rules.py.
"""

import argparse
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from core.businesses import get_business
from core.paths import DATA_DIR, processed_dir, quality_reports_dir
from pipeline.ingestion.raw_reader import SOURCE_ROW, file_sha256, iter_raw_chunks, raw_table_path, read_header
from pipeline.quality import clean_log as L
from pipeline.quality import validate_rules as V
from pipeline.quality.clean import cleaning_dir
from pipeline.quality.clean_rules import date_readings
from pipeline.quality.config import get_contract
from pipeline.quality.contracts import DateWindow, Kind
from pipeline.quality.detect import detection_dir
from pipeline.quality.outputs import InterruptedRunFound, OutputReplaceError, StagedOutputs, write_json
from pipeline.quality.parsers import READABLE, parse_column

VALIDATION_FOLDER = "validation"
DEFAULT_CHUNK_SIZE = 50_000
EXIT_OK, EXIT_ERROR, EXIT_FAIL = 0, 1, 3

RESULT_COLUMNS = {
    "result_id": L.STRING,            # deterministic: {check_id}:{dataset}:r{source_row:010d}[:{part}] or :{part}
    "check_id": L.STRING,
    "severity": L.STRING,             # blocking | warning | info
    "dataset": L.STRING,
    SOURCE_ROW: L.NULLABLE_INT,       # empty for aggregate results
    "record_key": L.STRING,
    "related_dataset": L.STRING,
    "related_source_row": L.NULLABLE_INT,
    "observed": L.STRING,
    "expected": L.STRING,
    "detail": L.STRING,
}


class ValidationInputError(ValueError):
    """The inputs cannot be validated (missing, stale or inconsistent). Nothing was written."""


class ValidationIntegrityError(RuntimeError):
    """A self-check failed during validation (an input changed, or a bug). Nothing was published."""


def validation_dir(business_id: str, data_dir: Path = DATA_DIR) -> Path:
    return quality_reports_dir(business_id, data_dir) / VALIDATION_FOLDER


@dataclass
class ValidationResult:
    reports_dir: Path
    summary: dict

    @property
    def gate(self) -> str:
        return self.summary["gate"]


# ---------- helpers ----------

def _keys(frame: pd.DataFrame, columns) -> pd.Series:
    """Composite key per row (None when any part is empty)."""
    parts = [frame[c].astype(object) for c in columns]
    out = []
    for values in zip(*parts):
        if any(v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA or str(v).strip() == ""
               for v in values):
            out.append(None)
        else:
            out.append("\x1f".join(str(v) for v in values))
    return pd.Series(out, index=frame.index, dtype=object)


def _num(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:.2f}"


def _date(value) -> str:
    return "" if pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")


def _first(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    """frame indexed by key, keeping the first record (lowest source_row) of a duplicated key, so lookups
    never fail on duplicates. The duplicate itself is reported by VAL_KEY_UNIQUE (blocking)."""
    data = frame[frame[key].notna()].sort_values(SOURCE_ROW, kind="stable")
    return data.drop_duplicates(subset=[key], keep="first").set_index(key)


def _fsum(values) -> float:
    array = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype="float64")
    return math.fsum(array.tolist())


class Results:
    """Collects result rows and per-check counts."""

    def __init__(self):
        self.rows: list[dict] = []
        self.stats = {c.check_id: {"severity": c.severity, "description": c.description, "checked": 0,
                                   "failed": 0, "not_checkable": 0} for c in V.CHECKS}
        self.ids: set = set()

    def checked(self, check_id, n, not_checkable=0):
        self.stats[check_id]["checked"] += int(n)
        self.stats[check_id]["not_checkable"] += int(not_checkable)

    def add(self, check_id, dataset, source_row=None, record_key=None, related_dataset=None,
            related_source_row=None, observed=None, expected=None, detail=None, severity=None, part=None):
        severity = severity or V.CHECKS_BY_ID[check_id].severity
        if source_row is not None:
            rid = f"{check_id}:{dataset}:r{int(source_row):010d}" + (f":{part}" if part else "")
        else:
            rid = f"{check_id}:{dataset}:{part or '-'}"
        if rid in self.ids:
            raise ValidationIntegrityError(f"duplicate result_id {rid}")
        self.ids.add(rid)
        self.rows.append({
            "result_id": rid, "check_id": check_id, "severity": severity, "dataset": dataset,
            SOURCE_ROW: None if source_row is None else int(source_row), "record_key": record_key,
            "related_dataset": related_dataset,
            "related_source_row": None if related_source_row is None or pd.isna(related_source_row)
            else int(related_source_row),
            "observed": observed, "expected": expected, "detail": detail})
        if severity != V.INFO:
            self.stats[check_id]["failed"] += 1

    def frame(self) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame(columns=list(RESULT_COLUMNS))
        frame = pd.DataFrame(self.rows, columns=list(RESULT_COLUMNS))
        order = frame["check_id"].map(V.CHECK_ORDER)
        frame = frame.assign(_o=order, _r=frame[SOURCE_ROW].fillna(-1))
        return frame.sort_values(["_o", "dataset", "_r", "result_id"], kind="stable").drop(columns=["_o", "_r"])


# ---------- the validator ----------

class Validator:
    def __init__(self, contract, settings, processed, quarantine, log, cleaning_summary, window):
        self.contract, self.settings = contract, settings
        self.p, self.q, self.log = processed, quarantine, log
        self.cs = cleaning_summary
        self.window = window
        self.tol = contract.thresholds["money_tolerance"]
        self.r = Results()
        self.keep_missing = set(map(tuple, contract.cleaning.keep_when_missing)) if contract.cleaning else set()
        self.display = {n: self._display_keys(n) for n in contract.load_order}
        self.extra: dict = {}

    def _display_keys(self, name):
        frame, key = self.p[name], list(self.contract.table(name).key)
        def text(v):
            return _date(v) if isinstance(v, pd.Timestamp) else str(v)
        return pd.Series(["|".join(text(v) for v in values) for values in zip(*(frame[k].astype(object) for k in key))],
                         index=frame.index, dtype=object) if len(frame) else pd.Series([], dtype=object)

    def add_rows(self, check_id, name, mask, observed=None, expected=None, detail=None, related_dataset=None,
                 related=None, part=None):
        frame = self.p[name]
        for i in np.flatnonzero(np.asarray(mask, dtype=bool)):
            pick = (lambda x: x.iloc[i] if isinstance(x, pd.Series) else x)
            self.r.add(check_id, name, frame[SOURCE_ROW].iloc[i], self.display[name].iloc[i],
                       related_dataset=related_dataset, related_source_row=pick(related) if related is not None else None,
                       observed=pick(observed), expected=pick(expected), detail=pick(detail), part=part)

    # ---------- blocking ----------

    def schema(self, schemas: dict):
        for (kind, name), (stored, expected) in schemas.items():
            if stored is None:                     # an empty test-format file stores no schema
                self.r.checked("VAL_SCHEMA", 0, 1)
                continue
            self.r.checked("VAL_SCHEMA", 1)
            expected_list = [(c, _family(t)) for c, t in expected.items()]
            if stored != expected_list:
                got, want = dict(stored), dict(expected_list)
                problems = [f"missing {sorted(set(want) - set(got))}" if set(want) - set(got) else "",
                            f"unexpected {sorted(set(got) - set(want))}" if set(got) - set(want) else "",
                            ", ".join(f"{c}: {got[c]} (expected {want[c]})" for c in want if c in got and got[c] != want[c])]
                if [c for c, _ in stored if c in want] != [c for c, _ in expected_list if c in got]:
                    problems.append("column order differs")
                self.r.add("VAL_SCHEMA", name, part=kind, observed=f"{len(stored)} columns",
                           expected=f"{len(expected_list)} columns",
                           detail=f"{kind} file: " + "; ".join(p for p in problems if p))

    def counts(self):
        removed = self.log[self.log["action"] == "removed_duplicate"]
        for name in self.contract.load_order:
            raw = int(self.cs["inputs"]["raw_files"][name]["records"])
            rows = (self.p[name][SOURCE_ROW].tolist() + self.q[name][SOURCE_ROW].tolist()
                    + removed.loc[removed["dataset"] == name, SOURCE_ROW].astype(int).tolist())
            self.r.checked("VAL_COUNTS", 1)
            counter = Counter(rows)
            duplicates = sum(n - 1 for n in counter.values() if n > 1)
            missing = raw - len(set(r for r in counter if 1 <= r <= raw))
            outside = sum(1 for r in counter if not 1 <= r <= raw)
            if duplicates or missing or outside:
                n_removed = int((removed["dataset"] == name).sum())
                self.r.add("VAL_COUNTS", name, part="records",
                           observed=f"processed {len(self.p[name])} + quarantined {len(self.q[name])} + removed "
                                    f"{n_removed} = {len(rows)}",
                           expected=f"raw records {raw}, each exactly once",
                           detail=f"{duplicates} counted twice, {missing} missing, {outside} outside the raw file")

    def key_unique(self):
        for name in self.contract.load_order:
            table, frame = self.contract.table(name), self.p[name]
            keys = _keys(frame, table.key_columns)
            self.r.checked("VAL_KEY_UNIQUE", len(frame))
            first = pd.Series(frame[SOURCE_ROW].to_numpy(), index=keys.to_numpy())
            first = first[~first.index.duplicated()]
            dup = keys.notna() & keys.duplicated()
            self.add_rows("VAL_KEY_UNIQUE", name, dup, observed=self.display[name], expected="unique key",
                          detail="key also used by an earlier processed record", related_dataset=name,
                          related=keys.map(first))

    def foreign_keys(self):
        for name in self.contract.load_order:
            table, frame = self.contract.table(name), self.p[name]
            for fk in table.foreign_keys:
                if not fk.mandatory:
                    continue
                parent = self.contract.table(fk.references_table)
                parent_keys = set(_keys(self.p[fk.references_table], parent.key_columns).dropna())
                child = _keys(frame, fk.full_columns)
                empty = child.isna()
                approved = all((name, c) in self.keep_missing for c in fk.columns)
                bad = (~empty & ~child.isin(parent_keys)) | (empty & (not approved))
                self.r.checked("VAL_FK", len(frame) - (int(empty.sum()) if approved else 0))
                link = "+".join(fk.columns)
                observed = frame[fk.columns[0]].astype(object).where(frame[fk.columns[0]].notna(), "(empty)")
                self.add_rows("VAL_FK", name, bad, observed=observed.astype(str),
                              expected=f"a processed {fk.references_table} record", part=link,
                              detail=f"{link} does not resolve to a processed {fk.references_table} record",
                              related_dataset=fk.references_table)

    def _quarantined(self, name, column):
        """Parsed raw values of a quarantined column (readable ones; others counted)."""
        frame = self.q[name]
        if not len(frame):
            return pd.Series([], dtype="float64"), 0
        spec = self.contract.table(name).column(column)
        parsed = parse_column(frame[column].fillna("").astype(str), spec, self.contract)
        readable = parsed.status.isin(READABLE)
        return parsed.value[readable], int((~readable).sum())

    def _restockable_quarantined_returns(self):
        inv = self.settings.inventory
        frame = self.q[inv.returns]
        if not len(frame):
            return pd.Series(False, index=frame.index, dtype=bool), 0
        spec = self.contract.table(inv.returns).column(inv.return_reason)
        reason = parse_column(frame[inv.return_reason].fillna("").astype(str), spec, self.contract)
        readable = reason.status.isin(READABLE)
        restockable = ~(readable & reason.value.isin(self.settings.non_restockable_reasons))
        return restockable, int((~readable).sum())

    def unit_totals(self):
        inv = self.settings.inventory
        inventory = self.p[inv.inventory]
        # Sales
        stock_sold = _fsum(inventory[inv.units_sold])
        processed = _fsum(self.p[inv.sales][inv.sale_quantity])
        quarantined, unreadable = self._quarantined(inv.sales, inv.sale_quantity)
        q_sum = _fsum(quarantined)
        self.r.checked("VAL_TOTAL_SALES_UNITS", 1)
        sales_ok = stock_sold == processed + q_sum and unreadable == 0
        self.extra["sales_units"] = {"inventory_units_sold": stock_sold, "processed_sales_quantity": processed,
                                     "quarantined_sales_quantity": q_sum, "quarantined_unreadable": unreadable,
                                     "holds": sales_ok}
        if not sales_ok:
            self.r.add("VAL_TOTAL_SALES_UNITS", inv.inventory, part=inv.units_sold, related_dataset=inv.sales,
                       observed=f"inventory {inv.units_sold} total {_num(stock_sold)}",
                       expected=f"processed {_num(processed)} + quarantined {_num(q_sum)} = {_num(processed + q_sum)}",
                       detail=f"difference {_num(stock_sold - processed - q_sum)}; {unreadable} quarantined quantities unreadable")
        # Returns (V6: non-restockable returns never go back into stock)
        stock_returned = _fsum(inventory[inv.units_returned])
        returns = self.p[inv.returns]
        restock = ~returns[inv.return_reason].isin(self.settings.non_restockable_reasons)
        processed_r = _fsum(returns.loc[restock, inv.return_quantity])
        q_restock, unreadable_reason = self._restockable_quarantined_returns()
        quantities, unreadable_qty = self._quarantined(inv.returns, inv.return_quantity)
        q_r = _fsum(quantities[q_restock.reindex(quantities.index, fill_value=False)]) if len(quantities) else 0.0
        self.r.checked("VAL_TOTAL_RETURN_UNITS", 1)
        returns_ok = stock_returned == processed_r + q_r and unreadable_qty == 0
        self.extra["return_units"] = {
            "inventory_units_returned": stock_returned, "processed_restockable_quantity": processed_r,
            "quarantined_restockable_quantity": q_r, "processed_non_restockable_quantity":
            _fsum(returns.loc[~restock, inv.return_quantity]), "quarantined_unreadable_quantity": unreadable_qty,
            "quarantined_unreadable_reason": unreadable_reason,
            "non_restockable_reasons": list(self.settings.non_restockable_reasons), "holds": returns_ok}
        if not returns_ok:
            self.r.add("VAL_TOTAL_RETURN_UNITS", inv.inventory, part=inv.units_returned, related_dataset=inv.returns,
                       observed=f"inventory {inv.units_returned} total {_num(stock_returned)}",
                       expected=f"processed restockable {_num(processed_r)} + quarantined restockable {_num(q_r)} = "
                                f"{_num(processed_r + q_r)}",
                       detail=f"difference {_num(stock_returned - processed_r - q_r)}; {unreadable_qty} quarantined "
                              "quantities unreadable")

    def totals(self, raw_sums: dict):
        rows = []
        corrected = self.log[self.log["action"] == "corrected"]
        for name, column in self.settings.totals:
            spec = self.contract.table(name).column(column)
            entries = corrected[(corrected["dataset"] == name) & (corrected["column"] == column)]
            effects = defaultdict(float)
            if len(entries):
                before = parse_column(entries["original_value"].fillna("").astype(str), spec, self.contract).value
                after = parse_column(entries["corrected_value"].fillna("").astype(str), spec, self.contract).value
                delta = (after.to_numpy(dtype="float64") - before.to_numpy(dtype="float64"))
                for rule, d in zip(entries["cleaning_rule"], delta):
                    effects[V.CORRECTION_EFFECTS.get(rule, "conversions")] += 0.0 if np.isnan(d) else float(d)
            effect = math.fsum(effects.values())
            raw, removed = raw_sums[(name, column)]
            processed = _fsum(self.p[name][column])
            quarantined, _ = self._quarantined(name, column)
            q_sum = _fsum(quarantined)
            exact = spec.kind is Kind.INTEGER
            holds, difference = V.totals_identity(raw, effect, processed, q_sum, removed, exact, self.tol)
            self.r.checked("VAL_TOTALS", 1)
            row = {"dataset": name, "metric": column, "raw": round(raw, 2), "processed": round(processed, 2),
                   "quarantined": round(q_sum, 2), "removed": round(removed, 2),
                   "correction_effect": round(effect, 2),
                   "correction_effect_by_decision": {k: round(v, 2) for k, v in sorted(effects.items())},
                   "difference": round(difference, 6) + 0.0, "holds": bool(holds)}
            rows.append(row)
            if not holds:
                self.r.add("VAL_TOTALS", name, part=column,
                           observed=f"processed {_num(processed)} + quarantined {_num(q_sum)} + removed {_num(removed)}",
                           expected=f"raw {_num(raw)} + correction effect {_num(effect)}",
                           detail=f"{column}: difference {difference:.6f} (tolerance "
                                  f"{'exact' if exact else self.tol})")
        self.extra["totals"] = rows

    # ---------- warnings ----------

    def approved_empty(self):
        for name, column in sorted(self.keep_missing):
            frame = self.p[name]
            empty = frame[column].isna()
            self.r.checked("VAL_APPROVED_EMPTY", len(frame))
            self.add_rows("VAL_APPROVED_EMPTY", name, empty, observed="(empty)", expected=f"{column} (optional by D5/D6)",
                          detail=f"{column} kept empty by cleaning (approved, never inferred)", part=column)

    def sales_rules(self):
        s, products = self.p["sales"], self.p["products"]
        bad, known = V.line_arithmetic_bad(s.quantity, s.unit_price, s.discount_amount, s.net_amount, self.tol)
        self.r.checked("VAL_LINE_ARITHMETIC", known.sum(), (~known).sum())
        computed = (s.quantity.astype("float64") * s.unit_price - s.discount_amount).map(_num)
        self.add_rows("VAL_LINE_ARITHMETIC", "sales", bad, observed="net_amount " + s.net_amount.map(_num),
                      expected="quantity x unit_price - discount_amount = " + computed)
        product = _first(products, "product_id")
        list_price = s.product_id.map(product.list_price)
        low, high = self.contract.thresholds["unit_price_to_list_price_range"]
        bad, known = V.price_ratio_bad(s.unit_price, list_price, low, high)
        self.r.checked("VAL_PRICE_VS_LIST", known.sum(), (~known).sum())
        ratio = (s.unit_price / list_price).map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        self.add_rows("VAL_PRICE_VS_LIST", "sales", bad, observed="ratio " + ratio,
                      expected=f"{low} to {high} x list_price", related_dataset="products",
                      related=s.product_id.map(product[SOURCE_ROW]))
        # One date per order
        ordered = s.sort_values(SOURCE_ROW, kind="stable")
        known = ordered.order_id.notna() & ordered.order_date.notna()
        first = ordered[known].groupby("order_id").first()
        first_date = s.order_id.map(first.order_date)
        first_row = s.order_id.map(first[SOURCE_ROW])
        bad = s.order_id.notna() & s.order_date.notna() & (s.order_date != first_date)
        self.r.checked("VAL_ORDER_SAME_DATE", int((s.order_id.notna() & s.order_date.notna()).sum()))
        self.add_rows("VAL_ORDER_SAME_DATE", "sales", bad, observed="order_date " + s.order_date.map(_date),
                      expected="order_date " + first_date.map(_date), related_dataset="sales", related=first_row,
                      detail="lines of order " + s.order_id.astype(str) + " have different dates")

    def return_rules(self):
        r, s = self.p["returns"], self.p["sales"]
        sale = _first(s, "sale_id")
        joined = pd.DataFrame({"net": r.sale_id.map(sale.net_amount), "sold": r.sale_id.map(sale.quantity),
                               "odate": r.sale_id.map(sale.order_date), "srow": r.sale_id.map(sale[SOURCE_ROW])})
        bad, known, expected = V.refund_bad(r.refund_amount, joined.net, r.quantity, joined.sold, self.tol)
        self.r.checked("VAL_REFUND_MATCHES_SALE", known.sum(), (~known).sum())
        self.add_rows("VAL_REFUND_MATCHES_SALE", "returns", bad, observed="refund_amount " + r.refund_amount.map(_num),
                      expected="expected refund " + expected.map(_num), related_dataset="sales", related=joined.srow)
        bad, known = V.return_before_sale(r.return_date, joined.odate)
        self.r.checked("VAL_RETURN_AFTER_SALE", known.sum(), (~known).sum())
        self.add_rows("VAL_RETURN_AFTER_SALE", "returns", bad, observed="return_date " + r.return_date.map(_date),
                      expected="on or after order_date " + joined.odate.map(_date), related_dataset="sales",
                      related=joined.srow)
        totals = r.groupby("sale_id").agg(returned=("quantity", "sum"), last=(SOURCE_ROW, "max"),
                                          rows=(SOURCE_ROW, lambda x: ", ".join(map(str, sorted(x)))))
        totals["sold"] = pd.to_numeric(pd.Series(totals.index.map(sale.quantity), index=totals.index),
                                       errors="coerce").astype("float64")
        totals["returned"] = totals["returned"].astype("float64")
        totals["srow"] = totals.index.map(sale[SOURCE_ROW])
        known = totals.sold.notna()
        self.r.checked("VAL_RETURN_QTY_NOT_ABOVE_SALE", int(known.sum()), int((~known).sum()))
        positions = pd.Series(np.arange(len(r)), index=r[SOURCE_ROW].to_numpy())
        positions = positions[~positions.index.duplicated()]
        for sale_id, t in totals[known & (totals.returned > totals.sold)].iterrows():
            i = positions[t["last"]]
            self.r.add("VAL_RETURN_QTY_NOT_ABOVE_SALE", "returns", t["last"], self.display["returns"].iloc[i],
                       related_dataset="sales", related_source_row=t.srow,
                       observed=f"returned {_num(t.returned)}", expected=f"at most sold {_num(t.sold)}",
                       detail=f"returns of sale {sale_id}: source_rows {t.rows}")

    def inventory_rules(self):
        inv = self.p["inventory"]
        bad, known = V.inventory_balance_bad(inv.opening_stock, inv.units_received, inv.units_returned,
                                             inv.units_sold, inv.closing_stock)
        self.r.checked("VAL_INVENTORY_BALANCE", known.sum(), (~known).sum())
        expected = (inv.opening_stock.astype("float64") + inv.units_received + inv.units_returned - inv.units_sold)
        self.add_rows("VAL_INVENTORY_BALANCE", "inventory", bad, observed="closing_stock " + inv.closing_stock.map(_num),
                      expected="opening + received + returned - sold = " + expected.map(_num))
        bad, previous, compared = V.carry_forward(inv, "product_id", "snapshot_date", "opening_stock", "closing_stock")
        self.r.checked("VAL_INVENTORY_CARRY_FORWARD", compared.sum())
        closing = inv.drop_duplicates(subset=[SOURCE_ROW]).set_index(SOURCE_ROW).closing_stock
        self.add_rows("VAL_INVENTORY_CARRY_FORWARD", "inventory", bad,
                      observed="opening_stock " + inv.opening_stock.map(_num),
                      expected="previous closing_stock " + previous.map(lambda x: _num(closing.get(x)) if pd.notna(x) else ""),
                      related_dataset="inventory", related=previous)
        bad, known = V.stockout_bad(inv.is_stockout, inv.closing_stock)
        self.r.checked("VAL_STOCKOUT_FLAG", known.sum(), (~known).sum())
        self.add_rows("VAL_STOCKOUT_FLAG", "inventory", bad, observed="is_stockout " + inv.is_stockout.astype(str),
                      expected="closing_stock " + inv.closing_stock.map(_num) + " (stockout when 0)")

    def _date_candidates(self, frame, column, table):
        spec = self.contract.table(table).column(column)
        raw = frame[column].fillna("").astype(str)
        parsed = parse_column(raw, spec, self.contract)
        out = []
        for value, status, text in zip(parsed.value, parsed.status, raw):
            out.append({pd.Timestamp(value)} if status in READABLE and pd.notna(value) else date_readings(text))
        return out

    def inventory_days(self):
        inv_links = self.settings.inventory
        inv = self.p[inv_links.inventory]
        s, r = self.p[inv_links.sales], self.p[inv_links.returns]
        # Processed figures per product and day
        sold = s.groupby([inv_links.sale_product, inv_links.sale_date])[inv_links.sale_quantity].sum()
        product_of_sale = _first(s, inv_links.sale_key)[inv_links.sale_product]
        restock = ~r[inv_links.return_reason].isin(self.settings.non_restockable_reasons)
        rr = r[restock]
        returned = rr.groupby([rr[inv_links.return_link].map(product_of_sale), rr[inv_links.return_date]])[
            inv_links.return_quantity].sum()
        # Quarantined candidates (product, possible date); never used to change any record
        qs = self.q[inv_links.sales]
        sale_candidates = defaultdict(list)       # product -> [(record, quantity, possible dates)]
        q_product_of_sale = {}
        if len(qs):
            quantities = self._quantities(qs, inv_links.sales, inv_links.sale_quantity)
            for row, product, sale_id, quantity, dates in zip(
                    qs[SOURCE_ROW], qs[inv_links.sale_product].fillna("").str.strip(),
                    qs[inv_links.sale_key].fillna("").str.strip(), quantities,
                    self._date_candidates(qs, inv_links.sale_date, inv_links.sales)):
                q_product_of_sale.setdefault(sale_id, product)
                if product:
                    sale_candidates[product].append((int(row), quantity, tuple(dates)))
        qr = self.q[inv_links.returns]
        return_candidates = defaultdict(list)
        if len(qr):
            restockable, _ = self._restockable_quarantined_returns()
            quantities = self._quantities(qr, inv_links.returns, inv_links.return_quantity)
            for row, link, quantity, dates, keep in zip(
                    qr[SOURCE_ROW], qr[inv_links.return_link].fillna("").str.strip(), quantities,
                    self._date_candidates(qr, inv_links.return_date, inv_links.returns), restockable):
                product = product_of_sale.get(link, q_product_of_sale.get(link))
                if keep and product:
                    return_candidates[product].append((int(row), quantity, tuple(dates)))
        self._gaps("VAL_INVENTORY_VS_SALES_DAY", inv, inv_links.units_sold, sold, sale_candidates, inv_links.sales,
                   "processed sales quantity")
        self._gaps("VAL_INVENTORY_VS_RETURNS_DAY", inv, inv_links.units_returned, returned, return_candidates,
                   inv_links.returns, "processed restockable return quantity")

    def _quantities(self, frame, table, column):
        spec = self.contract.table(table).column(column)
        parsed = parse_column(frame[column].fillna("").astype(str), spec, self.contract)
        return [float(v) if s in READABLE and pd.notna(v) else None for v, s in zip(parsed.value, parsed.status)]

    def _gaps(self, check_id, inv, column, processed_units: pd.Series, candidates: dict, related, label):
        classes = Counter()
        units = Counter()
        keys = list(zip(inv["product_id"], inv["snapshot_date"]))
        seen = set()
        figures = []
        positive = defaultdict(dict)               # product -> {date: gap} (first row of a product-day)
        for i, key in enumerate(keys):
            seen.add(key)
            stock = float(inv[column].iloc[i]) if pd.notna(inv[column].iloc[i]) else None
            if stock is None:
                self.r.checked(check_id, 0, 1)
                continue
            processed = float(processed_units.get(key, 0))
            self.r.checked(check_id, 1)
            figures.append((i, key, stock, processed))
            if stock > processed:
                positive[key[0]].setdefault(key[1], stock - processed)
        # Quarantined quantity that can account for each gap: each record on at most one possible date
        assigned = {}
        for product, gaps in positive.items():
            for day, quantity in V.allocate_quarantined(gaps, candidates.get(product, [])).items():
                assigned[(product, day)] = quantity
        used = set()
        for i, key, stock, processed in figures:
            share = assigned.get(key, 0.0) if key not in used else 0.0
            used.add(key)
            gap_class = V.classify_gap(stock, processed, share)
            if gap_class is None:
                continue
            classes[gap_class] += 1
            units[gap_class] += stock - processed
            if gap_class == V.EXPLAINED:
                note = f" (quarantined quantity {_num(share)} accounts for it)"
            elif gap_class == V.UNEXPLAINED:
                note = f" (quarantined quantity that can account for it: {_num(share) or '0'})"
            else:
                note = ""
            self.r.add(check_id, "inventory", inv[SOURCE_ROW].iloc[i], self.display["inventory"].iloc[i],
                       related_dataset=related, observed=f"{column} {_num(stock)}", expected=f"{label} {_num(processed)}",
                       detail=f"{gap_class}: gap {_num(stock - processed)}" + note,
                       severity=V.INFO if gap_class == V.EXPLAINED else None)
        for key, value in processed_units.items():
            if key in seen or not value:
                continue
            product, day = key
            self.r.checked(check_id, 1)
            classes[V.INVENTORY_LOWER] += 1
            units[V.INVENTORY_LOWER] -= float(value)
            self.r.add(check_id, "inventory", part=f"{product}:{_date(day)}", related_dataset=related,
                       observed=f"no inventory row for {product} on {_date(day)}", expected=f"{label} {_num(value)}",
                       detail=f"{V.INVENTORY_LOWER}: gap {_num(-float(value))}")
        self.extra.setdefault("inventory_gaps", {})[check_id] = {
            "classes": {k: int(classes[k]) for k in (V.EXPLAINED, V.UNEXPLAINED, V.INVENTORY_LOWER)},
            "units": {k: _num(units[k]) or "0" for k in (V.EXPLAINED, V.UNEXPLAINED, V.INVENTORY_LOWER)}}

    def other_rules(self):
        p = self.p["products"]
        known = p.unit_cost.notna() & p.list_price.notna()
        bad = known & (p.unit_cost >= p.list_price)
        self.r.checked("VAL_COST_BELOW_PRICE", known.sum(), (~known).sum())
        self.add_rows("VAL_COST_BELOW_PRICE", "products", bad, observed="unit_cost " + p.unit_cost.map(_num),
                      expected="below list_price " + p.list_price.map(_num))
        mapping = self.contract.extra.get("subcategories_by_category", {})
        known = p.category.notna() & p.subcategory.notna()
        inside = pd.Series([sub in mapping.get(cat, ()) for cat, sub in zip(p.category, p.subcategory)], index=p.index)
        self.r.checked("VAL_SUBCATEGORY_IN_CATEGORY", known.sum(), (~known).sum())
        self.add_rows("VAL_SUBCATEGORY_IN_CATEGORY", "products", known & ~inside,
                      observed="subcategory " + p.subcategory.astype(str), expected="a subcategory of " + p.category.astype(str))
        m = self.p["marketing"]
        known = m.clicks.notna() & m.impressions.notna()
        self.r.checked("VAL_CLICKS_LE_IMPRESSIONS", known.sum(), (~known).sum())
        self.add_rows("VAL_CLICKS_LE_IMPRESSIONS", "marketing", known & (m.clicks > m.impressions),
                      observed="clicks " + m.clicks.map(_num), expected="at most impressions " + m.impressions.map(_num))
        known = m.channel.notna() & m.campaign.notna()
        match = pd.Series([isinstance(ch, str) and isinstance(cp, str) and cp.startswith(ch + "_")
                           for ch, cp in zip(m.channel, m.campaign)], index=m.index)
        self.r.checked("VAL_CHANNEL_MATCHES_CAMPAIGN", known.sum(), (~known).sum())
        self.add_rows("VAL_CHANNEL_MATCHES_CAMPAIGN", "marketing", known & ~match,
                      observed="campaign " + m.campaign.astype(str), expected="starting with " + m.channel.astype(str) + "_")
        start, end = self.window
        for name in self.contract.load_order:
            frame = self.p[name]
            for spec in self.contract.table(name).columns:
                if spec.kind is not Kind.DATE or spec.date_window is None:
                    continue
                values = frame[spec.name]
                known = values.notna()
                outside = known & ((values > end) if spec.date_window is DateWindow.NOT_AFTER_END
                                   else ((values < start) | (values > end)))
                text = (f"on or before {end.date()}" if spec.date_window is DateWindow.NOT_AFTER_END
                        else f"{start.date()} to {end.date()}")
                self.r.checked("VAL_DATE_WINDOW", known.sum(), (~known).sum())
                self.add_rows("VAL_DATE_WINDOW", name, outside, observed=f"{spec.name} " + values.map(_date),
                              expected=text, part=spec.name)
        e, t = self.p["expenses"], self.contract.thresholds
        bad, checked, medians = V.expense_outliers(e.category, e.amount, t["expense_outlier_ratio"],
                                                   t["expense_outlier_min_observations"],
                                                   set(t["expense_outlier_excluded_categories"]))
        self.r.checked("VAL_EXPENSE_TYPICAL", checked.sum(), (~checked).sum())
        ratio = t["expense_outlier_ratio"]
        self.add_rows("VAL_EXPENSE_TYPICAL", "expenses", bad, observed="amount " + e.amount.map(_num),
                      expected=medians.map(lambda x: f"{x / ratio:.2f} to {x * ratio:.2f}"),
                      detail=e.category.astype(str) + " category median " + medians.map(_num))

    def run(self, schemas, raw_sums) -> "Results":
        self.schema(schemas)
        self.counts()
        self.key_unique()
        self.foreign_keys()
        self.unit_totals()
        self.totals(raw_sums)
        self.approved_empty()
        self.sales_rules()
        self.return_rules()
        self.inventory_rules()
        self.inventory_days()
        self.other_rules()
        return self.r


_FAMILIES = {L.STRING: "string", L.INT: "integer", L.NULLABLE_INT: "integer", L.FLOAT: "float",
             L.BOOLEAN: "boolean", L.DATE: "date"}
_PANDAS = {"object": "string", "str": "string", "string": "string", "int64": "integer", "Int64": "integer",
           "float64": "float", "boolean": "boolean", "bool": "boolean", "datetime64[ns]": "date"}
_ARROW = {"string": "string", "large_string": "string", "int64": "integer", "double": "float", "bool": "boolean",
          "timestamp[ns]": "date"}


def _family(kind: str) -> str:
    return _FAMILIES[kind]


def stored_schema(path: Path, table_format) -> list | None:
    """(column, type family) as stored in the file, without loading the data."""
    if table_format.suffix == ".parquet":
        import pyarrow.parquet as pq
        return [(f.name, _ARROW.get(str(f.type), str(f.type))) for f in pq.read_schema(path)
                if f.name != "__index_level_0__"]
    with open(path, "rb") as handle:
        try:
            frame = pickle.load(handle)
        except EOFError:
            return None
    return [(c, _PANDAS.get(str(t), str(t))) for c, t in frame.dtypes.items()]


# ---------- inputs ----------

def _inputs(contract, data_dir: Path, table_format):
    b = contract.business_id
    folder = cleaning_dir(b, data_dir)
    suffix = table_format.suffix
    paths = {"cleaning_summary": folder / "cleaning_summary.json", "cleaning_log": folder / f"cleaning_log{suffix}"}
    for name in contract.load_order:
        paths[f"processed/{name}"] = processed_dir(b, data_dir) / f"{name}{suffix}"
        paths[f"quarantine/{name}"] = processed_dir(b, data_dir) / "quarantine" / f"{name}{suffix}"
        paths[f"raw/{name}"] = raw_table_path(b, name, data_dir)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise ValidationInputError(f"Cleaning outputs or raw files not found: {missing[:5]}. Run cleaning first.")
    summary = json.loads(paths["cleaning_summary"].read_text(encoding="utf-8"))
    problems = []
    if summary.get("business_id") != b:
        problems.append(f"the cleaning summary is for '{summary.get('business_id')}'")
    if summary.get("contract_version") != contract.contract_version or \
            summary.get("inputs", {}).get("detection_contract_version") != contract.contract_version:
        problems.append(f"cleaning used contract {summary.get('contract_version')} (detection "
                        f"{summary.get('inputs', {}).get('detection_contract_version')}); the current contract is "
                        f"{contract.contract_version}")
    inputs = summary.get("inputs", {})
    for name in contract.load_order:
        recorded = inputs.get("raw_files", {}).get(name, {}).get("sha256")
        if file_sha256(paths[f"raw/{name}"]) != recorded:
            problems.append(f"{paths[f'raw/{name}'].name} changed since cleaning (SHA-256 differs)")
    findings = detection_dir(b, data_dir) / str(inputs.get("findings_file", ""))
    paths["findings"] = findings
    if not findings.is_file():
        problems.append(f"findings file not found: {findings}")
    elif file_sha256(findings) != inputs.get("findings_sha256"):
        problems.append(f"{findings.name} changed since cleaning (SHA-256 differs)")
    if problems:
        raise ValidationInputError("Validation stopped before writing anything: " + "; ".join(problems))
    return paths, summary


def _raw_sums(contract, settings, paths, removed_rows: dict, chunk_size: int) -> dict:
    """Streams the raw files once: readable totals per metric, and the part in removed duplicates."""
    out = {}
    by_table = defaultdict(list)
    for name, column in settings.totals:
        by_table[name].append(column)
    for name, columns in by_table.items():
        specs = {c: contract.table(name).column(c) for c in columns}
        totals = {c: [] for c in columns}
        removed = {c: [] for c in columns}
        drop = removed_rows.get(name, set())
        for chunk in iter_raw_chunks(paths[f"raw/{name}"], chunk_size):
            in_removed = chunk[SOURCE_ROW].isin(drop).to_numpy()
            for c in columns:
                parsed = parse_column(chunk[c], specs[c], contract)
                readable = parsed.status.isin(READABLE).to_numpy()
                values = parsed.value.to_numpy(dtype="float64")
                totals[c].extend(values[readable].tolist())
                removed[c].extend(values[readable & in_removed].tolist())
        for c in columns:
            out[(name, c)] = (math.fsum(totals[c]), math.fsum(removed[c]))
    return out


def validate_business(business_id: str, data_dir: Path = DATA_DIR, overwrite: bool = False, write_csv: bool = False,
                      table_format=None, chunk_size: int = DEFAULT_CHUNK_SIZE) -> ValidationResult:
    data_dir = Path(data_dir)
    contract = get_contract(business_id)
    settings = V.SETTINGS.get(business_id)
    if settings is None:
        raise ValueError(f"no validation settings for business '{business_id}'")
    table_format = table_format or L.ParquetTableFormat()
    paths, summary = _inputs(contract, data_dir, table_format)
    checksums = {key: file_sha256(path) for key, path in sorted(paths.items())}

    schemas, processed, quarantine = {}, {}, {}
    for name in contract.load_order:
        p_cols = L.processed_columns(contract.table(name))
        q_cols = L.quarantine_columns(read_header(paths[f"raw/{name}"]))
        schemas[("processed", name)] = (stored_schema(paths[f"processed/{name}"], table_format), p_cols)
        schemas[("quarantine", name)] = (stored_schema(paths[f"quarantine/{name}"], table_format), q_cols)
        processed[name] = table_format.read(paths[f"processed/{name}"], p_cols)
        quarantine[name] = table_format.read(paths[f"quarantine/{name}"], q_cols)
    log = table_format.read(paths["cleaning_log"], L.LOG_COLUMNS)
    mismatch = [f"{name}: processed {len(processed[name])} / {d['processed_records']}, quarantined "
                f"{len(quarantine[name])} / {d['quarantined_records']}"
                for name, d in summary["datasets"].items()
                if len(processed[name]) != d["processed_records"] or len(quarantine[name]) != d["quarantined_records"]]
    if mismatch:
        raise ValidationInputError("Validation stopped before writing anything: row counts differ from the cleaning "
                                   "summary: " + "; ".join(mismatch))

    removed = log[log["action"] == "removed_duplicate"]
    removed_rows = {n: set(g[SOURCE_ROW].astype(int)) for n, g in removed.groupby("dataset")}
    raw_sums = _raw_sums(contract, settings, paths, removed_rows, chunk_size)
    business = get_business(business_id)
    window = (pd.Timestamp(business.start_date), pd.Timestamp(business.end_date))
    validator = Validator(contract, settings, processed, quarantine, log, summary, window)
    results = validator.run(schemas, raw_sums)
    frame = results.frame()

    failed = Counter()
    for check_id, stat in results.stats.items():
        failed[stat["severity"]] += stat["failed"]
    gate = V.gate(failed)
    report = build_summary(contract, settings, summary, checksums, results, validator.extra, gate, len(frame))

    target = validation_dir(business_id, data_dir)
    with StagedOutputs(business_id, data_dir, overwrite=overwrite, targets=(target,)) as staged:
        folder = staged.staged(target)
        path = folder / f"validation_results{table_format.suffix}"
        writer = L.TableWriter(path, table_format, RESULT_COLUMNS, path.with_suffix(".csv") if write_csv else None)
        try:
            writer.append(frame)
        finally:
            writer.close()
        write_json(report, folder / "validation_summary.json", business_id, data_dir)
        changed = [key for key, path in paths.items() if file_sha256(path) != checksums[key]]
        if changed:
            raise ValidationIntegrityError(f"inputs changed while validation was running: {changed}")
        staged.commit()
    return ValidationResult(target, report)


def build_summary(contract, settings, cleaning_summary, checksums, results, extra, gate, n_results) -> dict:
    failed = Counter()
    for stat in results.stats.values():
        failed[stat["severity"]] += stat["failed"]
    postponed = {}
    for name, d in cleaning_summary["datasets"].items():
        for rule, n in d.get("postponed_to_post_cleaning_validation", {}).items():
            check = {"RET_REFUND_MATCHES_SALE": "VAL_REFUND_MATCHES_SALE",
                     "RET_TOTAL_QTY_NOT_ABOVE_SALE": "VAL_RETURN_QTY_NOT_ABOVE_SALE"}.get(rule)
            postponed[rule] = {"dataset": name, "postponed_by_detection": int(n), "validated_by": check,
                               "failures_now": results.stats[check]["failed"] if check else None,
                               "checked_now": results.stats[check]["checked"] if check else None}
    return {
        "report_type": "validation",
        "business_id": contract.business_id,
        "contract_version": contract.contract_version,
        "gate": gate,
        "failed_by_severity": {s: int(failed[s]) for s in (V.BLOCKING, V.WARNING)},
        "results": int(n_results),
        "inputs_sha256": checksums,
        "settings": asdict(settings),
        "checks": results.stats,
        "unit_reconciliation": {"sales": extra.get("sales_units"), "returns": extra.get("return_units")},
        "totals_reconciliation": extra.get("totals", []),
        "inventory_gaps": extra.get("inventory_gaps", {}),
        "postponed_checks": postponed,
        "notes": [
            "Read-only: no input file was changed (checked by SHA-256 before publishing).",
            "VAL_TOTALS: processed + quarantined + removed = raw + correction effect; correction effect = corrected - "
            "original value (D1, D2, D3; conversions have no effect).",
            "Quarantined and removed records use their raw values; unreadable values are excluded from every term.",
            "Inventory: defective returns are never restocked (V6); inventory never changes any record.",
            "Inventory gaps explained by a quarantined record are severity 'info' and do not affect the gate.",
        ],
    }


def _print_summary(summary: dict) -> None:
    print(f"\nPost-cleaning validation - {summary['business_id']} (contract {summary['contract_version']})")
    print(f"Gate: {summary['gate']}  (blocking failures {summary['failed_by_severity']['blocking']:,}, "
          f"warnings {summary['failed_by_severity']['warning']:,})\n")
    print(f"{'check':<32}{'severity':<10}{'checked':>10}{'failed':>9}")
    for check_id, s in summary["checks"].items():
        print(f"{check_id:<32}{s['severity']:<10}{s['checked']:>10,}{s['failed']:>9,}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the cleaned data (read-only).")
    parser.add_argument("--business", required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--csv", action="store_true", help="also write validation_results.csv")
    parser.add_argument("--overwrite", action="store_true", help="replace previous validation outputs")
    args = parser.parse_args(argv)
    try:
        result = validate_business(args.business, args.data_dir, args.overwrite, args.csv)
    except (FileExistsError, FileNotFoundError, ValueError, InterruptedRunFound, OutputReplaceError,
            ValidationIntegrityError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_ERROR
    _print_summary(result.summary)
    print(f"\nOutputs: {result.reports_dir}")
    return EXIT_FAIL if result.gate == V.FAIL else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
