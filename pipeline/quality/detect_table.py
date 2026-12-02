"""Detection for one table, chunk by chunk, plus its end-of-table rules.

Order of work for each chunk (records arrive in source_row order):
 1. duplicates      copies get only a duplicate finding and are excluded from everything else
 2. business_id     wrong business -> GEN_BUSINESS_ID (a root cause for broken links)
 3. key             empty key part -> GEN_KEY_MISSING
 4. cells           missing required values, ID formats, dates, numbers, booleans, categories, ranges
 5. relationships   orphans / invalid references (parent indexes from earlier tables)
 6. cross-dataset   SAL_PRICE_VS_LIST, RET_AFTER_SALE, RET_REFUND_MATCHES_SALE
 7. record rules    arithmetic, inventory balance, stock-out flag, marketing, products
 8. collect         compact data for end-of-table rules and, for referenced tables, the parent index

Root causes: GEN_RANGE, GEN_BUSINESS_ID and SAL_PRICE_VS_LIST findings are registered per
(record, column). A later rule that fails on a record and uses one of those columns points to
that finding (root_cause_finding_id) and is counted as secondary. A rule whose inputs cannot be
read (empty, invalid or ambiguous) is not evaluated; this is counted as "not checkable".
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd

from pipeline.ingestion.raw_reader import SOURCE_ROW
from pipeline.quality import findings as F
from pipeline.quality.contracts import BUSINESS_ID, BusinessContract, DateWindow, Kind, Severity
from pipeline.quality.detect_keys import KeyTracker, composite_key
from pipeline.quality.detect_references import (
    ParentIndex,
    _days,
    check_relationships,
    price_vs_list,
    return_row_checks,
    return_totals_findings,
)
from pipeline.quality.parsers import (
    AMBIGUOUS,
    EMPTY,
    INVALID,
    NONSTANDARD,
    parse_column,
)

NUMERIC_KINDS = (Kind.INTEGER, Kind.DECIMAL, Kind.MONEY)
HIGH_WHEN_MISSING = (Kind.DATE, Kind.MONEY, Kind.INTEGER, Kind.DECIMAL, Kind.BOOLEAN)
ROW_RULES = {"PRD_COST_BELOW_PRICE", "PRD_SUBCATEGORY_IN_CATEGORY", "SAL_LINE_ARITHMETIC", "SAL_PRICE_VS_LIST",
             "RET_AFTER_SALE", "RET_REFUND_MATCHES_SALE", "INV_BALANCE", "INV_STOCKOUT_FLAG",
             "MKT_CLICKS_LE_IMPRESSIONS", "MKT_CHANNEL_MATCHES_CAMPAIGN"}
END_RULES = {"SAL_ORDER_SAME_DATE", "INV_CARRY_FORWARD", "EXP_AMOUNT_TYPICAL", "RET_TOTAL_QTY_NOT_ABOVE_SALE"}
IMPLEMENTED_TABLE_RULES = ROW_RULES | END_RULES


@dataclass
class TableStats:
    records: int = 0
    duplicate_copies: int = 0
    exact_duplicates: int = 0
    conflicting_duplicates: int = 0
    not_checkable: Counter = field(default_factory=Counter)    # (rule_id, reason) -> records
    postponed: Counter = field(default_factory=Counter)        # rule_id -> records (or sales)
    date_order_evidence: dict = field(default_factory=lambda: defaultdict(Counter))
    notes: list = field(default_factory=list)


class TableDetector:
    def __init__(self, dataset: str, contract: BusinessContract, header: list[str], indexes: dict,
                 window: tuple[pd.Timestamp, pd.Timestamp], build_parent_index: bool):
        self.dataset = dataset
        self.contract = contract
        self.table = contract.table(dataset)
        self.header = header
        self.present = set(header)
        self.indexes = indexes
        self.window = window
        self.stats = TableStats()
        self.missing_columns = [c for c in self.table.column_names if c not in self.present]
        self.unexpected_columns = [c for c in header if c not in self.table.column_names]
        self.column_order = {c: i for i, c in enumerate(self.table.column_names)}
        for i, c in enumerate(self.unexpected_columns):
            self.column_order[c] = 1_000 + i
        self.rule_ids = {r.rule_id for r in self.table.rules}
        self.key_ok = all(c in self.present for c in self.table.key_columns)
        self.keys = KeyTracker(list(self.table.key_columns), header) if self.key_ok else None
        if not self.key_ok:
            self.stats.notes.append("key column missing: duplicate and relationship checks skipped")
        self.parent = ParentIndex(dataset) if build_parent_index and self.key_ok else None
        self.fk_columns = {c for fk in self.table.foreign_keys for c in fk.columns}
        self._collect = defaultdict(list)

    # ---------- dataset level ----------

    def dataset_findings(self) -> pd.DataFrame:
        frames = []
        for rule_id, columns in (("DS_MISSING_COLUMN", self.missing_columns),
                                 ("DS_UNEXPECTED_COLUMN", self.unexpected_columns)):
            if columns:
                rows = pd.DataFrame({"source_row": [None] * len(columns),
                                     BUSINESS_ID: [self.contract.business_id] * len(columns),
                                     "record_key": [None] * len(columns)})
                frames.append(F.build(self.dataset, self.contract.rule(rule_id), rows,
                                      column=pd.Series(columns), observed=pd.Series(columns),
                                      description=f"{self.contract.rule(rule_id).description}"))
        return pd.concat(frames) if frames else F.empty_findings()

    # ---------- per chunk ----------

    def process(self, chunk: pd.DataFrame) -> pd.DataFrame:
        self.stats.records += len(chunk)
        key_cols = [c for c in self.table.key if c in self.present]
        chunk = chunk.assign(record_key=composite_key(chunk, key_cols).str.replace("\x1f", "|", regex=False)
                             if key_cols else None)
        out = []

        # 1. duplicates
        is_copy = pd.Series(False, index=chunk.index)
        if self.keys is not None:
            # Copies are known now; whether each is exact or conflicting is decided at the end of
            # the table by comparing the original content (see KeyTracker.resolve).
            is_copy, _candidates = self.keys.update(chunk)
            self.stats.duplicate_copies += int(is_copy.sum())
        rows = chunk[~is_copy]
        if rows.empty:
            return pd.concat(out) if out else F.empty_findings()
        root: dict[str, pd.Series] = {}

        # 2. business_id
        business_ok = pd.Series(True, index=rows.index)
        if BUSINESS_ID in self.present:
            business_ok = rows[BUSINESS_ID] == self.contract.business_id
            if (~business_ok).any():
                bad = rows[~business_ok]
                f = F.build(self.dataset, self.contract.rule("GEN_BUSINESS_ID"), bad, column=BUSINESS_ID,
                            observed=bad[BUSINESS_ID], expected=self.contract.business_id,
                            description="record belongs to a different business")
                out.append(f)
                root[BUSINESS_ID] = pd.Series(f["finding_id"].to_numpy(), index=bad.index)

        # 3. key
        key_missing = pd.Series(False, index=rows.index)
        if key_cols:
            key_missing = pd.concat([rows[c].str.strip() == "" for c in key_cols], axis=1).any(axis=1)
            if key_missing.any():
                bad = rows[key_missing]
                out.append(F.build(self.dataset, self.contract.rule("GEN_KEY_MISSING"), bad,
                                   observed=bad[key_cols].astype(str).agg("|".join, axis=1),
                                   description="part of the record key is empty: " + ", ".join(key_cols)))

        # 4. cells
        parsed = {}
        for spec in self.table.columns:
            if spec.name not in self.present:
                continue
            raw = rows[spec.name]
            p = self._parse(spec, raw)
            parsed[spec.name] = p
            out.append(self._cell_findings(spec, raw, p, rows, root))

        # 5. relationships
        id_status = {s.name: parsed[s.name].status for s in self.table.columns
                     if s.name in parsed and s.kind is Kind.ID}
        rel, links = check_relationships(self.dataset, self.table, self.contract, rows, id_status,
                                         self.indexes, root, self.stats)
        out.append(rel)

        # 6. cross-dataset row rules
        if "SAL_PRICE_VS_LIST" in self.rule_ids and "unit_price" in parsed and "products" in self.indexes:
            f, bad = price_vs_list(self.dataset, self.contract, rows, parsed["unit_price"], links, self.indexes,
                                   root, self.stats)
            out.append(f)
            if len(f):
                registered = pd.Series(f["finding_id"].to_numpy(), index=rows.index[bad])
                root["unit_price"] = root.get("unit_price", pd.Series(dtype=object)).combine_first(registered)
        if self.rule_ids & {"RET_AFTER_SALE", "RET_REFUND_MATCHES_SALE"} and "sales" in self.indexes:
            out.append(return_row_checks(self.dataset, self.contract, rows, parsed, links, self.indexes,
                                         root, self.stats))

        # 7. record rules
        out.append(self._record_rules(rows, parsed, root))
        chunk_findings = pd.concat([f for f in out if f is not None and len(f)]) if any(
            f is not None and len(f) for f in out) else F.empty_findings()

        # 8. collect for end-of-table rules and the parent index
        self._collect_end(rows, parsed, links, business_ok, key_missing, root)
        if self.parent is not None:
            self._add_to_parent(rows, parsed, business_ok & ~key_missing, chunk_findings)
        return chunk_findings

    # ---------- parsing and cell rules ----------

    def _parse(self, spec, raw):
        evidence = self.stats.date_order_evidence[spec.name] if spec.kind is Kind.DATE else None
        return parse_column(raw, spec, self.contract, evidence=evidence)

    def _observed(self, spec, values):
        return values if spec.log_values else F.HIDDEN

    def _cell_findings(self, spec, raw, p, rows, root) -> pd.DataFrame:
        rule = self.contract.rule
        frames = []
        status = p.status

        def emit(rule_id, mask, **kw):
            if mask.any():
                sel = rows[mask]
                kw.setdefault("observed", self._observed(spec, raw[mask]))
                frames.append(F.build(self.dataset, rule(rule_id), sel, column=spec.name, **kw))
                return frames[-1]
            return None

        empty = status == EMPTY
        if spec.required and spec.name not in self.table.key:
            high = spec.kind in HIGH_WHEN_MISSING or spec.name in self.fk_columns
            emit("GEN_MISSING_REQUIRED", empty, observed="", severity=Severity.HIGH if high else Severity.MEDIUM,
                 description=f"required value '{spec.name}' is empty")
        if spec.kind is Kind.ID and spec.id_pattern:
            emit("GEN_ID_FORMAT", status == INVALID, expected=f"full match of {spec.id_pattern}",
                 description="identifier does not match its declared format")
        elif spec.kind is Kind.DATE:
            emit("GEN_DATE_NONSTANDARD", status == NONSTANDARD, expected=p.expected,
                 description="readable date not in YYYY-MM-DD form")
            emit("GEN_DATE_AMBIGUOUS", status == AMBIGUOUS,
                 description="valid both day-first and month-first with different results; not resolved")
            emit("GEN_DATE_INVALID", status == INVALID, description="not a recognisable or possible date")
            if spec.date_window is not None:
                start, end = self.window
                value = p.value
                outside = p.readable() & ((value > end) if spec.date_window is DateWindow.NOT_AFTER_END
                                          else ((value < start) | (value > end)))
                window_text = (f"on or before {end.date()}" if spec.date_window is DateWindow.NOT_AFTER_END
                               else f"{start.date()} to {end.date()}")
                emit("GEN_DATE_OUTSIDE_WINDOW", outside, expected=window_text,
                     description="date outside the business data window")
                if (status == AMBIGUOUS).any():
                    self.stats.not_checkable[("GEN_DATE_OUTSIDE_WINDOW", "ambiguous date")] += int((status == AMBIGUOUS).sum())
        elif spec.kind in NUMERIC_KINDS:
            emit("GEN_NUMBER_NONSTANDARD", status == NONSTANDARD, expected=p.expected,
                 description="number stored as text; convertible")
            emit("GEN_NUMBER_INVALID", status == INVALID,
                 description="not a whole number" if spec.kind is Kind.INTEGER else "not a number")
            readable = p.readable()
            below = readable & (p.value < spec.min_value) if spec.min_value is not None else pd.Series(False, index=raw.index)
            above = readable & (p.value > spec.max_value) if spec.max_value is not None else pd.Series(False, index=raw.index)
            limits = " to ".join(str(v) for v in (spec.min_value, spec.max_value) if v is not None)
            limit_text = (f"between {spec.min_value} and {spec.max_value}" if spec.min_value is not None
                          and spec.max_value is not None else
                          f">= {spec.min_value}" if spec.min_value is not None else f"<= {spec.max_value}")
            f = emit("GEN_RANGE", below | above, expected=limit_text,
                     description=f"outside the allowed range ({limits})")
            if f is not None:
                root[spec.name] = pd.Series(f["finding_id"].to_numpy(), index=rows.index[below | above])
        elif spec.kind is Kind.BOOLEAN:
            emit("GEN_BOOLEAN_INVALID", status == INVALID, expected="true or false",
                 description="not true or false")
        elif spec.kind is Kind.CATEGORY:
            emit("GEN_CATEGORY_VARIANT", status == NONSTANDARD, expected=p.expected,
                 description="non-standard spelling or approved alias")
            emit("GEN_CATEGORY_UNKNOWN", status == INVALID,
                 description=f"not in vocabulary '{spec.vocabulary}' or its approved aliases")
        return pd.concat(frames) if frames else F.empty_findings()

    # ---------- record rules ----------

    def _cause(self, root, index, columns):
        cause = pd.Series(None, index=index, dtype=object)
        for c in columns:
            if c in root:
                cause = cause.where(cause.notna(), root[c].reindex(index))
        return cause

    def _rule_ready(self, rule_id, needed, parsed):
        if rule_id not in self.rule_ids:
            return False
        missing = [c for c in needed if c not in parsed]
        if missing:
            self.stats.not_checkable[(rule_id, "column missing from file")] += 1
            return False
        return True

    def _emit_rule(self, rule_id, mask, rows, root, columns, **kw):
        if not mask.any():
            return F.empty_findings()
        sel = rows[mask]
        return F.build(self.dataset, self.contract.rule(rule_id), sel,
                       root_cause=self._cause(root, sel.index, columns), **kw)

    def _not_checkable(self, rule_id, checkable, reason="value unreadable, empty or ambiguous"):
        n = int((~checkable).sum())
        if n:
            self.stats.not_checkable[(rule_id, reason)] += n

    def _record_rules(self, rows, parsed, root) -> pd.DataFrame:
        out = []
        tol = self.contract.thresholds["money_tolerance"]

        def values(*cols):
            ok = pd.concat([parsed[c].readable() for c in cols], axis=1).all(axis=1)
            return ok, [parsed[c].value for c in cols]

        def observed(cols, mask):
            return rows.loc[mask, list(cols)].astype(str).apply(
                lambda r: ", ".join(f"{c}={r[c]}" for c in cols), axis=1)

        cols = ("unit_cost", "list_price")
        if self._rule_ready("PRD_COST_BELOW_PRICE", cols, parsed):
            ok, (cost, price) = values(*cols)
            self._not_checkable("PRD_COST_BELOW_PRICE", ok)
            bad = ok & (cost >= price)
            out.append(self._emit_rule("PRD_COST_BELOW_PRICE", bad, rows, root, cols,
                                       observed=observed(cols, bad), expected="unit_cost < list_price",
                                       description="unit_cost is not below list_price"))

        cols = ("category", "subcategory")
        if self._rule_ready("PRD_SUBCATEGORY_IN_CATEGORY", cols, parsed):
            mapping = self.contract.extra.get("subcategories_by_category", {})
            cat, sub = parsed["category"].value, parsed["subcategory"].value
            ok = cat.notna() & sub.notna()
            self._not_checkable("PRD_SUBCATEGORY_IN_CATEGORY", ok)
            allowed = pd.Series([s in mapping.get(c, ()) if isinstance(c, str) and isinstance(s, str) else True
                                 for c, s in zip(cat, sub)], index=rows.index)
            bad = ok & ~allowed
            out.append(self._emit_rule("PRD_SUBCATEGORY_IN_CATEGORY", bad, rows, root, cols,
                                       observed=observed(cols, bad),
                                       description="subcategory belongs to a different category"))

        cols = ("quantity", "unit_price", "discount_amount", "net_amount")
        if self._rule_ready("SAL_LINE_ARITHMETIC", cols, parsed):
            ok, (q, p, d, n) = values(*cols)
            self._not_checkable("SAL_LINE_ARITHMETIC", ok)
            expected_net = q * p - d
            bad = ok & ((expected_net - n).abs() > tol + 1e-9)
            out.append(self._emit_rule("SAL_LINE_ARITHMETIC", bad, rows, root, cols,
                                       observed=observed(cols, bad),
                                       expected="net_amount = " + F.text(expected_net[bad]),
                                       description="quantity x unit_price - discount_amount does not equal net_amount"))

        cols = ("opening_stock", "units_received", "units_returned", "units_sold", "closing_stock")
        if self._rule_ready("INV_BALANCE", cols, parsed):
            ok, (o, r_, ret, s, c) = values(*cols)
            self._not_checkable("INV_BALANCE", ok)
            expected = o + r_ + ret - s
            bad = ok & (expected != c)
            out.append(self._emit_rule("INV_BALANCE", bad, rows, root, cols, observed=observed(cols, bad),
                                       expected="closing_stock = " + F.whole(expected[bad]),
                                       description="opening + received + returned - sold does not equal closing"))

        cols = ("closing_stock", "is_stockout")
        if self._rule_ready("INV_STOCKOUT_FLAG", cols, parsed):
            ok = parsed["closing_stock"].readable() & parsed["is_stockout"].readable()
            self._not_checkable("INV_STOCKOUT_FLAG", ok)
            flag = parsed["is_stockout"].value.fillna(False).astype(bool)
            bad = ok & (flag != (parsed["closing_stock"].value == 0))
            out.append(self._emit_rule("INV_STOCKOUT_FLAG", bad, rows, root, cols, observed=observed(cols, bad),
                                       expected="is_stockout = " + F.text(parsed["closing_stock"].value[bad] == 0, "{}"),
                                       description="is_stockout does not match closing_stock"))

        cols = ("impressions", "clicks")
        if self._rule_ready("MKT_CLICKS_LE_IMPRESSIONS", cols, parsed):
            ok, (imp, clk) = values(*cols)
            self._not_checkable("MKT_CLICKS_LE_IMPRESSIONS", ok)
            bad = ok & (clk > imp)
            out.append(self._emit_rule("MKT_CLICKS_LE_IMPRESSIONS", bad, rows, root, cols,
                                       observed=observed(cols, bad), expected="clicks <= impressions",
                                       description="more clicks than impressions"))

        cols = ("channel", "campaign")
        if self._rule_ready("MKT_CHANNEL_MATCHES_CAMPAIGN", cols, parsed):
            channel = parsed["channel"].value
            campaign = rows["campaign"]
            ok = channel.notna() & (campaign.str.strip() != "")
            self._not_checkable("MKT_CHANNEL_MATCHES_CAMPAIGN", ok)
            match = pd.Series([isinstance(ch, str) and cp.startswith(ch + "_") for ch, cp in zip(channel, campaign)],
                              index=rows.index)
            bad = ok & ~match
            out.append(self._emit_rule("MKT_CHANNEL_MATCHES_CAMPAIGN", bad, rows, root, cols,
                                       observed=observed(cols, bad),
                                       expected="campaign starting with " + channel[bad].astype(str) + "_",
                                       description="campaign name does not start with the channel"))
        out = [f for f in out if len(f)]
        return pd.concat(out) if out else F.empty_findings()

    # ---------- collection for end-of-table rules ----------

    def _collect_end(self, rows, parsed, links, business_ok, key_missing, root):
        base = business_ok & ~key_missing
        if "SAL_ORDER_SAME_DATE" in self.rule_ids and {"order_id", "order_date"} <= set(parsed):
            readable = parsed["order_date"].readable()
            has_order = parsed["order_id"].status.ne(EMPTY)
            self._not_checkable("SAL_ORDER_SAME_DATE", ~(base & has_order) | readable)
            use = base & has_order & readable
            self._collect["orders"].append(pd.DataFrame({
                "order": rows.loc[use, "order_id"], "day": _days(parsed["order_date"].value[use]).astype("float32"),
                "source_row": rows.loc[use, SOURCE_ROW]}))
        if "INV_CARRY_FORWARD" in self.rule_ids and {"snapshot_date", "product_id", "opening_stock",
                                                     "closing_stock"} <= set(parsed):
            product_ok = links.get("product_id", pd.Series(np.nan, index=rows.index)).notna()
            use = (base & product_ok & parsed["snapshot_date"].readable()
                   & parsed["opening_stock"].readable() & parsed["closing_stock"].readable())
            self._not_checkable("INV_CARRY_FORWARD", use | ~base, "date, product or stock unusable")
            self._collect["inventory"].append(pd.DataFrame({
                "product": rows.loc[use, "product_id"], "day": _days(parsed["snapshot_date"].value[use]),
                "opening": parsed["opening_stock"].value[use], "closing": parsed["closing_stock"].value[use],
                "source_row": rows.loc[use, SOURCE_ROW],
                "root_opening": root.get("opening_stock", pd.Series(dtype=object)).reindex(rows.index[use]),
                "root_closing": root.get("closing_stock", pd.Series(dtype=object)).reindex(rows.index[use])}))
        if "EXP_AMOUNT_TYPICAL" in self.rule_ids and {"category", "amount"} <= set(parsed):
            amount = parsed["amount"]
            use = base & parsed["category"].value.notna() & amount.readable() & (amount.value > 0)
            self._collect["expenses"].append(pd.DataFrame({
                "category": parsed["category"].value[use], "amount": amount.value[use],
                "source_row": rows.loc[use, SOURCE_ROW], "record_key": rows.loc[use, "record_key"],
                BUSINESS_ID: rows.loc[use, BUSINESS_ID], "raw": rows.loc[use, "amount"]}))
        if "RET_TOTAL_QTY_NOT_ABOVE_SALE" in self.rule_ids and {"return_date", "quantity"} <= set(parsed):
            sale_keys = links.get("sale_id", pd.Series(np.nan, index=rows.index))
            use = base & sale_keys.notna()
            self._collect["returns"].append(pd.DataFrame({
                "sale_key": sale_keys[use], "day": _days(parsed["return_date"].value[use]),
                "qty": parsed["quantity"].value[use], "source_row": rows.loc[use, SOURCE_ROW],
                "record_key": rows.loc[use, "record_key"], BUSINESS_ID: rows.loc[use, BUSINESS_ID],
                "raw_qty": rows.loc[use, "quantity"]}))

    def _add_to_parent(self, rows, parsed, usable, chunk_findings):
        keys = composite_key(rows, list(self.table.key_columns))
        usable = usable & keys.notna()
        attrs = pd.DataFrame({"source_row": rows[SOURCE_ROW]})
        for spec in self.table.columns:
            if spec.name not in parsed:
                continue
            p = parsed[spec.name]
            if spec.kind is Kind.DATE:
                attrs[spec.name] = _days(p.value)
            elif spec.kind in NUMERIC_KINDS:
                attrs[spec.name] = p.value
                bad_rows = set(chunk_findings.loc[
                    (chunk_findings["column"] == spec.name)
                    & ~chunk_findings["rule_id"].isin(["GEN_NUMBER_NONSTANDARD"]), "source_row"].dropna().astype(int))
                record_rules = {r.rule_id for r in self.table.rules if spec.name in r.columns}
                bad_rows |= set(chunk_findings.loc[chunk_findings["rule_id"].isin(record_rules),
                                                   "source_row"].dropna().astype(int))
                attrs[f"_issue_{spec.name}"] = rows[SOURCE_ROW].isin(bad_rows) | ~p.readable()
        self.parent.add(keys[usable], attrs[usable])

    # ---------- end of table ----------

    def _fetch(self, source_rows) -> Iterator[pd.DataFrame]:
        """Raw text of the given records (by source_row), with record_key: one pass over the file,
        yielded chunk by chunk, so at most one chunk of fetched records is held at a time."""
        from pipeline.ingestion.raw_reader import iter_raw_chunks
        needed = set(int(r) for r in source_rows)
        if not needed:
            return
        key_cols = [c for c in self.table.key if c in self.present]
        last = max(needed)
        for chunk in iter_raw_chunks(self._raw_path, self._chunk_size):
            hit = chunk[chunk[SOURCE_ROW].isin(needed)]
            if len(hit):
                hit = hit.set_index(SOURCE_ROW, drop=False)
                hit["record_key"] = composite_key(hit, key_cols).str.replace("\x1f", "|", regex=False)
                yield hit
            if int(chunk[SOURCE_ROW].iloc[-1]) >= last:
                return

    def _slices(self, frame: pd.DataFrame) -> Iterator[pd.DataFrame]:
        for start in range(0, len(frame), self._chunk_size):
            yield frame.iloc[start:start + self._chunk_size]

    def finish(self, raw_path, chunk_size: int) -> Iterator[pd.DataFrame]:
        """End-of-table findings as a stream of frames of at most chunk_size findings each.

        The compact per-record data collected while streaming (numbers, dates, short IDs) is
        needed whole for these rules (grouping, sorting, medians); the findings themselves and
        the raw text they quote are produced chunk by chunk.
        """
        self._raw_path, self._chunk_size = raw_path, chunk_size
        if self.keys is not None and self.keys.copies:
            yield from self._duplicates()
        if self._collect["orders"]:
            yield from self._order_dates(pd.concat(self._collect.pop("orders")))
        if self._collect["inventory"]:
            yield from self._carry_forward(pd.concat(self._collect.pop("inventory")))
        if self._collect["expenses"]:
            yield from self._expense_outliers(pd.concat(self._collect.pop("expenses")))
        if self._collect["returns"]:
            totals = return_totals_findings(self.dataset, self.contract, pd.concat(self._collect.pop("returns")),
                                            self.indexes, self.stats, batch_rows=chunk_size)
            yield from totals
        if self.parent is not None:
            self.parent.freeze()
        self.keys = None            # the duplicate tracker is no longer needed; counts are in stats
        self._collect.clear()

    def _duplicates(self) -> Iterator[pd.DataFrame]:
        details = self.keys.resolve(self._raw_path, self._chunk_size)
        exact = details["differing"] == ""
        self.stats.exact_duplicates = int(exact.sum())
        self.stats.conflicting_duplicates = int((~exact).sum())
        if self.keys.fingerprint_collisions:
            self.stats.notes.append(f"{self.keys.fingerprint_collisions} content fingerprint collision(s) "
                                    "resolved by comparing the original values (classified as conflicting)")
        for part in self._slices(details):
            rows = pd.DataFrame({"source_row": part["copy_row"].astype("int64").to_numpy(),
                                 BUSINESS_ID: [k.split("\x1f")[0] for k in part["key"]],
                                 "record_key": ["|".join(k.split("\x1f")[1:]) for k in part["key"]]},
                                index=part.index)
            first = part["first_row"].astype("int64")
            same = part["differing"] == ""
            if same.any():
                r, f = rows[same], first[same]
                yield F.build(self.dataset, self.contract.rule("GEN_DUPLICATE_EXACT"), r,
                              observed=r["record_key"], description="identical to source_row " + f.astype(str),
                              related_dataset=self.dataset, related_source_row=f.astype("Int64"))
            if (~same).any():
                r, f = rows[~same], first[~same]
                yield F.build(self.dataset, self.contract.rule("GEN_DUPLICATE_CONFLICT"), r,
                              observed=r["record_key"],
                              description="same key as source_row " + f.astype(str)
                                          + " but different " + part.loc[~same, "differing"],
                              related_dataset=self.dataset, related_source_row=f.astype("Int64"))

    def _order_dates(self, data: pd.DataFrame) -> Iterator[pd.DataFrame]:
        distinct = data.groupby("order")["day"].transform("nunique")
        bad = data[distinct > 1]
        if bad.empty:
            return
        dates = bad.groupby("order")["day"].agg(
            lambda s: ", ".join(pd.to_datetime(sorted(s.unique()), unit="D").strftime("%Y-%m-%d")))
        sel = bad.set_index("source_row", drop=False)
        rule = self.contract.rule("SAL_ORDER_SAME_DATE")
        for raw in self._fetch(sel.index):
            part = sel.loc[raw.index]
            yield F.build(self.dataset, rule, raw, column="order_date", observed=raw["order_date"],
                          description="lines of this order have different dates: "
                                      + pd.Series(dates.loc[part["order"]].to_numpy(), index=raw.index))

    def _carry_forward(self, data: pd.DataFrame) -> Iterator[pd.DataFrame]:
        data = data.sort_values(["product", "day", "source_row"], kind="stable").reset_index(drop=True)
        same = data["product"].eq(data["product"].shift(1))
        gap = data["day"] - data["day"].shift(1)
        consecutive = same & (gap == 1)
        self.stats.not_checkable[("INV_CARRY_FORWARD", "gap between snapshot dates (pair skipped)")] += \
            int((same & (gap > 1)).sum())
        # Two primary snapshots of one product on the same day (e.g. the date written two ways, so
        # the raw keys differ): the order between them is unknown, so neither pair is compared.
        same_day = same & (gap == 0)
        unclear = same_day | same_day.shift(-1, fill_value=False)        # every snapshot of that day
        skipped = same & (unclear | unclear.shift(1, fill_value=False)) & ~(gap > 1)
        consecutive &= ~skipped
        self.stats.not_checkable[("INV_CARRY_FORWARD", "several snapshots for one product and date")] += \
            int(skipped.sum())
        previous_closing = data["closing"].shift(1)
        bad = consecutive & (data["opening"] != previous_closing)
        if not bad.any():
            return
        sel = pd.DataFrame({
            "source_row": data.loc[bad, "source_row"],
            "expected": F.whole(previous_closing[bad]),
            "related": data["source_row"].shift(1)[bad],
            "cause": data.loc[bad, "root_opening"].where(data.loc[bad, "root_opening"].notna(),
                                                         data["root_closing"].shift(1)[bad]),
        }).set_index("source_row", drop=False)
        rule = self.contract.rule("INV_CARRY_FORWARD")
        for raw in self._fetch(sel.index):
            part = sel.loc[raw.index]
            yield F.build(self.dataset, rule, raw, column="opening_stock", observed=raw["opening_stock"],
                          expected=part["expected"],
                          description="opening_stock differs from the previous day's closing_stock",
                          related_dataset=self.dataset,
                          related_source_row=part["related"].astype("Int64"),
                          root_cause=part["cause"])

    def _expense_outliers(self, data: pd.DataFrame) -> Iterator[pd.DataFrame]:
        t = self.contract.thresholds
        ratio_limit = t["expense_outlier_ratio"]
        minimum = t["expense_outlier_min_observations"]
        excluded = set(t["expense_outlier_excluded_categories"])
        for category, group in data.groupby("category", sort=True):
            if category in excluded:
                self.stats.not_checkable[("EXP_AMOUNT_TYPICAL", f"category '{category}' excluded")] += len(group)
                continue
            if len(group) < minimum:
                self.stats.not_checkable[("EXP_AMOUNT_TYPICAL",
                                          f"category '{category}': insufficient observations (n={len(group)})")] += len(group)
                continue
            median = float(group["amount"].median())
            ratio = group["amount"] / median
            flagged = group[(ratio > ratio_limit) | (ratio < 1 / ratio_limit)]
            for bad in self._slices(flagged):
                yield F.build(
                    self.dataset, self.contract.rule("EXP_AMOUNT_TYPICAL"), bad, column="amount", observed=bad["raw"],
                    expected=f"{median / ratio_limit:.2f} to {median * ratio_limit:.2f}",
                    description=(f"{category} amount is " + F.text(bad["amount"] / median, "{:.1f}")
                                 + f" x the category median {median:.2f} (n={len(group)}); flagged only"))
