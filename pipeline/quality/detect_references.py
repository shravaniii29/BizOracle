"""Cross-dataset detection: parent indexes, broken relationships and rules that need another table.

Parent index
    Built while a referenced table (e.g. sales) is scanned: one entry per primary record with
    the correct business_id and a complete key. It keeps the key, the source_row, the readable
    value of each typed column (dates as day numbers, numbers as floats, categories as their
    standard value) and, per numeric column, whether that value had a problem. Memory grows
    with the number of parent records (about 10-15 MB for 155,000 sales).

Relationships
    Mandatory link broken -> GEN_ORPHAN (record level, column = the link column).
    Optional link broken  -> GEN_INVALID_REFERENCE (cell level).
    Empty reference       -> no finding here (missing-value rules handle required columns);
                             for a mandatory link it is counted as "not checkable".
    Malformed reference   -> no finding here (GEN_ID_FORMAT already reported it); counted as
                             "not checkable".
    Parent table unusable -> (e.g. its key column is missing) every link is "not checkable".
    Wrong business_id     -> a broken link is secondary to the GEN_BUSINESS_ID finding.

Records whose check could not be made are always counted (summary "not_checkable" or
"postponed"), so they are never mistaken for records that passed.
"""

from typing import Iterator

import numpy as np
import pandas as pd

from pipeline.quality import findings as F
from pipeline.quality.detect_keys import composite_key
from pipeline.quality.parsers import STANDARD


class ParentIndex:
    def __init__(self, name: str):
        self.name = name
        self._parts: list[pd.DataFrame] = []
        self.frame: pd.DataFrame | None = None

    def add(self, keys: pd.Series, attributes: pd.DataFrame) -> None:
        part = attributes.copy()
        part.index = pd.Index(keys.to_numpy(), name="key")
        self._parts.append(part)

    def freeze(self) -> "ParentIndex":
        self.frame = pd.concat(self._parts) if self._parts else pd.DataFrame(index=pd.Index([], name="key"))
        self.frame = self.frame[~self.frame.index.duplicated(keep="first")]
        self._parts = []
        return self

    def contains(self, keys: pd.Series) -> pd.Series:
        return pd.Series(keys.isin(self.frame.index).to_numpy() & keys.notna().to_numpy(), index=keys.index)

    def get(self, keys: pd.Series, column: str) -> pd.Series:
        if column not in self.frame.columns:
            return pd.Series(np.nan, index=keys.index)
        values = self.frame[column].reindex(keys.where(keys.notna(), "\x00missing").to_numpy())
        return pd.Series(values.to_numpy(), index=keys.index)


def _count(stats, key, mask) -> None:
    n = int(mask.sum())
    if stats is not None and n:
        stats.not_checkable[key] += n


def check_relationships(dataset, table, contract, rows, id_status, indexes, root,
                        stats=None) -> tuple[pd.DataFrame, dict]:
    """Return (findings, {link column: Series of parent keys, NaN where the link is unusable})."""
    out, links = [], {}
    for fk in table.foreign_keys:
        rule_id = "GEN_ORPHAN" if fk.mandatory else "GEN_INVALID_REFERENCE"
        if not all(c in rows for c in fk.full_columns):
            continue                                   # DS_MISSING_COLUMN; noted via the missing column
        if fk.references_table not in indexes:
            _count(stats, (rule_id, f"{fk.references_table} could not be indexed (key column missing)"),
                   pd.Series(True, index=rows.index))
            continue
        index = indexes[fk.references_table]
        well_formed = pd.Series(True, index=rows.index)
        empty = pd.Series(False, index=rows.index)
        for col in fk.columns:
            blank = rows[col].str.strip().eq("")
            empty |= blank
            status = id_status.get(col)
            well_formed &= (status == STANDARD) if status is not None else ~blank
        _count(stats, (rule_id, "link value malformed"), ~well_formed & ~empty)
        if fk.mandatory:
            _count(stats, (rule_id, "link value empty"), empty)
        keys = composite_key(rows, list(fk.full_columns))
        found = index.contains(keys)
        broken = well_formed & keys.notna() & ~found
        links[fk.columns[0]] = keys.where(well_formed & found)
        if broken.any():
            rule = contract.rule("GEN_ORPHAN" if fk.mandatory else "GEN_INVALID_REFERENCE")
            column = fk.columns[0]
            bad = rows[broken]
            observed = bad[list(fk.columns)].astype(str).agg("|".join, axis=1)
            out.append(F.build(
                dataset, rule, bad, column=column, observed=observed,
                description=f"no {fk.references_table} record with this {'+'.join(fk.columns)} "
                            f"for the same business_id",
                related_dataset=fk.references_table,
                root_cause=root.get("business_id", pd.Series(dtype=object)).reindex(bad.index)))
    return (pd.concat(out) if out else F.empty_findings()), links


def price_vs_list(dataset, contract, rows, unit_price, links, indexes, root, stats=None) -> pd.DataFrame:
    """SAL_PRICE_VS_LIST: unit_price outside the approved ratio of the product's list price.

    Not checkable: no usable product link, unreadable unit_price, or no usable list_price.
    Postponed to post-cleaning validation: the product's list_price itself has a finding, so a
    ratio outside the range would blame the sale for the product's error.
    """
    rule = contract.rule("SAL_PRICE_VS_LIST")
    low, high = contract.thresholds["unit_price_to_list_price_range"]
    product_keys = links.get("product_id")
    if product_keys is None:
        _count(stats, (rule.rule_id, "product link not available"), pd.Series(True, index=rows.index))
        return F.empty_findings(), pd.Series(False, index=rows.index)
    products = indexes["products"]
    list_price = products.get(product_keys, "list_price")
    product_row = products.get(product_keys, "source_row")
    linked = product_keys.notna()
    price_issue = products.get(product_keys, "_issue_list_price").fillna(False).astype(bool) & linked
    _count(stats, (rule.rule_id, "product link unusable"), ~linked)
    _count(stats, (rule.rule_id, "unit_price unreadable"), linked & ~unit_price.readable())
    usable_list = list_price.notna() & (list_price > 0)
    _count(stats, (rule.rule_id, "product list_price unreadable or not positive"),
           linked & unit_price.readable() & ~usable_list & ~price_issue)
    postponed = linked & unit_price.readable() & price_issue
    if stats is not None and postponed.any():
        stats.postponed[rule.rule_id] += int(postponed.sum())
    checkable = linked & unit_price.readable() & usable_list & ~price_issue
    ratio = unit_price.value / list_price
    bad = checkable & ((ratio < low) | (ratio > high))
    if not bad.any():
        return F.empty_findings(), bad
    sel = rows[bad]
    expected = F.text(list_price[bad] * low) + " to " + F.text(list_price[bad] * high)
    return F.build(dataset, rule, sel, column="unit_price", observed=sel["unit_price"], expected=expected,
                   description="unit_price is " + F.text(ratio[bad]) + " x the product list_price",
                   related_dataset="products", related_source_row=product_row[bad].astype("Int64"),
                   root_cause=root.get("unit_price", pd.Series(dtype=object)).reindex(sel.index)), bad


SALE_VALUE_COLUMNS = ("quantity", "unit_price", "discount_amount", "net_amount")


def sale_has_value_issue(sales_index, sale_keys) -> pd.Series:
    flags = [sales_index.get(sale_keys, f"_issue_{c}").fillna(False).astype(bool) for c in SALE_VALUE_COLUMNS]
    return pd.concat(flags, axis=1).any(axis=1) if flags else pd.Series(False, index=sale_keys.index)


def return_row_checks(dataset, contract, rows, parsed, links, indexes, root, stats) -> pd.DataFrame:
    """RET_AFTER_SALE and RET_REFUND_MATCHES_SALE for returns whose sale exists."""
    out = []
    sale_keys = links.get("sale_id")
    if sale_keys is None:
        return F.empty_findings()
    sales = indexes["sales"]
    linked = sale_keys.notna()
    tolerance = contract.thresholds["money_tolerance"]

    if "RET_AFTER_SALE" in {r.rule_id for r in contract.table(dataset).rules} and "return_date" in parsed:
        rule = contract.rule("RET_AFTER_SALE")
        order_day = sales.get(sale_keys, "order_date")
        return_day = _days(parsed["return_date"].value)
        checkable = linked & order_day.notna() & return_day.notna()
        stats.not_checkable[(rule.rule_id, "date unreadable or ambiguous")] += int((linked & ~checkable).sum())
        bad = checkable & (return_day < order_day)
        if bad.any():
            sel = rows[bad]
            order_text = pd.to_datetime(order_day[bad], unit="D").dt.strftime("%Y-%m-%d")
            out.append(F.build(dataset, rule, sel, column="return_date", observed=sel["return_date"],
                               expected="on or after " + order_text,
                               description="return_date is before the sale's order_date " + order_text,
                               related_dataset="sales",
                               related_source_row=sales.get(sale_keys, "source_row")[bad].astype("Int64")))

    if "RET_REFUND_MATCHES_SALE" in {r.rule_id for r in contract.table(dataset).rules} \
            and {"refund_amount", "quantity"} <= set(parsed):
        rule = contract.rule("RET_REFUND_MATCHES_SALE")
        sold = sales.get(sale_keys, "quantity")
        net = sales.get(sale_keys, "net_amount")
        refund, returned = parsed["refund_amount"], parsed["quantity"]
        own_ok = refund.readable() & returned.readable()
        sale_issue = sale_has_value_issue(sales, sale_keys) | sold.isna() | net.isna() | (sold == 0)
        postponed = linked & own_ok & sale_issue
        stats.postponed[rule.rule_id] += int(postponed.sum())
        stats.not_checkable[(rule.rule_id, "refund or quantity unreadable")] += int((linked & ~own_ok).sum())
        checkable = linked & own_ok & ~sale_issue
        expected = (net * returned.value / sold).round(2)
        bad = checkable & ((refund.value - expected).abs() > tolerance + 1e-9)
        if bad.any():
            sel = rows[bad]
            cause = root.get("refund_amount", pd.Series(dtype=object)).reindex(sel.index)
            cause = cause.where(cause.notna(), root.get("quantity", pd.Series(dtype=object)).reindex(sel.index))
            out.append(F.build(dataset, rule, sel, column="refund_amount", observed=sel["refund_amount"],
                               expected=F.text(expected[bad]),
                               description="refund differs from sale net_amount x returned / sold quantity",
                               related_dataset="sales",
                               related_source_row=sales.get(sale_keys, "source_row")[bad].astype("Int64"),
                               root_cause=cause))
    return pd.concat(out) if out else F.empty_findings()


def return_totals_findings(dataset, contract, collected: pd.DataFrame, indexes, stats,
                           batch_rows: int = 50_000) -> Iterator[pd.DataFrame]:
    """RET_TOTAL_QTY_NOT_ABOVE_SALE: running total of returns per sale, in (return_date, source_row) order.

    Yields the findings in frames of at most batch_rows.
    """
    rule = contract.rule("RET_TOTAL_QTY_NOT_ABOVE_SALE")
    if collected.empty:
        return
    sales = indexes["sales"]
    groups = collected.groupby("sale_key", sort=True)
    unreadable = groups["day"].transform(lambda s: s.isna().any()) | groups["qty"].transform(lambda s: s.isna().any())
    stats.not_checkable[(rule.rule_id, "a return of the sale has an unreadable date or quantity")] += \
        int(collected.loc[unreadable, "sale_key"].nunique())
    usable = collected[~unreadable].copy()
    if usable.empty:
        return
    keys = usable["sale_key"]
    usable["sold"] = sales.get(keys, "quantity").to_numpy()
    issue = (sale_has_value_issue(sales, keys) | usable["sold"].isna()).to_numpy()
    stats.postponed[rule.rule_id] += int(usable.loc[issue, "sale_key"].nunique())
    usable = usable[~issue].sort_values(["sale_key", "day", "source_row"], kind="stable")
    usable["running"] = usable.groupby("sale_key")["qty"].cumsum()
    flagged = usable[usable["running"] > usable["sold"]]
    for start in range(0, len(flagged), batch_rows):
        bad = flagged.iloc[start:start + batch_rows]
        sale_rows = sales.get(bad["sale_key"], "source_row").astype("Int64")
        yield F.build(dataset, rule, bad, column="quantity", observed=bad["raw_qty"],
                      expected="total returned <= " + F.whole(bad["sold"]),
                      description="returns of this sale add up to " + F.whole(bad["running"])
                                  + " units, more than the " + F.whole(bad["sold"]) + " sold",
                      related_dataset="sales", related_source_row=sale_rows)


def _days(dates: pd.Series) -> pd.Series:
    """Datetimes to whole day numbers (float, NaN for missing)."""
    return pd.Series(np.where(dates.notna(), dates.values.astype("datetime64[D]").astype("int64"), np.nan),
                     index=dates.index, dtype="float64")
