"""Post-cleaning validation rules (Stage 2.4): the check catalogue, the gate, the business-specific
validation settings and the pure check functions.

Nothing here reads or writes files. The engine (validate.py) loads the processed, quarantine and
cleaning outputs and applies these functions. Validation never changes data: it reports.

Severities:
    blocking   schema, counts, keys, links and aggregate totals; any failure gives gate FAIL
    warning    record-level rules on cleaned values; failures give PASS_WITH_WARNINGS
    info       recorded for traceability only (an inventory gap explained by quarantined records)

Totals reconciliation (VAL_TOTALS), for every metric:
    processed + quarantined + removed = raw + correction effect
where every term sums the readable values of that column, quarantined and removed records use their
raw values, and the correction effect is the signed difference (corrected value - original value)
of the D1 / D2 / D3 corrections (conversions have no effect: same value, written differently).
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

BLOCKING, WARNING, INFO = "blocking", "warning", "info"
PASS, PASS_WITH_WARNINGS, FAIL = "PASS", "PASS_WITH_WARNINGS", "FAIL"


@dataclass(frozen=True)
class Check:
    check_id: str
    severity: str
    description: str


CHECKS = (
    Check("VAL_SCHEMA", BLOCKING, "Processed and quarantine files have exactly the expected columns and types"),
    Check("VAL_COUNTS", BLOCKING, "Every raw record is processed, quarantined or removed exactly once"),
    Check("VAL_KEY_UNIQUE", BLOCKING, "No duplicate keys in processed tables"),
    Check("VAL_FK", BLOCKING, "Every mandatory link resolves to a processed parent (empty only where approved)"),
    Check("VAL_TOTAL_SALES_UNITS", BLOCKING,
          "Inventory units_sold total = processed + quarantined sales quantity"),
    Check("VAL_TOTAL_RETURN_UNITS", BLOCKING,
          "Inventory units_returned total = processed + quarantined restockable return quantity (V6)"),
    Check("VAL_TOTALS", BLOCKING, "processed + quarantined + removed = raw + correction effect, per metric"),
    Check("VAL_APPROVED_EMPTY", WARNING, "Approved empty value (D5/D6), kept and flagged by cleaning"),
    Check("VAL_LINE_ARITHMETIC", WARNING, "quantity x unit_price - discount_amount = net_amount"),
    Check("VAL_PRICE_VS_LIST", WARNING, "unit_price within the approved ratio of the product's list_price"),
    Check("VAL_ORDER_SAME_DATE", WARNING, "All lines of an order have the same date"),
    Check("VAL_REFUND_MATCHES_SALE", WARNING, "refund = sale net x returned quantity / sold quantity"),
    Check("VAL_RETURN_QTY_NOT_ABOVE_SALE", WARNING, "Total returned quantity does not exceed the quantity sold"),
    Check("VAL_RETURN_AFTER_SALE", WARNING, "Return date is on or after the order date (same day allowed)"),
    Check("VAL_INVENTORY_BALANCE", WARNING, "opening + received + returned - sold = closing"),
    Check("VAL_INVENTORY_CARRY_FORWARD", WARNING, "opening_stock = previous day's closing_stock"),
    Check("VAL_STOCKOUT_FLAG", WARNING, "is_stockout is true exactly when closing_stock is 0"),
    Check("VAL_INVENTORY_VS_SALES_DAY", WARNING,
          "Per product and day, inventory units_sold vs processed sales quantity"),
    Check("VAL_INVENTORY_VS_RETURNS_DAY", WARNING,
          "Per product and day, inventory units_returned vs processed restockable returns (V6)"),
    Check("VAL_COST_BELOW_PRICE", WARNING, "unit_cost is below list_price"),
    Check("VAL_SUBCATEGORY_IN_CATEGORY", WARNING, "subcategory belongs to the product's category"),
    Check("VAL_CLICKS_LE_IMPRESSIONS", WARNING, "clicks do not exceed impressions"),
    Check("VAL_CHANNEL_MATCHES_CAMPAIGN", WARNING, "campaign name starts with the channel"),
    Check("VAL_DATE_WINDOW", WARNING, "Dates fall inside the business data window"),
    Check("VAL_EXPENSE_TYPICAL", WARNING, "Expense amount within the outlier ratio of its category median"),
)
CHECKS_BY_ID = {c.check_id: c for c in CHECKS}
CHECK_ORDER = {c.check_id: i for i, c in enumerate(CHECKS)}

# Inventory gap classes (VAL_INVENTORY_VS_*_DAY)
EXPLAINED, UNEXPLAINED, INVENTORY_LOWER = "explained", "unexplained", "inventory lower"

# Cleaning rules whose value changes are correction effects (VAL_TOTALS)
CORRECTION_EFFECTS = {"CLN_QTY_FROM_ARITHMETIC": "D1", "CLN_PRICE_X100": "D2", "CLN_REFUND_SIGN": "D3"}


@dataclass(frozen=True)
class InventoryLinks:
    """How inventory relates to sales and returns (follows the data generator's inventory logic)."""

    inventory: str = "inventory"
    date: str = "snapshot_date"
    product: str = "product_id"
    units_sold: str = "units_sold"
    units_returned: str = "units_returned"
    sales: str = "sales"
    sale_key: str = "sale_id"
    sale_date: str = "order_date"
    sale_product: str = "product_id"
    sale_quantity: str = "quantity"
    returns: str = "returns"
    return_link: str = "sale_id"
    return_date: str = "return_date"
    return_quantity: str = "quantity"
    return_reason: str = "reason"


@dataclass(frozen=True)
class ValidationSettings:
    """Business-specific validation settings (kept here so the data contract stays at 1.2.0)."""

    non_restockable_reasons: tuple[str, ...]          # V6: these returns never go back into stock
    inventory: InventoryLinks
    totals: tuple[tuple[str, str], ...]               # (table, column) metrics for VAL_TOTALS


SETTINGS = {
    "fashion_retail": ValidationSettings(
        non_restockable_reasons=("defective",),
        inventory=InventoryLinks(),
        totals=(("sales", "quantity"), ("sales", "unit_price"), ("sales", "discount_amount"),
                ("sales", "net_amount"), ("returns", "quantity"), ("returns", "refund_amount"),
                ("expenses", "amount"), ("marketing", "spend")),
    ),
}


def gate(failed_by_severity: dict) -> str:
    if failed_by_severity.get(BLOCKING, 0):
        return FAIL
    if failed_by_severity.get(WARNING, 0):
        return PASS_WITH_WARNINGS
    return PASS


# ---------- pure check functions (inputs: typed Series; outputs: boolean "bad" masks) ----------

def _f(series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("float64")


def line_arithmetic_bad(quantity, unit_price, discount, net, tolerance):
    q, p, d, n = (_f(x) for x in (quantity, unit_price, discount, net))
    known = q.notna() & p.notna() & d.notna() & n.notna()
    return known & ((q * p - d - n).abs() > tolerance + 1e-9), known


def price_ratio_bad(unit_price, list_price, low, high):
    p, lp = _f(unit_price), _f(list_price)
    known = p.notna() & lp.notna() & (lp > 0)
    ratio = p / lp.where(known)
    return known & ((ratio < low) | (ratio > high)), known


def expected_refund(sale_net, returned, sold):
    net, r, s = _f(sale_net), _f(returned), _f(sold)
    known = net.notna() & r.notna() & s.notna() & (s > 0)
    return (net * r / s.where(known)).round(2), known


def refund_bad(refund, sale_net, returned, sold, tolerance):
    expected, known = expected_refund(sale_net, returned, sold)
    refund = _f(refund)
    known &= refund.notna()
    return known & ((refund - expected).abs() > tolerance + 1e-9), known, expected


def return_before_sale(return_date, order_date):
    known = return_date.notna() & order_date.notna()
    return known & (return_date < order_date), known


def inventory_balance_bad(opening, received, returned, sold, closing):
    o, rc, rt, s, c = (_f(x) for x in (opening, received, returned, sold, closing))
    known = o.notna() & rc.notna() & rt.notna() & s.notna() & c.notna()
    return known & (o + rc + rt - s != c), known


def stockout_bad(is_stockout, closing):
    known = is_stockout.notna() & closing.notna()
    flag = is_stockout.astype("boolean").fillna(False).astype(bool)
    return known & (flag != (_f(closing) == 0)), known


def carry_forward(frame, product, date, opening, closing):
    """Mask of rows whose opening differs from the previous consecutive day's closing, the previous
    rows' positions, and the mask of pairs that were compared. Input is any order."""
    data = frame.sort_values([product, date, "source_row"], kind="stable")
    same = data[product].eq(data[product].shift(1))
    gap = (data[date] - data[date].shift(1)).dt.days
    compared = same & (gap == 1) & data[opening].notna() & data[closing].shift(1).notna()
    bad = compared & (_f(data[opening]) != _f(data[closing].shift(1)))
    previous = data["source_row"].shift(1)
    return bad.reindex(frame.index), previous.reindex(frame.index), compared.reindex(frame.index)


def classify_gap(inventory_units: float, processed_units: float, assigned_units: float) -> str | None:
    """None when the figures agree; otherwise the gap class. A positive gap is explained only when the
    quarantined quantity allocated to that day (allocate_quarantined) equals it exactly."""
    if inventory_units == processed_units:
        return None
    if inventory_units < processed_units:
        return INVENTORY_LOWER
    return EXPLAINED if assigned_units == inventory_units - processed_units else UNEXPLAINED


MAX_EXHAUSTIVE = 10        # quarantined records of one product searched exhaustively; above this, greedy


def allocate_quarantined(gaps: dict, records: list) -> dict:
    """How much quarantined quantity can account for each positive gap of ONE product.

    gaps:    {date: positive gap (inventory - processed)}
    records: [(record_id, quantity, possible_dates)], one entry per quarantined record; an ambiguous
             date has two possible dates.

    Each record is placed on at most ONE of its possible dates (never counted twice), and only where
    its quantity fits the room left on that day. The allocation maximises the number of gaps filled
    exactly, then the quantity placed; ties go to the earlier date and the earlier record, so the
    result is deterministic. This only classifies gaps: no record and no date is changed.
    Returns {date: allocated quantity}.
    """
    usable = []
    for record_id, quantity, dates in sorted(records, key=lambda r: str(r[0])):
        if quantity is None or (isinstance(quantity, float) and math.isnan(quantity)) or quantity <= 0:
            continue
        options = sorted(d for d in dates if d in gaps and quantity <= gaps[d])
        if options:
            usable.append((quantity, options))
    if len(usable) > MAX_EXHAUSTIVE:
        return _allocate_greedy(gaps, usable)
    best_key, best = None, {}

    def search(k, room, placed):
        nonlocal best_key, best
        if k == len(usable):
            assigned = {d: gaps[d] - room[d] for d in gaps}
            key = (sum(1 for d in gaps if assigned[d] == gaps[d]), sum(assigned.values()))
            if best_key is None or key > best_key:
                best_key, best = key, assigned
            return
        quantity, options = usable[k]
        for d in options:                          # earlier date first
            if room[d] >= quantity:
                room[d] -= quantity
                search(k + 1, room, placed)
                room[d] += quantity
        search(k + 1, room, placed)                # or not placed on any gap day

    search(0, dict(gaps), None)
    return best


def _allocate_greedy(gaps: dict, usable: list) -> dict:
    room = dict(gaps)
    for quantity, options in sorted(usable, key=lambda u: len(u[1])):    # single-date records first
        for d in options:
            if room[d] >= quantity:
                room[d] -= quantity
                break
    return {d: gaps[d] - room[d] for d in gaps}


def expense_outliers(category, amount, ratio_limit, minimum, excluded):
    """(bad mask, checked mask, median per row) for the category-median outlier rule."""
    frame = pd.DataFrame({"category": category, "amount": _f(amount)})
    bad = pd.Series(False, index=frame.index)
    checked = pd.Series(False, index=frame.index)
    medians = pd.Series(np.nan, index=frame.index)
    usable = frame["category"].notna() & frame["amount"].notna()
    for name, group in frame[usable].groupby("category", sort=True):
        if name in excluded or len(group) < minimum:
            continue
        median = float(group["amount"].median())
        ratio = group["amount"] / median
        checked.loc[group.index] = True
        medians.loc[group.index] = median
        bad.loc[group.index] = (ratio > ratio_limit) | (ratio < 1 / ratio_limit)
    return bad, checked, medians


def totals_identity(raw: float, effect: float, processed: float, quarantined: float, removed: float,
                    exact: bool, tolerance: float) -> tuple[bool, float]:
    """processed + quarantined + removed = raw + effect. Returns (holds, difference lhs - rhs)."""
    lhs = math.fsum([processed, quarantined, removed])
    rhs = math.fsum([raw, effect])
    difference = lhs - rhs
    if exact:
        return difference == 0, difference
    return abs(round(difference, 6)) <= tolerance + 1e-9, difference
