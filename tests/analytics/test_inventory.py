"""Inventory KPIs (catalogue §7, C-9, C-10): hand-worked figures, as-of rules, filters, individual vs aggregate days
of cover, shortage reasons kept when they overlap, ordering and caps, properties on generated data, and the
full-size run on the real data (candidate values printed for review, not asserted)."""

import json
from datetime import date, timedelta

import pytest

from analytics import periods as P
from analytics.catalogue import REGISTRY, InvalidRequestError, compute
from analytics.report import build_report
from core.paths import PROJECT_ROOT
from pipeline.quality import clean_log as L
from tests.analytics.conftest import B, product, write_dataset

INVENTORY_KPIS = ("stockout_days", "stockout_rate", "below_reorder", "days_of_cover", "shortage_list",
                  "inventory_value")


def _inv_row(day, pid, closing, sold, reorder):
    return {"snapshot_date": day.isoformat(), "product_id": pid, "opening_stock": closing, "units_received": 0,
            "units_returned": 0, "units_sold": sold, "closing_stock": closing, "reorder_point": reorder,
            "is_stockout": closing == 0}


def inventory_tables(stockout_dates=(date(2026, 2, 21), date(2026, 2, 22))):
    """2026-01-01 to 2026-02-28, three products.
    P0001 (Dresses, cost 100): sells 2 a day, closing 10, reorder 5; closing 0 on the stockout dates.
    P0002 (Tops, cost 50): no demand, closing 3, reorder 5 (below reorder; cover undefined).
    P0003 (Dresses, cost 200): sells 1 a day, closing 20, reorder 6; closing 6 on 2026-02-28 (at the reorder point,
    and cover 6 days)."""
    rows, day = [], date(2026, 1, 1)
    while day <= date(2026, 2, 28):
        rows.append(_inv_row(day, "P0001", 0 if day in stockout_dates else 10, 2, 5))
        rows.append(_inv_row(day, "P0002", 3, 0, 5))
        rows.append(_inv_row(day, "P0003", 6 if day == date(2026, 2, 28) else 20, 1, 6))
        day += timedelta(days=1)
    return {"products": [product("P0001", "Dresses", "Midi Dress", cost=100.0),
                         product("P0002", "Tops", "T-Shirt", cost=50.0),
                         product("P0003", "Dresses", "Maxi Dress", cost=200.0)],
            "inventory": rows}


@pytest.fixture
def inv(tmp_path):
    from analytics.data import load_dataset
    return load_dataset(B, write_dataset(tmp_path / "data", inventory_tables()), L.PickleTableFormat())


def day(ds, text):
    return P.day(text, ds.window)


# ---------- stockouts ----------

def test_stockout_days_and_rate(inv):
    feb, jan = P.month("2026-02", inv.window), P.month("2026-01", inv.window)
    assert compute(inv, "stockout_days", feb).value == 2
    rate = compute(inv, "stockout_rate", feb)
    assert rate.value == pytest.approx(2 / 84) and rate.counts == {"product_days": 84, "products": 3, "stockout_days": 2}
    assert compute(inv, "stockout_days", jan).value == 0
    assert compute(inv, "stockout_days", feb, {"category": "Tops"}).value == 0
    assert compute(inv, "stockout_rate", feb, {"product_id": "P0001"}).value == pytest.approx(2 / 28)
    june = compute(inv, "stockout_rate", P.month("2026-06", inv.window))           # no inventory rows
    assert (june.value, june.status, june.reason) == (None, "undefined", "no_product_days")


# ---------- below reorder ----------

def test_below_reorder_includes_the_reorder_point_and_orders_by_shortfall(inv):
    r = compute(inv, "below_reorder", day(inv, "2026-02-28"))
    assert [(row["member"], row["value"], row["reorder_point"], row["shortfall"]) for row in r.rows] == \
        [("P0002", 3, 5, 2), ("P0003", 6, 6, 0)]                    # 6 <= 6 counts (at the reorder point)
    assert r.members_total == 2 and r.counts["below_reorder"] == 2
    earlier = compute(inv, "below_reorder", day(inv, "2026-02-27"))   # P0003 closing 20 > 6
    assert [row["member"] for row in earlier.rows] == ["P0002"]
    capped = compute(inv, "below_reorder", day(inv, "2026-02-28"), top_n=1)
    assert len(capped.rows) == 1 and capped.members_total == 2


# ---------- days of cover: individual vs aggregate (C-10) ----------

def test_days_of_cover_individual_and_aggregate(inv):
    as_of = day(inv, "2026-02-28")
    business = compute(inv, "days_of_cover", as_of)                  # (10 + 3 + 6) / ((56 + 0 + 28) / 28)
    assert business.value == pytest.approx(19 / 3) and business.details["cover_type"] == "aggregate"
    assert business.details["demand_window"] == {"start": "2026-02-01", "end": "2026-02-28"}
    dresses = compute(inv, "days_of_cover", as_of, {"category": "Dresses"})
    assert dresses.value == pytest.approx(16 / 3) and dresses.details["cover_type"] == "aggregate"
    one = compute(inv, "days_of_cover", as_of, {"product_id": "P0001"})
    assert one.value == 5.0 and one.details["cover_type"] == "product"
    none = compute(inv, "days_of_cover", as_of, {"product_id": "P0002"})
    assert (none.value, none.status, none.reason) == (None, "undefined", "no_recent_demand")


def test_days_of_cover_needs_28_days_of_history(inv):
    with pytest.raises(InvalidRequestError, match="on or after 2026-01-28"):
        compute(inv, "days_of_cover", day(inv, "2026-01-27"))
    first = compute(inv, "days_of_cover", day(inv, "2026-01-28"))
    assert first.details["demand_window"] == {"start": "2026-01-01", "end": "2026-01-28"}


def test_as_of_kpis_need_a_single_day(inv):
    for kpi_id in ("below_reorder", "days_of_cover", "shortage_list", "inventory_value"):
        with pytest.raises(InvalidRequestError, match="single-day period"):
            compute(inv, kpi_id, P.month("2026-02", inv.window))


# ---------- shortage list: every applicable reason kept ----------

def test_shortage_list_keeps_every_reason_and_orders_by_cover(inv):
    r = compute(inv, "shortage_list", day(inv, "2026-02-28"))
    assert [(row["member"], row["value"], row["reasons"]) for row in r.rows] == [
        ("P0001", 5.0, ["days_of_cover_below_7", "stockout_last_7_days"]),   # stockout on 02-22 is in 02-22..02-28
        ("P0003", 6.0, ["below_reorder", "days_of_cover_below_7"]),
        ("P0002", None, ["below_reorder"]),                                   # cover undefined: listed last
    ]
    assert r.members_total == 3 and r.details["cover_type"] == "product"
    assert (r.counts["reason_below_reorder"], r.counts["reason_days_of_cover_below_7"],
            r.counts["reason_stockout_last_7_days"]) == (2, 2, 1)
    assert len(compute(inv, "shortage_list", day(inv, "2026-02-28"), top_n=2).rows) == 2


def test_stockout_window_is_the_7_days_ending_on_as_of(tmp_path):
    from analytics.data import load_dataset
    tables = inventory_tables(stockout_dates=(date(2026, 2, 21),))       # one day before the window
    ds = load_dataset(B, write_dataset(tmp_path / "data", tables), L.PickleTableFormat())
    rows = {row["member"]: row["reasons"] for row in compute(ds, "shortage_list", day(ds, "2026-02-28")).rows}
    assert rows["P0001"] == ["days_of_cover_below_7"]


def test_inventory_value(inv):
    r = compute(inv, "inventory_value", day(inv, "2026-02-28"))
    assert r.value == 2350.0 and r.counts == {"products_on_as_of": 3, "units_in_stock": 19}  # 1000 + 150 + 1200
    assert any("current unit cost" in label for label in r.labels)
    assert compute(inv, "inventory_value", day(inv, "2026-02-28"), {"category": "Dresses"}).value == 2200.0


# ---------- filters and registry ----------

@pytest.mark.parametrize("kpi_id", INVENTORY_KPIS)
def test_every_inventory_kpi_takes_category_and_product_only(inv, kpi_id):
    period = P.month("2026-02", inv.window) if kpi_id.startswith("stockout") else day(inv, "2026-02-28")
    for filters in ({"category": "Dresses"}, {"product_id": "P0003"}):
        compute(inv, kpi_id, period, filters)
    for filters, fragment in (({"channel": "online"}, "does not accept"), ({"category": "dresses"}, "invalid value"),
                              ({"product_id": "P9999"}, "invalid value")):
        with pytest.raises(InvalidRequestError, match=fragment):
            compute(inv, kpi_id, period, filters)


def _catalogue_section(number: str) -> dict:
    text = (PROJECT_ROOT / "docs" / "stage-3-kpi-catalogue.md").read_text(encoding="utf-8")
    part = text.split(f"## {number}.")[1].split("\n## ")[0]
    rows = {}
    for line in part.splitlines():
        if line.startswith("| `"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            rows[cells[0].split("`")[1]] = {"formula": cells[1], "unit": cells[2]}
    return rows


def removed_kpis() -> set:
    text = (PROJECT_ROOT / "docs" / "stage-3-kpi-catalogue.md").read_text(encoding="utf-8")
    log = text.split("## 15.")[1]
    return {line.split("|")[3].strip().split("`")[1] for line in log.splitlines()
            if line.startswith("| C-") and "**Removed**" in line}


def test_registry_matches_catalogue_section_7_minus_removals():
    rows = _catalogue_section("7")
    removed = removed_kpis()
    assert {"sell_through", "inventory_turnover"} <= removed
    assert set(rows) - removed == set(INVENTORY_KPIS)
    for kpi_id in INVENTORY_KPIS:
        assert (REGISTRY[kpi_id].formula, REGISTRY[kpi_id].unit) == (rows[kpi_id]["formula"], rows[kpi_id]["unit"])
        assert REGISTRY[kpi_id].dimensions == ("category", "product_id")                     # C-9
    assert not removed & set(REGISTRY)


# ---------- report ----------

def test_report_uses_the_last_day_for_as_of_kpis(inv):
    report = build_report(inv, P.month("2026-02", inv.window), {"category": "Dresses"})
    by_id = {r["kpi_id"]: r for r in report["results"]}
    assert by_id["days_of_cover"]["period"]["label"] == "2026-02-28" and by_id["stockout_days"]["value"] == 2
    january = build_report(inv, P.make_range("2026-01-01", "2026-01-20", inv.window))
    skipped = {s["kpi_id"]: s["reason"] for s in january["skipped"]}
    assert skipped["days_of_cover"] == "needs as_of on or after 2026-01-28" and "shortage_list" in skipped
    assert "below_reorder" in {r["kpi_id"] for r in january["results"]}


# ---------- generated data ----------

def test_properties_on_generated_data(pipeline_ds):
    ds = pipeline_ds
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    total = compute(ds, "stockout_days", window).value
    categories = ds.vocabularies["category"]
    assert sum(compute(ds, "stockout_days", window, {"category": c}).value for c in categories) == total
    as_of = P.day(ds.window[1], ds.window)
    short = compute(ds, "shortage_list", as_of)
    below = compute(ds, "below_reorder", as_of)
    assert short.counts["reason_below_reorder"] == below.members_total
    assert short.members_total >= below.members_total
    value = compute(ds, "inventory_value", as_of).value
    assert value == pytest.approx(sum(compute(ds, "inventory_value", as_of, {"category": c}).value for c in categories),
                                  abs=0.05)


# ---------- full size: real data (pytest -m slow) ----------

@pytest.mark.slow
def test_full_size_inventory_candidates():
    """Real validated data: properties asserted; candidate values printed for review (not expectations)."""
    from tests.analytics.test_revenue import _real_dataset
    ds = _real_dataset()
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    as_of = P.day(ds.window[1], ds.window)
    categories = ds.vocabularies["category"]
    by_category = {c: compute(ds, "stockout_days", window, {"category": c}).value for c in categories}
    total = compute(ds, "stockout_days", window).value
    assert sum(by_category.values()) == total
    months = P.buckets(window, "month", ds.window)
    short = compute(ds, "shortage_list", as_of)
    candidates = {
        "stockout_days_window": total, "product_days": compute(ds, "stockout_rate", window).counts["product_days"],
        "stockout_rate_window": compute(ds, "stockout_rate", window).value,
        "stockout_days_by_month": {m.label: compute(ds, "stockout_days", m).value for m in months},
        "stockout_days_by_category": by_category,
        "below_reorder_as_of": compute(ds, "below_reorder", as_of).members_total,
        "days_of_cover_aggregate_as_of": compute(ds, "days_of_cover", as_of).value,
        "shortage_list_as_of": short.members_total,
        "shortage_reasons": {k: v for k, v in short.counts.items() if k.startswith("reason_")},
        "inventory_value_as_of": compute(ds, "inventory_value", as_of).value,
    }
    print("\nCP 3.2a INVENTORY CANDIDATE VALUES (for review; not expectations):")
    print(json.dumps(candidates, indent=2))
