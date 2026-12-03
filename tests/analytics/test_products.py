"""Rankings and the underperforming-category rule (catalogue §8, D-5, R-1), on hand-made data built so each
test lands exactly on, just above or just below its boundary."""

import pytest

from analytics import periods as P
from analytics.catalogue import compute
from pipeline.quality import clean_log as L
from tests.analytics.conftest import B, product, ret, sale, write_dataset


# ---------- rankings ----------

def test_top_products_by_net_realised_revenue(tiny):
    r = compute(tiny, "top_products", P.month("2026-03", tiny.window))
    assert [(row["rank"], row["member"], row["value"]) for row in r.rows] == \
        [(1, "P0003", 4000.0), (2, "P0001", 800.0), (3, "P0002", 500.0)]
    assert r.members_total == 3 and r.top_n == 10 and r.order == "desc"
    assert sum(row["share"] for row in r.rows) == pytest.approx(1.0)


def test_top_products_order_limit_metric_and_ties(tiny):
    march = P.month("2026-03", tiny.window)
    asc = compute(tiny, "top_products", march, order="asc", top_n=2)
    assert [row["member"] for row in asc.rows] == ["P0002", "P0001"]
    units = compute(tiny, "top_products", march, metric="units")
    assert [(row["member"], row["value"]) for row in units.rows] == [("P0003", 3), ("P0001", 2), ("P0002", 1)]
    april = compute(tiny, "top_products", P.month("2026-04", tiny.window))
    assert [row["member"] for row in april.rows] == ["P0001", "P0002", "P0003"]        # all zero: by member


def test_category_ranking_lists_every_category(tiny):
    r = compute(tiny, "top_products", P.month("2026-03", tiny.window), dimension="category", top_n=50)
    assert [row["member"] for row in r.rows] == ["Dresses", "Tops", "Accessories", "Activewear", "Denim",
                                                  "Ethnic Wear", "Footwear"]
    assert [row["value"] for row in r.rows[:2]] == [4800.0, 500.0]
    sub = compute(tiny, "top_products", P.month("2026-03", tiny.window), dimension="subcategory", top_n=3)
    assert [(row["member"], row["value"]) for row in sub.rows] == \
        [("Maxi Dress", 4000.0), ("Midi Dress", 800.0), ("unknown", 500.0)]


# ---------- underperforming categories ----------

def _orders(tables, start_number, pid, date, count, price, units=1):
    for i in range(count):
        n = start_number + i
        tables["sales"].append(sale(f"S{n:07d}", f"O{n:07d}", date, pid, units, price))
    return start_number + count


def _base():
    return {"products": [product("P0001", "Dresses", "Midi Dress"), product("P0002", "Tops", "T-Shirt")],
            "customers": [], "sales": [], "returns": []}


def _run(tmp_path, tables):
    from analytics.data import load_dataset
    ds = load_dataset(B, write_dataset(tmp_path / "data", tables), L.PickleTableFormat())
    r = compute(ds, "underperforming_categories", P.make_range(ds.window[0], ds.window[1], ds.window))
    return r, {row["member"]: row for row in r.rows}


def _growth_tables(dresses_june_price=110.0, dresses_june_orders=30):
    """May: Dresses and Tops 30 orders of 100. June: Dresses at dresses_june_price, Tops 30 orders of 130.
    With 110: g_Dresses = 0.10, g_Tops = 0.30, g_B = 0.20, so Dresses is exactly 10 points below."""
    t = _base()
    n = _orders(t, 1, "P0001", "2026-05-10", 30, 100.0)
    n = _orders(t, n, "P0002", "2026-05-10", 30, 100.0)
    n = _orders(t, n, "P0001", "2026-06-10", dresses_june_orders, dresses_june_price)
    _orders(t, n, "P0002", "2026-06-10", 30, 130.0)
    return t


def test_growth_test_fails_exactly_at_the_boundary(tmp_path):
    r, rows = _run(tmp_path, _growth_tables())
    d, t = rows["Dresses"], rows["Tops"]
    assert d["growth_test"]["g_c"] == pytest.approx(0.10) and d["growth_test"]["g_b"] == pytest.approx(0.20)
    assert d["growth_test"]["result"] == "fail" and d["status"] == "underperforming" and d["failed_tests"] == ["growth"]
    assert t["growth_test"]["result"] == "pass" and t["return_rate_test"]["result"] == "pass" and t["status"] == "ok"
    assert rows["Denim"]["status"] == "insufficient_data"                           # no orders at all
    assert r.details["months_used"]["growth_m"]["label"] == "2026-06"
    assert r.details["months_used"]["growth_m_minus_1"]["label"] == "2026-05"
    assert r.details["months_used"]["return_rate_r"]["label"] == "2026-05"
    assert r.counts == {"categories": 7, "underperforming": 1, "insufficient_data": 5}


def test_growth_test_passes_just_above_the_boundary(tmp_path):
    _, rows = _run(tmp_path, _growth_tables(dresses_june_price=110.01))
    assert rows["Dresses"]["growth_test"]["result"] == "pass" and rows["Dresses"]["status"] == "ok"


def test_growth_test_needs_30_orders_in_both_months(tmp_path):
    _, rows = _run(tmp_path, _growth_tables(dresses_june_orders=29, dresses_june_price=50.0))
    d = rows["Dresses"]
    assert d["growth_test"]["result"] == "insufficient_data" and d["growth_test"]["orders_m"] == 29
    assert d["return_rate_test"]["result"] == "pass" and d["status"] == "insufficient_data"
    assert d["growth_test"]["g_c"] is not None                                     # figures are always shown


def _return_tables(dresses_returned_units):
    """May only: Dresses and Tops 100 orders of one unit each. Tops has 4 returned units; Dresses has
    dresses_returned_units. With 10: r_Dresses = 0.10, r_B = 0.07, so Dresses is exactly 3 points above."""
    t = _base()
    n = _orders(t, 1, "P0001", "2026-05-05", 100, 100.0)
    _orders(t, n, "P0002", "2026-05-05", 100, 100.0)
    returns = [ret(f"R{i:06d}", f"S{i:07d}", "2026-05-20", 1, 100.0) for i in range(1, dresses_returned_units + 1)]
    returns += [ret(f"R{900 + i:06d}", f"S{100 + i:07d}", "2026-05-20", 1, 100.0) for i in range(1, 5)]
    t["returns"] = returns
    return t


def test_return_rate_test_fails_exactly_at_the_boundary(tmp_path):
    _, rows = _run(tmp_path, _return_tables(10))
    d, t = rows["Dresses"], rows["Tops"]
    assert d["return_rate_test"]["r_c"] == pytest.approx(0.10) and d["return_rate_test"]["r_b"] == pytest.approx(0.07)
    assert d["return_rate_test"]["result"] == "fail" and d["failed_tests"] == ["return_rate"]
    assert d["growth_test"]["result"] == "insufficient_data"                        # no June orders
    assert d["status"] == "underperforming"                                         # a failure wins
    assert t["return_rate_test"]["result"] == "pass" and t["status"] == "insufficient_data"


def test_return_rate_test_passes_just_below_the_boundary(tmp_path):
    _, rows = _run(tmp_path, _return_tables(9))
    assert rows["Dresses"]["return_rate_test"]["result"] == "pass"
    assert rows["Dresses"]["status"] == "insufficient_data"                         # growth still insufficient


def test_negative_growth_base_makes_the_growth_test_insufficient(tmp_path):
    t = _growth_tables()
    t["returns"] = [ret(f"R{i:06d}", f"S{i:07d}", "2026-05-25", 1, 150.0) for i in range(1, 31)]   # May NRR < 0
    for row in t["sales"][:30]:
        row["quantity"], row["unit_price"], row["net_amount"] = 1, 100.0, 100.0
    _, rows = _run(tmp_path, t)
    g = rows["Dresses"]["growth_test"]
    assert g["result"] == "insufficient_data" and any("base_negative" in reason for reason in g["reasons"])


def test_underperforming_on_generated_data_shows_every_figure(pipeline_ds):
    window = P.make_range(pipeline_ds.window[0], pipeline_ds.window[1], pipeline_ds.window)
    r = compute(pipeline_ds, "underperforming_categories", window)
    assert r.members_total == 7 and len(r.rows) == 7
    for row in r.rows:
        assert row["status"] in ("underperforming", "ok", "insufficient_data")
        for key in ("g_c", "g_b", "orders_m", "orders_m_minus_1"):
            assert key in row["growth_test"]
        for key in ("r_c", "r_b", "orders_r", "business_orders_r"):
            assert key in row["return_rate_test"]
