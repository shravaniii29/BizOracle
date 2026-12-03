"""Product and category KPIs: rankings and the underperforming-category rule
(docs/stage-3-kpi-catalogue.md §4 top_products and §8; roadmap D-5 and R-1).

Underperforming categories, for every category:
- growth test: last complete month M (June) vs M-1 (May); category growth of net_realised_revenue g_c against the
  business growth g_B; fails if g_c <= g_B - 0.10; needs >= 30 orders containing the category in both months;
- return-rate test: latest mature month R (May); category cohort return rate r_c against the business rate r_B;
  fails if r_c >= r_B + 0.03; needs >= 30 orders containing the category in R and >= 30 business orders in R;
- status: underperforming if a test fails; insufficient_data if none fails and one is insufficient; ok otherwise.
A growth that is undefined (base zero or negative, P-9) makes the growth test insufficient_data, with the reason.
CP 3.1 evaluates the rule only as of the data end (P-12).
"""

from analytics import periods as P
from analytics.kpis import (MIN_ORDERS, common_fields, core_by_member, core_values, diff_vs, growth,
                            scope_counts)
from analytics.kpis.returns import cohort_rate
from analytics.results import INSUFFICIENT_DATA, OK, RankingResult

GROWTH_GAP = 0.10
RETURN_RATE_GAP = 0.03
UNDERPERFORMING = "underperforming"


def top_products(ds, definition, period, filters, metric="net_realised_revenue", dimension="product_id",
                 top_n=10, order="desc"):
    """Members of ``dimension`` ranked by ``metric``; ties broken by member ascending."""
    members = tuple(ds.vocabularies[dimension])
    by_member = core_by_member(ds, period, filters, dimension, members)
    values = {m: by_member[m][metric] for m in members}
    total = sum(values.values())
    sign = -1 if order == "desc" else 1
    ordered = sorted(members, key=lambda m: (sign * values[m], m))
    rows = [{"rank": rank, "member": m, "value": values[m], "share": (values[m] / total) if total else None,
             "counts": scope_counts(by_member[m])}
            for rank, m in enumerate(ordered[:top_n], start=1)]
    params = {"metric": metric, "dimension": dimension, "top_n": top_n, "order": order}
    fields = common_fields(ds, definition, period, filters, params)
    return RankingResult(**fields, status=OK, reason=None, counts={"members": len(members)},
                         details={"total": round(total, 2) if metric != "units" else int(total)},
                         dimension=dimension, metric=metric, order=order, top_n=top_n,
                         members_total=len(members), rows=tuple(rows))


def _growth_test(category_core, business_core):
    m, m1 = category_core
    bm, bm1 = business_core
    g_c, s_c, why_c = growth(m["net_realised_revenue"], m1["net_realised_revenue"])
    g_b, s_b, why_b = growth(bm["net_realised_revenue"], bm1["net_realised_revenue"])
    test = {"g_c": g_c, "g_b": g_b, "orders_m": m["orders"], "orders_m_minus_1": m1["orders"],
            "net_realised_revenue_m": m["net_realised_revenue"],
            "net_realised_revenue_m_minus_1": m1["net_realised_revenue"]}
    reasons = []
    if m["orders"] < MIN_ORDERS or m1["orders"] < MIN_ORDERS:
        reasons.append(f"fewer than {MIN_ORDERS} orders containing the category in a comparison month")
    if s_c != OK:
        reasons.append(f"category growth undefined ({why_c})")
    if s_b != OK:
        reasons.append(f"business growth undefined ({why_b})")
    if reasons:
        test.update(result=INSUFFICIENT_DATA, reasons=reasons)
    else:
        test.update(result="fail" if diff_vs(g_c, g_b - GROWTH_GAP) <= 0 else "pass", reasons=[])
    return test


def _return_test(rate_c, rate_b, orders_c, orders_b):
    (r_c, s_c, why_c), (r_b, s_b, why_b) = rate_c, rate_b
    test = {"r_c": r_c, "r_b": r_b, "orders_r": orders_c, "business_orders_r": orders_b}
    reasons = []
    if orders_c < MIN_ORDERS:
        reasons.append(f"fewer than {MIN_ORDERS} orders containing the category in the return-rate month")
    if orders_b < MIN_ORDERS:
        reasons.append(f"fewer than {MIN_ORDERS} business orders in the return-rate month")
    if s_c != OK:
        reasons.append(f"category cohort return rate undefined ({why_c})")
    if s_b != OK:
        reasons.append(f"business cohort return rate undefined ({why_b})")
    if reasons:
        test.update(result=INSUFFICIENT_DATA, reasons=reasons)
    else:
        test.update(result="fail" if diff_vs(r_c, r_b + RETURN_RATE_GAP) >= 0 else "pass", reasons=[])
    return test


def underperforming_categories(ds, definition, period, filters, as_of=None):
    window = ds.window
    month_m = P.last_complete_month(window)
    month_m1 = P.previous(month_m, window)
    month_r = P.latest_mature_month(window)
    categories = tuple(ds.vocabularies["category"])
    cat_m = core_by_member(ds, month_m, {}, "category", categories)
    cat_m1 = core_by_member(ds, month_m1, {}, "category", categories)
    cat_r = core_by_member(ds, month_r, {}, "category", categories)
    bus_m, bus_m1, bus_r = core_values(ds, month_m, {}), core_values(ds, month_m1, {}), core_values(ds, month_r, {})
    rate_b = cohort_rate(ds, month_r, {}, defective_only=False, units=bus_r["units"])
    rows = []
    for rank, category in enumerate(categories, start=1):
        g = _growth_test((cat_m[category], cat_m1[category]), (bus_m, bus_m1))
        rate_c = cohort_rate(ds, month_r, {"category": category}, defective_only=False,
                             units=cat_r[category]["units"])
        r = _return_test(rate_c[:3], rate_b[:3], cat_r[category]["orders"], bus_r["orders"])
        failed = [name for name, test in (("growth", g), ("return_rate", r)) if test["result"] == "fail"]
        if failed:
            status = UNDERPERFORMING
        elif INSUFFICIENT_DATA in (g["result"], r["result"]):
            status = INSUFFICIENT_DATA
        else:
            status = OK
        rows.append({"rank": rank, "member": category, "value": None, "share": None, "status": status,
                     "failed_tests": failed, "growth_test": g, "return_rate_test": r})
    months = {"growth_m": month_m.to_dict(), "growth_m_minus_1": month_m1.to_dict(), "return_rate_r": month_r.to_dict()}
    params = {"as_of": window[1].isoformat()}
    fields = common_fields(ds, definition, period, filters, params)
    return RankingResult(**fields, status=OK, reason=None,
                         counts={"categories": len(categories),
                                 "underperforming": sum(row["status"] == UNDERPERFORMING for row in rows),
                                 "insufficient_data": sum(row["status"] == INSUFFICIENT_DATA for row in rows)},
                         details={"months_used": months, "growth_gap": GROWTH_GAP,
                                  "return_rate_gap": RETURN_RATE_GAP, "min_orders": MIN_ORDERS},
                         dimension="category", metric="status", order="catalogue", top_n=None,
                         members_total=len(categories), rows=tuple(rows))
