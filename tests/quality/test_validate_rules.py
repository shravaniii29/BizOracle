"""Post-cleaning validation rules (Stage 2.4): catalogue, gate, settings and the pure check functions
with their boundary cases."""

import pandas as pd
import pytest

from pipeline.quality import validate_rules as V

TOL = 0.01


def s(*values, dtype=None):
    return pd.Series(list(values), dtype=dtype)


def test_catalogue_and_severities():
    blocking = {c.check_id for c in V.CHECKS if c.severity == V.BLOCKING}
    assert blocking == {"VAL_SCHEMA", "VAL_COUNTS", "VAL_KEY_UNIQUE", "VAL_FK", "VAL_TOTAL_SALES_UNITS",
                        "VAL_TOTAL_RETURN_UNITS", "VAL_TOTALS"}
    assert len(V.CHECKS) == 25 and len(V.CHECKS_BY_ID) == 25
    assert all(c.severity in (V.BLOCKING, V.WARNING) for c in V.CHECKS)


def test_gate():
    assert V.gate({}) == V.PASS
    assert V.gate({V.WARNING: 3}) == V.PASS_WITH_WARNINGS
    assert V.gate({V.WARNING: 3, V.BLOCKING: 1}) == V.FAIL
    assert V.gate({V.BLOCKING: 0, V.WARNING: 0}) == V.PASS


def test_settings_v6_and_metrics():
    settings = V.SETTINGS["fashion_retail"]
    assert settings.non_restockable_reasons == ("defective",)
    assert ("sales", "unit_price") in settings.totals and ("returns", "refund_amount") in settings.totals
    assert V.CORRECTION_EFFECTS == {"CLN_QTY_FROM_ARITHMETIC": "D1", "CLN_PRICE_X100": "D2", "CLN_REFUND_SIGN": "D3"}


def test_line_arithmetic_tolerance():
    bad, known = V.line_arithmetic_bad(s(2, 2, 2, None), s(999.0, 999.0, 999.0, 1.0), s(0.0, 0.0, 0.0, 0.0),
                                       s(1998.01, 1998.02, 1998.00, 1.0), TOL)
    assert bad.tolist() == [False, True, False, False] and known.tolist() == [True, True, True, False]


def test_price_ratio_bounds():
    bad, known = V.price_ratio_bad(s(499.5, 499.4, 1998.0, 1998.1, 10.0), s(999.0, 999.0, 999.0, 999.0, 0.0), 0.5, 2.0)
    assert bad.tolist() == [False, True, False, True, False] and known.tolist()[-1] is False


def test_refund_tolerance_and_expected():
    bad, known, expected = V.refund_bad(s(999.01, 999.02, 1199.40, 5.0), s(1998.0, 1998.0, 1799.10, 5.0),
                                        s(1, 1, 2, 1), s(2, 2, 3, 0), TOL)
    assert bad.tolist() == [False, True, False, False] and known.tolist() == [True, True, True, False]
    assert expected.tolist()[:3] == [999.0, 999.0, 1199.40]


def test_same_day_return_is_allowed():
    bad, _ = V.return_before_sale(s(pd.Timestamp("2026-03-05"), pd.Timestamp("2026-03-04")),
                                  s(pd.Timestamp("2026-03-05"), pd.Timestamp("2026-03-05")))
    assert bad.tolist() == [False, True]


def test_inventory_balance_and_stockout():
    bad, _ = V.inventory_balance_bad(s(10, 10), s(0, 0), s(1, 1), s(2, 2), s(9, 8))
    assert bad.tolist() == [False, True]
    bad, _ = V.stockout_bad(s(True, False, True, None, dtype="boolean"), s(0, 0, 3, 0))
    assert bad.tolist() == [False, True, True, False]


def test_carry_forward_compares_consecutive_days_only():
    frame = pd.DataFrame({"source_row": [1, 2, 3, 4], "product_id": ["P1", "P1", "P1", "P2"],
                          "snapshot_date": pd.to_datetime(["2026-03-05", "2026-03-06", "2026-03-09", "2026-03-06"]),
                          "opening_stock": [10, 9, 1, 5], "closing_stock": [8, 7, 1, 5]})
    bad, previous, compared = V.carry_forward(frame, "product_id", "snapshot_date", "opening_stock", "closing_stock")
    assert bad.tolist() == [False, True, False, False]                 # 9 != 8; the 3-day gap is skipped
    assert compared.tolist() == [False, True, False, False] and previous[1] == 1


def test_gap_classes_need_the_quantity_to_account_for_the_gap():
    assert V.classify_gap(3, 3, 0) is None
    assert V.classify_gap(3, 1, 2) == V.EXPLAINED            # quarantined quantity equals the gap
    assert V.classify_gap(3, 1, 1) == V.UNEXPLAINED          # smaller than the gap
    assert V.classify_gap(3, 1, 0) == V.UNEXPLAINED
    assert V.classify_gap(2, 3, 5) == V.INVENTORY_LOWER


D1, D2, D3 = pd.Timestamp("2026-03-06"), pd.Timestamp("2026-06-03"), pd.Timestamp("2026-03-07")


def test_allocation_exact_smaller_and_multiple():
    assert V.allocate_quarantined({D1: 1}, [(7, 1.0, (D1,))]) == {D1: 1.0}
    assert V.allocate_quarantined({D1: 3}, [(7, 1.0, (D1,))]) == {D1: 1.0}                     # smaller than the gap
    assert V.allocate_quarantined({D1: 3}, [(7, 1.0, (D1,)), (8, 2.0, (D1,))]) == {D1: 3.0}   # several records
    assert V.allocate_quarantined({D1: 1}, [(7, 2.0, (D1,))]) == {D1: 0}                      # too large to fit
    assert V.allocate_quarantined({D1: 2}, [(7, None, (D1,))]) == {D1: 0}                     # quantity unreadable


def test_ambiguous_record_is_never_counted_on_two_dates():
    assigned = V.allocate_quarantined({D1: 1, D2: 1}, [(7, 1.0, (D1, D2))])
    assert sum(assigned.values()) == 1.0 and assigned == {D1: 1.0, D2: 0}                     # earlier date on a tie


def test_allocation_maximises_exactly_explained_gaps():
    # r8 can only be on D1; the ambiguous r7 then fits D2 exactly: both gaps explained
    assert V.allocate_quarantined({D1: 1, D2: 2}, [(7, 2.0, (D1, D2)), (8, 1.0, (D1,))]) == {D1: 1.0, D2: 2.0}
    # a record goes where it fits: quantity 2 cannot be placed on a gap of 1
    assert V.allocate_quarantined({D1: 1, D3: 2}, [(7, 2.0, (D1, D3))]) == {D1: 0, D3: 2.0}


def test_allocation_falls_back_to_greedy_for_many_records():
    records = [(i, 1.0, (D1, D2)) for i in range(V.MAX_EXHAUSTIVE + 2)]
    assigned = V.allocate_quarantined({D1: 5, D2: 4}, records)
    assert assigned == {D1: 5.0, D2: 4.0} and sum(assigned.values()) <= len(records)


def test_expense_outliers():
    category = s(*(["logistics"] * 6 + ["other", "utilities"]))
    amount = s(21000, 25000, 23000, 27000, 24000, 500000, 45000, 492000)
    bad, checked, medians = V.expense_outliers(category, amount, 5.0, 5, {"other"})
    assert bad.tolist() == [False] * 5 + [True, False, False]
    assert checked.tolist() == [True] * 6 + [False, False]            # excluded / too few observations


def test_totals_identity_sign_convention():
    """processed + quarantined + removed = raw + correction effect; effect = corrected - original.
    D3 turns a refund of -999 into +999: effect +1998."""
    assert V.totals_identity(raw=-999 + 999, effect=1998, processed=999 + 999, quarantined=0, removed=0,
                             exact=False, tolerance=TOL) == (True, 0.0)
    assert V.totals_identity(100, 4, 99, 3, 2, exact=True, tolerance=TOL) == (True, 0.0)
    assert V.totals_identity(100, 0, 99, 0, 0, exact=True, tolerance=TOL) == (False, -1.0)
    assert V.totals_identity(100.00, 0, 100.01, 0, 0, exact=False, tolerance=TOL)[0]
    assert not V.totals_identity(100.00, 0, 100.02, 0, 0, exact=False, tolerance=TOL)[0]
