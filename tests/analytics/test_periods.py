"""analytics.periods: inclusive ranges, ISO weeks, months, buckets, completeness, maturity."""

from datetime import date

import pytest

from analytics import periods as P
from core.businesses import get_business

B = get_business("fashion_retail")
W = (B.start_date, B.end_date)


def test_ranges_are_inclusive_and_inside_the_window():
    p = P.make_range("2026-03-01", "2026-04-30", W)
    assert (p.start, p.end, p.days, p.complete, p.granularity) == (date(2026, 3, 1), date(2026, 4, 30), 61, True, "range")
    assert P.make_range("2026-06-30", "2026-06-30", W).days == 1
    assert P.make_range(W[0], W[1], W).days == 181


@pytest.mark.parametrize("start, end", [("2025-12-31", "2026-01-10"), ("2026-06-01", "2026-07-01"),
                                        ("2026-05-02", "2026-05-01")])
def test_out_of_window_or_reversed_ranges_are_refused(start, end):
    with pytest.raises(P.PeriodError):
        P.make_range(start, end, W)


@pytest.mark.parametrize("bad", ["2026-3-1", "01/03/2026", "20260301", "2026-02-30", None, 20260301])
def test_dates_must_be_exact_iso_text(bad):
    with pytest.raises(P.PeriodError):
        P.parse_date(bad)


def test_months():
    may = P.month("2026-05", W)
    assert (may.start, may.end, may.complete, may.label) == (date(2026, 5, 1), date(2026, 5, 31), True, "2026-05")
    assert P.month("2026-02", W).days == 28
    for bad in ("2026-13", "2026-5", "May"):
        with pytest.raises(P.PeriodError):
            P.month(bad, W)
    with pytest.raises(P.PeriodError):
        P.month("2026-07", W)


def test_iso_weeks_and_partial_edge_weeks():
    w01, w27 = P.iso_week("2026-W01", W), P.iso_week("2026-W27", W)
    assert (w01.start, w01.end, w01.complete) == (date(2026, 1, 1), date(2026, 1, 4), False)     # Mon 2025-12-29
    assert (w27.start, w27.end, w27.complete) == (date(2026, 6, 29), date(2026, 6, 30), False)   # ends 2026-07-05
    w20 = P.iso_week("2026-W20", W)
    assert (w20.start.weekday(), w20.days, w20.complete) == (0, 7, True)
    for bad in ("2026-W54", "2026W20", "2026-20"):
        with pytest.raises(P.PeriodError):
            P.iso_week(bad, W)


@pytest.mark.parametrize("granularity, count", [("day", 181), ("week", 27), ("month", 6)])
def test_buckets_cover_the_window_exactly_once(granularity, count):
    window = P.make_range(W[0], W[1], W)
    buckets = P.buckets(window, granularity, W)
    assert len(buckets) == count
    assert buckets[0].start == W[0] and buckets[-1].end == W[1]
    assert sum(b.days for b in buckets) == 181
    assert all(a.end.toordinal() + 1 == b.start.toordinal() for a, b in zip(buckets, buckets[1:]))
    if granularity == "week":
        assert not buckets[0].complete and not buckets[-1].complete and all(b.complete for b in buckets[1:-1])


def test_buckets_clipped_by_the_period_are_incomplete():
    buckets = P.buckets(P.make_range("2026-03-15", "2026-04-10", W), "month", W)
    assert [(b.label, b.days, b.complete) for b in buckets] == [("2026-03", 17, False), ("2026-04", 10, False)]
    with pytest.raises(P.PeriodError):
        P.buckets(P.month("2026-03", W), "quarter", W)


def test_previous_periods():
    assert P.previous(P.month("2026-06", W), W).label == "2026-05"
    assert P.previous(P.month("2026-01", W), W) is None                      # December 2025 is outside
    assert P.previous(P.iso_week("2026-W02", W), W).label == "2026-W01"      # partial: growth refuses it
    assert P.previous(P.iso_week("2026-W01", W), W) is None
    assert P.previous(P.day("2026-03-01", W), W).label == "2026-02-28"
    assert P.previous(P.day("2026-01-01", W), W) is None
    with pytest.raises(P.PeriodError):
        P.previous(P.make_range("2026-03-01", "2026-03-31", W), W)


def test_last_complete_month_maturity_cutoff_and_latest_mature_month():
    assert P.last_complete_month(W).label == "2026-06"
    assert P.return_maturity_cutoff(W) == date(2026, 5, 31)
    assert P.latest_mature_month(W).label == "2026-05"
    assert P.is_mature(P.make_range("2026-05-01", "2026-05-31", W), W)
    assert not P.is_mature(P.make_range("2026-05-01", "2026-06-01", W), W)
    assert not P.is_mature(P.month("2026-06", W), W)


def test_iso_week_ending_on_the_cutoff_is_mature():
    w22 = P.iso_week("2026-W22", W)
    assert w22.end == date(2026, 5, 31)
    assert P.is_mature(w22, W)
    assert not P.is_mature(P.iso_week("2026-W23", W), W)


def test_parse_period_needs_exactly_one_form():
    assert P.parse_period(W, month_label="2026-05").label == "2026-05"
    assert P.parse_period(W, week_label="2026-W20").label == "2026-W20"
    assert P.parse_period(W, start="2026-03-01", end="2026-03-31").granularity == "range"
    for kwargs in ({}, {"month_label": "2026-05", "week_label": "2026-W20"}, {"start": "2026-03-01"}):
        with pytest.raises(P.PeriodError):
            P.parse_period(W, **kwargs)
