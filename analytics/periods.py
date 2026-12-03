"""Periods for analytics: inclusive date ranges, ISO weeks, calendar months, completeness and maturity.

Conventions (docs/stage-3-kpi-catalogue.md §1):
- every period is an inclusive [start, end] of calendar dates inside the business window (core.businesses);
- granularity is ``day``, ``week`` (ISO, Monday start), ``month``, or ``range`` for an explicit start/end;
- a period is complete when it lies wholly inside the window. Month and week periods that cross a window edge
  are clipped to the window and flagged incomplete (for Fashion Retail: 2026-W01 and 2026-W27);
- the last complete month is the latest calendar month wholly inside the window;
- return maturity (D-6): a cohort return KPI needs every sale in its period to be at least 30 days old at the data
  end, so the period must end on or before window end - 30 days (2026-05-31).

Nothing here touches data. Invalid input raises PeriodError; nothing is silently reinterpreted.
"""

import re
from dataclasses import dataclass
from datetime import date, timedelta

DAY, WEEK, MONTH, RANGE = "day", "week", "month", "range"
GRANULARITIES = (DAY, WEEK, MONTH)
RETURN_MATURITY_DAYS = 30

_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_MONTH = re.compile(r"(\d{4})-(\d{2})")
_WEEK = re.compile(r"(\d{4})-W(\d{2})")

Window = tuple[date, date]


class PeriodError(ValueError):
    """A period is malformed, reversed, outside the window or not supported."""


@dataclass(frozen=True)
class Period:
    start: date
    end: date
    granularity: str
    label: str
    complete: bool

    def to_dict(self) -> dict:
        return {"start": self.start.isoformat(), "end": self.end.isoformat(), "granularity": self.granularity,
                "label": self.label, "complete": self.complete}

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1


def parse_date(value) -> date:
    """A date, or text in exactly YYYY-MM-DD form."""
    if isinstance(value, date) and not hasattr(value, "hour"):
        return value
    if isinstance(value, str) and _DATE.fullmatch(value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise PeriodError(f"invalid date {value!r}: expected YYYY-MM-DD")


def _check_window(window: Window) -> Window:
    start, end = window
    if start > end:
        raise PeriodError(f"invalid window {start}..{end}")
    return start, end


def _clip(start: date, end: date, granularity: str, label: str, window: Window) -> Period:
    w_start, w_end = _check_window(window)
    if end < w_start or start > w_end:
        raise PeriodError(f"{label} is outside the window {w_start}..{w_end}")
    complete = start >= w_start and end <= w_end
    return Period(max(start, w_start), min(end, w_end), granularity, label, complete)


def make_range(start, end, window: Window) -> Period:
    """An explicit inclusive range. Both dates must lie inside the window and start <= end."""
    start, end = parse_date(start), parse_date(end)
    w_start, w_end = _check_window(window)
    if start > end:
        raise PeriodError(f"start {start} is after end {end}")
    if start < w_start or end > w_end:
        raise PeriodError(f"{start}..{end} is not inside the window {w_start}..{w_end}")
    return Period(start, end, RANGE, f"{start.isoformat()}..{end.isoformat()}", True)


def day(value, window: Window) -> Period:
    d = parse_date(value)
    w_start, w_end = _check_window(window)
    if not w_start <= d <= w_end:
        raise PeriodError(f"{d} is outside the window {w_start}..{w_end}")
    return Period(d, d, DAY, d.isoformat(), True)


def _month_bounds(year: int, month_number: int) -> tuple[date, date]:
    first = date(year, month_number, 1)
    following = date(year + (month_number == 12), month_number % 12 + 1, 1)
    return first, following - timedelta(days=1)


def month(label: str, window: Window) -> Period:
    """Calendar month 'YYYY-MM', clipped to the window (complete only if wholly inside)."""
    match = _MONTH.fullmatch(label) if isinstance(label, str) else None
    if match is None or not 1 <= int(match.group(2)) <= 12:
        raise PeriodError(f"invalid month {label!r}: expected YYYY-MM")
    start, end = _month_bounds(int(match.group(1)), int(match.group(2)))
    return _clip(start, end, MONTH, label, window)


def iso_week(label: str, window: Window) -> Period:
    """ISO week 'YYYY-Www' (Monday start), clipped to the window (complete only if wholly inside)."""
    match = _WEEK.fullmatch(label) if isinstance(label, str) else None
    if match is None:
        raise PeriodError(f"invalid ISO week {label!r}: expected YYYY-Www")
    try:
        start = date.fromisocalendar(int(match.group(1)), int(match.group(2)), 1)
    except ValueError:
        raise PeriodError(f"invalid ISO week {label!r}") from None
    return _clip(start, start + timedelta(days=6), WEEK, label, window)


def _week_label(d: date) -> str:
    year, week, _ = d.isocalendar()
    return f"{year}-W{week:02d}"


def buckets(period: Period, granularity: str, window: Window) -> list[Period]:
    """The day, week or month periods covering ``period`` exactly once, in order. Buckets that cross
    the window edge are clipped and incomplete; buckets are also clipped to ``period`` itself, and a
    bucket clipped by the period (not only by the window) is incomplete too."""
    if granularity not in GRANULARITIES:
        raise PeriodError(f"unknown granularity {granularity!r}: expected one of {', '.join(GRANULARITIES)}")
    out, cursor = [], period.start
    while cursor <= period.end:
        if granularity == DAY:
            bucket = day(cursor, window)
        elif granularity == WEEK:
            bucket = iso_week(_week_label(cursor), window)
        else:
            bucket = month(f"{cursor.year:04d}-{cursor.month:02d}", window)
        start, end = max(bucket.start, period.start), min(bucket.end, period.end)
        complete = bucket.complete and start == bucket.start and end == bucket.end
        out.append(Period(start, end, granularity, bucket.label, complete))
        cursor = end + timedelta(days=1)
    return out


def previous(period: Period, window: Window) -> Period | None:
    """The previous day, ISO week or month (for growth). None when it lies wholly outside the window.
    Explicit ranges have no defined previous period in CP 3.1 (comparisons arrive with compare_periods)."""
    if period.granularity == DAY:
        candidate = period.start - timedelta(days=1)
        return day(candidate, window) if window[0] <= candidate <= window[1] else None
    if period.granularity == WEEK:
        year, week = map(int, _WEEK.fullmatch(period.label).groups())
        monday = date.fromisocalendar(year, week, 1) - timedelta(days=7)
        label = _week_label(monday)
        return iso_week(label, window) if monday + timedelta(days=6) >= window[0] else None
    if period.granularity == MONTH:
        year, number = map(int, _MONTH.fullmatch(period.label).groups())
        year, number = (year - 1, 12) if number == 1 else (year, number - 1)
        label = f"{year:04d}-{number:02d}"
        return month(label, window) if _month_bounds(year, number)[1] >= window[0] else None
    raise PeriodError("growth needs a day, week or month period; explicit ranges are not supported in CP 3.1")


def last_complete_month(window: Window) -> Period:
    """The latest calendar month wholly inside the window."""
    w_start, w_end = _check_window(window)
    year, number = w_end.year, w_end.month
    while True:
        start, end = _month_bounds(year, number)
        if end <= w_end and start >= w_start:
            return month(f"{year:04d}-{number:02d}", window)
        if end < w_start:
            raise PeriodError("the window contains no complete calendar month")
        year, number = (year - 1, 12) if number == 1 else (year, number - 1)


def return_maturity_cutoff(window: Window) -> date:
    """The last order date whose sales are mature for cohort return KPIs (D-6): window end - 30 days."""
    return _check_window(window)[1] - timedelta(days=RETURN_MATURITY_DAYS)


def is_mature(period: Period, window: Window) -> bool:
    return period.end <= return_maturity_cutoff(window)


def latest_mature_month(window: Window) -> Period:
    """The latest calendar month wholly inside the window that is mature for cohort return KPIs (R-1)."""
    cutoff = return_maturity_cutoff(window)
    candidate = last_complete_month(window)
    while candidate.end > cutoff:
        candidate = previous(candidate, window)
        if candidate is None or not candidate.complete:
            raise PeriodError("the window contains no complete mature month")
    return candidate


def parse_period(window: Window, month_label=None, week_label=None, start=None, end=None) -> Period:
    """Exactly one of: a month, an ISO week, or a start and end date."""
    given = [month_label is not None, week_label is not None, start is not None or end is not None]
    if sum(given) != 1:
        raise PeriodError("give exactly one of: a month, an ISO week, or a start and end date")
    if month_label is not None:
        return month(month_label, window)
    if week_label is not None:
        return iso_week(week_label, window)
    if start is None or end is None:
        raise PeriodError("a date range needs both a start and an end")
    return make_range(start, end, window)
