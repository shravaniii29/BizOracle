"""Turn raw text values into typed values, without deciding anything.

Every parser takes a Series of raw text (exactly as read by raw_reader) and
returns a ``Parsed`` with, for each value:

- ``status``:   "empty"       blank or only spaces
                "standard"    already in the standard form
                "nonstandard" readable and convertible, but not in the standard form
                "ambiguous"   (dates only) two different valid readings; NOT resolved
                "invalid"     cannot be read as this kind of value
- ``value``:    the typed value for "standard" and "nonstandard", otherwise missing
- ``expected``: the standard text form for "nonstandard" values, otherwise missing

Parsers never guess. In particular, a numeric date such as 05/03/2026 that is
valid both day-first (5 March) and month-first (3 May) is reported as
"ambiguous" with no value; detection reports it and later stages decide.

Strictness:
- Patterns must match the WHOLE value (``fullmatch``): no character is ignored silently.
- Whitespace policy for dates and numbers (one rule for both):
    * spaces, tabs and other horizontal spaces around the value -> "nonstandard" (readable,
      reported, the standard form is given as expected);
    * a line break anywhere in the value (before, after or inside; any character that
      Python's str.splitlines treats as a line break) -> "invalid", never read;
    * a value made only of whitespace -> "empty".
  Identifiers and booleans are never trimmed, so any surrounding whitespace makes them
  invalid. Category labels follow the approved normalise_label rule (contracts.py).
- Only ASCII digits 0-9 count as digits. Other Unicode digits (e.g. "١٢٣" or full-width
  "１２") are not converted; such values are invalid (and identifiers do not match).
- Thousands separators must form a valid group: Western 1,234,567 or Indian 12,34,567.
  "1,2,3" or "100," are invalid, never silently read as 123 or 100.
- Values are matched as plain Python strings with Python's ``re`` module, whatever string
  storage pandas uses. (With pyarrow installed, pandas 3 would otherwise send some patterns
  to pyarrow's RE2 engine, which has different rules, e.g. no back-references.)
"""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pipeline.quality.contracts import Kind, Vocabulary, normalise_label

EMPTY, STANDARD, NONSTANDARD, AMBIGUOUS, INVALID = "empty", "standard", "nonstandard", "ambiguous", "invalid"
READABLE = (STANDARD, NONSTANDARD)

# Line breaks exactly as str.splitlines() sees them; "horizontal space" is any other whitespace.
LINE_BREAKS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"
_BREAK_CLASS = "[" + re.escape(LINE_BREAKS) + "]"
_SP = r"[^\S" + re.escape(LINE_BREAKS) + r"]*"           # horizontal whitespace only

# All patterns are used with fullmatch. [0-9], not \d: \d also matches non-ASCII digits.
ISO_DATE = r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
_ISO = ISO_DATE
_NUMERIC_DATE = _SP + r"([0-9]{1,2})([/-])([0-9]{1,2})\2([0-9]{4})" + _SP
_YEAR_FIRST = _SP + r"([0-9]{4})[/.]([0-9]{1,2})[/.]([0-9]{1,2})" + _SP
_NAMED_MONTH_FORMATS = ("%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y", "%b %d %Y", "%d-%b-%Y")
_PLAIN_NUMBER = r"-?[0-9]+(?:\.[0-9]+)?"
_GROUPED = r"[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}|[0-9]+"   # Western, Indian, none
_TEXT_NUMBER = (_SP + r"(?P<s1>-)?" + _SP + r"(?:₹|rs\.?|inr)?" + _SP + r"(?P<s2>-)?" + _SP
                + r"(?P<num>(?:" + _GROUPED + r")(?:\.[0-9]+)?)" + _SP)


def has_line_break(raw: pd.Series) -> pd.Series:
    """True where the value contains a line break anywhere (False for missing values)."""
    return _text(raw).str.contains(_BREAK_CLASS, regex=True).fillna(False).astype(bool)


def _text(raw: pd.Series) -> pd.Series:
    """Plain Python strings (object dtype), so pandas uses Python's re for every pattern."""
    return raw.astype(object)


def _full(raw: pd.Series, pattern: str, flags: int = 0) -> pd.Series:
    """Whole-value match, False for missing values."""
    return raw.str.fullmatch(pattern, flags=flags).fillna(False).astype(bool)


def _parts(raw: pd.Series, pattern: str, flags: int = 0) -> pd.DataFrame:
    """Capture groups of a whole-value match (callers pass only values that fully match)."""
    return raw.str.extract("^(?:" + pattern + r")\Z", flags=flags)


@dataclass
class Parsed:
    status: pd.Series
    value: pd.Series
    expected: pd.Series

    def readable(self) -> pd.Series:
        return self.status.isin(READABLE)


def _done(out: Parsed) -> Parsed:
    """Missing expected values are always None (not NaN), whatever pandas did during assignment."""
    out.expected = out.expected.astype(object).where(out.expected.notna(), None)
    return out


def _blank(raw: pd.Series) -> pd.Series:
    return raw.str.strip() == ""


def _empty_result(raw: pd.Series, value_dtype) -> Parsed:
    return Parsed(
        status=pd.Series(INVALID, index=raw.index, dtype=object),
        value=pd.Series(pd.NA if value_dtype == "object" else np.nan, index=raw.index, dtype=value_dtype),
        expected=pd.Series(None, index=raw.index, dtype=object),
    )


def _valid_dates(year: pd.Series, month: pd.Series, day: pd.Series) -> pd.Series:
    """Datetime for valid calendar dates, NaT for impossible ones (e.g. 30 February)."""
    frame = pd.DataFrame({"year": year, "month": month, "day": day}).astype("float")
    ok = frame.notna().all(axis=1) & frame["month"].between(1, 12) & frame["day"].between(1, 31)
    result = pd.Series(pd.NaT, index=year.index, dtype="datetime64[ns]")
    if ok.any():
        result[ok] = pd.to_datetime(frame[ok].astype(int), errors="coerce")
    return result


def parse_date(raw: pd.Series, evidence=None) -> Parsed:
    """``evidence`` (optional Counter) receives day/month-order counts for numeric dates.
    They are reported only and never used to resolve an ambiguous date."""
    raw = _text(raw)
    out = _empty_result(raw, "datetime64[ns]")
    out.value = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    blank = _blank(raw)
    out.status[blank] = EMPTY

    # 1. ISO YYYY-MM-DD, exactly (no spaces, nothing after)
    broken = ~blank & has_line_break(raw)          # policy: a line break makes a date invalid
    iso = _full(raw, _ISO) & ~blank
    if iso.any():
        parts = _parts(raw[iso], _ISO)
        dates = _valid_dates(parts[0], parts[1], parts[2])
        out.value[iso] = dates
        out.status[iso] = np.where(dates.notna(), STANDARD, INVALID)

    remaining = ~blank & ~iso & ~broken
    # 2. ISO with surrounding spaces, or year-first with / or .
    stripped = raw.str.strip()
    spaced_iso = remaining & _full(stripped, _ISO)
    year_first = remaining & ~spaced_iso & _full(raw, _YEAR_FIRST)
    for mask, pattern in ((spaced_iso, _ISO), (year_first, _YEAR_FIRST)):
        if mask.any():
            source = stripped if mask is spaced_iso else raw
            parts = _parts(source[mask], pattern)
            dates = _valid_dates(parts[0], parts[1], parts[2])
            out.value[mask] = dates
            out.status[mask] = np.where(dates.notna(), NONSTANDARD, INVALID)
    remaining &= ~spaced_iso & ~year_first

    # 3. Numeric day/month dates with / or -: try BOTH readings, never choose between them.
    numeric = remaining & _full(raw, _NUMERIC_DATE)
    if numeric.any():
        parts = _parts(raw[numeric], _NUMERIC_DATE)
        first, second, year = parts[0], parts[2], parts[3]
        day_first = _valid_dates(year, second, first)      # first number is the day
        month_first = _valid_dates(year, first, second)    # first number is the month
        both = day_first.notna() & month_first.notna()
        same = both & (day_first == month_first)
        only_day_first = day_first.notna() & month_first.isna()
        only_month_first = month_first.notna() & day_first.isna()
        if evidence is not None:
            evidence["numeric_dates"] += int(numeric.sum())
            evidence["only_day_first_valid"] += int(only_day_first.sum())
            evidence["only_month_first_valid"] += int(only_month_first.sum())
            evidence["both_valid_same_date"] += int(same.sum())
            evidence["ambiguous"] += int((both & ~same).sum())
            evidence["neither_valid"] += int((day_first.isna() & month_first.isna()).sum())
        value = day_first.where(only_day_first | same, month_first.where(only_month_first))
        status = np.select([same | only_day_first | only_month_first, both & ~same], [NONSTANDARD, AMBIGUOUS],
                           default=INVALID)
        out.value[numeric] = value
        out.status[numeric] = status
    remaining &= ~numeric

    # 4. Dates with a month name (never ambiguous); ASCII only, so other digits are not read
    if remaining.any():
        text = raw[remaining].str.strip()
        found = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
        ascii_text = pd.Series([v.isascii() for v in text], index=text.index, dtype=bool)
        for fmt in _NAMED_MONTH_FORMATS:
            missing = found.isna() & ascii_text
            if not missing.any():
                break
            found[missing] = pd.to_datetime(text[missing], format=fmt, errors="coerce")
        out.value[remaining] = found
        out.status[remaining] = np.where(found.notna(), NONSTANDARD, INVALID)

    nonstandard = out.status == NONSTANDARD
    out.expected[nonstandard] = out.value[nonstandard].dt.strftime("%Y-%m-%d")
    out.value[~out.status.isin(READABLE)] = pd.NaT
    return _done(out)


def parse_number(raw: pd.Series, integer: bool = False) -> Parsed:
    """Plain numbers are standard. Text such as "₹1,299.00", "Rs. 39,634", "INR 500" or a number
    with surrounding spaces is nonstandard. In whole-number columns a fraction is invalid and
    "3.0" is nonstandard."""
    raw = _text(raw)
    out = _empty_result(raw, "float64")
    blank = _blank(raw)
    out.status[blank] = EMPTY

    plain = _full(raw, _PLAIN_NUMBER) & ~blank
    out.value[plain] = pd.to_numeric(raw[plain], errors="coerce")
    out.status[plain] = STANDARD

    broken = ~blank & has_line_break(raw)          # policy: a line break makes a number invalid
    text = ~blank & ~plain & ~broken & _full(raw, _TEXT_NUMBER, re.IGNORECASE)
    if text.any():
        parts = _parts(raw[text], _TEXT_NUMBER, re.IGNORECASE)
        matched = parts["num"].notna()
        # A sign may appear before or after the currency marker, but not twice.
        two_signs = parts["s1"].notna() & parts["s2"].notna()
        good = matched & ~two_signs
        numbers = pd.to_numeric(parts.loc[good, "num"].str.replace(",", "", regex=False), errors="coerce")
        negative = (parts.loc[good, "s1"].notna() | parts.loc[good, "s2"].notna())
        numbers = numbers.where(~negative, -numbers)
        idx = parts.index[good]
        out.value[idx] = numbers.to_numpy()
        out.status[idx] = NONSTANDARD

    if integer:
        readable = out.status.isin(READABLE)
        fractional = readable & (out.value != np.floor(out.value))
        out.status[fractional] = INVALID
        whole_but_written_as_decimal = readable & ~fractional & out.status.eq(STANDARD) & raw.str.contains(".", regex=False)
        out.status[whole_but_written_as_decimal] = NONSTANDARD

    nonstandard = out.status == NONSTANDARD
    if nonstandard.any():
        values = out.value[nonstandard]
        out.expected[nonstandard] = (values.map(lambda v: str(int(v))) if integer
                                     else values.map(lambda v: f"{v:.2f}"))
    out.value[~out.status.isin(READABLE)] = np.nan
    return _done(out)


def parse_boolean(raw: pd.Series) -> Parsed:
    """true/false in any capitalisation is standard; anything else (including spaces) is invalid."""
    raw = _text(raw)
    out = _empty_result(raw, "object")
    blank = _blank(raw)
    out.status[blank] = EMPTY
    folded = raw.str.casefold()
    is_true, is_false = folded == "true", folded == "false"
    out.status[is_true | is_false] = STANDARD
    out.value = pd.Series(pd.NA, index=raw.index, dtype="boolean")
    out.value[is_true] = True
    out.value[is_false] = False
    return _done(out)


def resolve_category(raw: pd.Series, vocabulary: Vocabulary) -> Parsed:
    """Exact canonical value: standard. Same apart from spaces/capitals, or an approved alias:
    nonstandard (expected = canonical). Anything else: invalid (unknown)."""
    raw = _text(raw)
    out = _empty_result(raw, "object")
    blank = _blank(raw)
    out.status[blank] = EMPTY
    canonical = set(vocabulary.canonical)
    exact = raw.isin(canonical)
    out.status[exact] = STANDARD
    out.value = pd.Series(pd.NA, index=raw.index, dtype=object)
    out.value[exact] = raw[exact]
    rest = ~blank & ~exact
    if rest.any():
        lookup = vocabulary.lookup_table()
        resolved = raw[rest].map(lambda v: lookup.get(normalise_label(v)))
        found = resolved.notna()
        idx = resolved.index[found]
        out.status[idx] = NONSTANDARD
        out.value[idx] = resolved[found]
        out.expected[idx] = resolved[found]
    return _done(out)


def check_identifier(raw: pd.Series, pattern: str | None) -> Parsed:
    """Full-string match against the declared pattern (ASCII: \\d means 0-9 only).
    Values are never trimmed."""
    raw = _text(raw)
    out = _empty_result(raw, "object")
    blank = _blank(raw)
    out.status[blank] = EMPTY
    ok = ~blank if pattern is None else (_full(raw, pattern, re.ASCII) & ~blank)
    out.status[ok.astype(bool)] = STANDARD
    out.value = raw.where(out.status == STANDARD)
    return _done(out)


NUMERIC_KINDS = (Kind.INTEGER, Kind.DECIMAL, Kind.MONEY)


def parse_column(raw: pd.Series, spec, contract, evidence=None) -> Parsed:
    """How a column of the contract is read, by its kind. The single place both detection and
    profiling use, so they always interpret a raw value the same way."""
    if spec.kind is Kind.DATE:
        return parse_date(raw, evidence=evidence)
    if spec.kind in NUMERIC_KINDS:
        return parse_number(raw, integer=spec.kind is Kind.INTEGER)
    if spec.kind is Kind.BOOLEAN:
        return parse_boolean(raw)
    if spec.kind is Kind.CATEGORY:
        return resolve_category(raw, contract.vocabularies[spec.vocabulary])
    if spec.kind is Kind.ID:
        return check_identifier(raw, spec.id_pattern)
    return check_identifier(raw, None)


def matches(raw: pd.Series, pattern: str) -> pd.Series:
    """Whole-value match with Python's re (ASCII digits in the module's patterns)."""
    return _full(_text(raw), pattern)


def value_shapes(raw: pd.Series) -> pd.Series:
    """What each raw value looks like, by the same strict rules as the parsers:
    "integer" (plain whole number), "decimal" (plain number with a fraction), "iso_date"
    (YYYY-MM-DD shape, even if not a real date), "boolean" (true/false), otherwise "text"."""
    raw = _text(raw)
    shape = pd.Series("text", index=raw.index, dtype=object)
    shape[parse_boolean(raw).status.eq(STANDARD)] = "boolean"
    shape[matches(raw, ISO_DATE)] = "iso_date"
    shape[parse_number(raw).status.eq(STANDARD)] = "decimal"
    shape[parse_number(raw, integer=True).status.eq(STANDARD)] = "integer"
    return shape
