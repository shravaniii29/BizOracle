"""Parsers: every supported form, every failure form, and no guessing."""

from collections import Counter

import pandas as pd
import pytest

from pipeline.quality.config.fashion_retail import CONTRACT
from pipeline.quality.parsers import (
    AMBIGUOUS,
    EMPTY,
    INVALID,
    NONSTANDARD,
    STANDARD,
    check_identifier,
    parse_boolean,
    parse_date,
    parse_number,
    resolve_category,
)


def S(*values):
    return pd.Series(list(values), dtype="str")


def one(parsed, i=0):
    value = parsed.value.iloc[i]
    return parsed.status.iloc[i], (None if pd.isna(value) else value), parsed.expected.iloc[i]


# ---------- Dates ----------

@pytest.mark.parametrize("raw, status, iso", [
    ("2026-01-05", STANDARD, "2026-01-05"),
    ("2026-02-30", INVALID, None),                 # impossible calendar date
    ("2026-13-01", INVALID, None),
    (" 2026-01-05", NONSTANDARD, "2026-01-05"),    # spaces are not the standard form
    ("2026/01/05", NONSTANDARD, "2026-01-05"),
    ("13/05/2026", NONSTANDARD, "2026-05-13"),     # only the day-first reading is valid
    ("05/13/2026", NONSTANDARD, "2026-05-13"),     # only the month-first reading is valid
    ("05/05/2026", NONSTANDARD, "2026-05-05"),     # both readings give the same date
    ("31-01-2026", NONSTANDARD, "2026-01-31"),
    ("Jan 05, 2026", NONSTANDARD, "2026-01-05"),
    ("January 5, 2026", NONSTANDARD, "2026-01-05"),
    ("5 Jan 2026", NONSTANDARD, "2026-01-05"),
    ("32/13/2026", INVALID, None),
    ("31/02/2026", INVALID, None),
    ("soon", INVALID, None),
    ("2026-1-5", INVALID, None),
])
def test_date_forms(raw, status, iso):
    got_status, value, expected = one(parse_date(S(raw)))
    assert got_status == status
    if iso is None:
        assert value is None and expected is None
    else:
        assert value == pd.Timestamp(iso)
        assert expected == (None if status == STANDARD else iso)


@pytest.mark.parametrize("raw", ["05/03/2026", "07-01-2026", "1/2/2026", "12/11/2026"])
def test_ambiguous_dates_are_never_resolved(raw):
    status, value, expected = one(parse_date(S(raw)))
    assert status == AMBIGUOUS and value is None and expected is None


@pytest.mark.parametrize("raw", ["", "   "])
def test_blank_dates_are_empty(raw):
    assert one(parse_date(S(raw)))[0] == EMPTY


def test_date_order_evidence_is_counted_not_used():
    evidence = Counter()
    p = parse_date(S("13/05/2026", "05/13/2026", "05/05/2026", "05/03/2026", "2026-01-01", "99/99/2026"),
                   evidence=evidence)
    assert evidence == Counter(numeric_dates=5, only_day_first_valid=1, only_month_first_valid=1,
                               both_valid_same_date=1, ambiguous=1, neither_valid=1)
    assert p.status.iloc[3] == AMBIGUOUS                                   # evidence did not resolve it


# ---------- Numbers ----------

@pytest.mark.parametrize("raw, status, value, expected", [
    ("1299.00", STANDARD, 1299.0, None),
    ("-5", STANDARD, -5.0, None),
    ("0", STANDARD, 0.0, None),
    ("₹1,299.00", NONSTANDARD, 1299.0, "1299.00"),
    ("Rs. 39,634", NONSTANDARD, 39634.0, "39634.00"),     # the "Rs." trap: must not become 0.39634
    ("RS. 1,000.50", NONSTANDARD, 1000.5, "1000.50"),
    ("rs 12", NONSTANDARD, 12.0, "12.00"),
    ("INR 500", NONSTANDARD, 500.0, "500.00"),
    ("1,23,456.50", NONSTANDARD, 123456.5, "123456.50"),  # Indian digit grouping
    ("₹-5", NONSTANDARD, -5.0, "-5.00"),
    (" 12 ", NONSTANDARD, 12.0, "12.00"),
    ("abc", INVALID, None, None),
    ("Rs.", INVALID, None, None),
    ("--5", INVALID, None, None),
    ("1.2.3", INVALID, None, None),
    ("", EMPTY, None, None),
])
def test_number_forms(raw, status, value, expected):
    assert one(parse_number(S(raw))) == (status, value, expected)


@pytest.mark.parametrize("raw, status, value, expected", [
    ("3", STANDARD, 3.0, None),
    ("3.0", NONSTANDARD, 3.0, "3"),
    ("2.5", INVALID, None, None),
    ("-2", STANDARD, -2.0, None),
    ("₹ 3", NONSTANDARD, 3.0, "3"),
])
def test_whole_numbers(raw, status, value, expected):
    assert one(parse_number(S(raw), integer=True)) == (status, value, expected)


# ---------- Booleans ----------

@pytest.mark.parametrize("raw, status, value", [
    ("True", STANDARD, True), ("false", STANDARD, False), ("TRUE", STANDARD, True),
    (" True", INVALID, None), ("yes", INVALID, None), ("1", INVALID, None), ("", EMPTY, None),
])
def test_booleans(raw, status, value):
    p = parse_boolean(S(raw))
    assert p.status.iloc[0] == status
    assert (None if pd.isna(p.value.iloc[0]) else bool(p.value.iloc[0])) == value


# ---------- Categories ----------

def test_categories_exact_variant_alias_unknown():
    p = resolve_category(S("store", " STORE ", "Online", "web", ""), CONTRACT.vocabularies["sales_channel"])
    assert p.status.tolist() == [STANDARD, NONSTANDARD, NONSTANDARD, INVALID, EMPTY]
    assert p.expected.tolist()[:3] == [None, "store", "online"]
    assert p.value.tolist()[:3] == ["store", "store", "online"]


def test_city_aliases_follow_the_approved_decisions():
    p = resolve_category(S("Bombay", "bangalore", "New Delhi", "Delhi", "Dilli", "new  delhi"),
                         CONTRACT.vocabularies["city"])
    assert p.status.tolist() == [NONSTANDARD, NONSTANDARD, STANDARD, STANDARD, INVALID, NONSTANDARD]
    assert p.value.tolist()[:4] == ["Mumbai", "Bengaluru", "New Delhi", "Delhi"]   # New Delhi not merged
    assert p.value.iloc[5] == "New Delhi"


def test_category_matching_is_not_fuzzy():
    p = resolve_category(S("Dresss", "Footwears", "Dress"), CONTRACT.vocabularies["product_category"])
    assert p.status.tolist() == [INVALID, INVALID, NONSTANDARD]       # only the approved alias "Dress"


# ---------- Identifiers ----------

def test_identifiers_full_match_without_trimming():
    p = check_identifier(S("S0000001", " S0000001", "S0000001 ", "S12AB", "s0000001", "S00000012345", ""),
                         r"S\d{7,}")
    assert p.status.tolist() == [STANDARD, INVALID, INVALID, INVALID, INVALID, STANDARD, EMPTY]


def test_every_declared_id_pattern_matches_generated_ids(raw_tables, contract):
    for name, raw in raw_tables.items():
        for spec in contract.table(name).columns:
            if spec.id_pattern:
                values = raw.data[spec.name]
                values = values[values != ""]
                assert values.str.fullmatch(spec.id_pattern).all(), (name, spec.name)


# ---------- Strictness: whole value, ASCII digits, valid grouping ----------

def test_trailing_line_break_is_never_ignored():
    # Revision 3 policy: a line break anywhere in a date or number makes it invalid
    # (Revision 2 reported these as nonstandard-but-readable).
    n = parse_number(pd.Series(["12\n", "12"]))
    assert n.status.tolist() == [INVALID, STANDARD] and pd.isna(n.value.iloc[0])
    d = parse_date(pd.Series(["2026-01-05\n", "2026-01-05"]))
    assert d.status.tolist() == [INVALID, STANDARD] and pd.isna(d.value.iloc[0])
    assert check_identifier(pd.Series(["C000001\n"]), r"C\d{6}").status.tolist() == [INVALID]


def test_non_ascii_digits_are_not_converted():
    values = pd.Series(["١٢٣", "１２", "₹١٢٣", "12٣"])
    n = parse_number(values)
    assert n.status.eq(INVALID).all() and n.value.isna().all()
    d = parse_date(pd.Series(["２０２６-01-05", "05/0٣/2026", "5 Mar ２０２６"]))
    assert d.status.eq(INVALID).all() and d.value.isna().all()
    ids = check_identifier(pd.Series(["C١٢٣٤٥٦", "C123456"]), r"C\d{6}")
    assert ids.status.tolist() == [INVALID, STANDARD]


@pytest.mark.parametrize("text,value", [("1,234", 1234.0), ("1,234,567.50", 1234567.5), ("₹12,34,567.00", 1234567.0),
                                        ("Rs. 1,00,000", 100000.0), ("INR 999", 999.0), (" 5 ", 5.0)])
def test_valid_grouping_is_read(text, value):
    n = parse_number(pd.Series([text]))
    assert n.status.iloc[0] == NONSTANDARD and n.value.iloc[0] == value


@pytest.mark.parametrize("text", ["1,2,3", "100,", ",100", "1,,000", "12,3456", "1,23,45", "1.000,50", "1 000",
                                  "1e5", "+5", ".5", "5.", "--5", "nan", "inf", "1_000"])
def test_malformed_numbers_are_invalid_not_converted(text):
    n = parse_number(pd.Series([text]))
    assert n.status.iloc[0] == INVALID and pd.isna(n.value.iloc[0]), text


# ---------- Same results whatever string storage pandas uses ----------

STORAGE_SAMPLES = ["2026-01-05", " 2026-01-05", "05/03/2026", "13/03/2026", "Mar 5, 2026", "2026/03/05",
                   "05-03-2026", "05/03-2026", "₹1,299.00", "Rs. 39,634", "1,2,3", "12\n", "abc", "", "  ",
                   "true", "FALSE", "Tops", " tops ", "C000001", "C١٢٣٤٥٦"]


@pytest.mark.parametrize("storage", ["object", "python", "pyarrow"])
def test_parsers_do_not_depend_on_string_storage(storage):
    if storage == "pyarrow":
        import pyarrow  # noqa: F401  requires pyarrow (installed in the project environment), like the Parquet tests
    reference = pd.Series(STORAGE_SAMPLES, dtype=object)
    values = reference if storage == "object" else reference.astype(pd.StringDtype(storage))
    for parse in (parse_date, parse_number, parse_boolean, lambda r: check_identifier(r, r"C\d{6}")):
        a, b = parse(reference), parse(values)
        assert a.status.tolist() == b.status.tolist()
        assert a.expected.tolist() == b.expected.tolist()
        pd.testing.assert_series_equal(a.value.astype(object), b.value.astype(object), check_names=False)


# ---------- One whitespace policy for dates and numbers ----------
# spaces/tabs around -> nonstandard (readable); any line break anywhere -> invalid; only whitespace -> empty

DATE_FORMS = {"iso": ("2026-03-15", STANDARD), "year_first": ("2026/03/15", NONSTANDARD),
              "numeric": ("15/03/2026", NONSTANDARD), "named": ("Mar 15, 2026", NONSTANDARD)}
BREAKS = ["\n", "\r\n", "\r", "\x0b", "\x0c", "\x85", "\u2028", "\u2029"]


@pytest.mark.parametrize("form", DATE_FORMS)
@pytest.mark.parametrize("wrap", [" {} ", "  {}", "{}  ", "\t{}\t", "\u00a0{}"])
def test_dates_with_surrounding_spaces_are_readable_nonstandard(form, wrap):
    text, _ = DATE_FORMS[form]
    d = parse_date(pd.Series([wrap.format(text)]))
    assert d.status.iloc[0] == NONSTANDARD and d.expected.iloc[0] == "2026-03-15"
    assert d.value.iloc[0] == pd.Timestamp("2026-03-15")


@pytest.mark.parametrize("form", DATE_FORMS)
@pytest.mark.parametrize("brk", BREAKS)
@pytest.mark.parametrize("where", ["leading", "trailing", "embedded", "spaced"])
def test_dates_with_a_line_break_anywhere_are_invalid(form, brk, where):
    text, _ = DATE_FORMS[form]
    value = {"leading": brk + text, "trailing": text + brk, "spaced": " " + text + brk + " ",
             "embedded": text[:5] + brk + text[5:]}[where]
    d = parse_date(pd.Series([value]))
    assert d.status.iloc[0] == INVALID and pd.isna(d.value.iloc[0]) and d.expected.iloc[0] is None, repr(value)


@pytest.mark.parametrize("form", DATE_FORMS)
def test_plain_date_forms_keep_their_status(form):
    text, status = DATE_FORMS[form]
    assert parse_date(pd.Series([text])).status.iloc[0] == status


@pytest.mark.parametrize("value", ["\n", " \n ", "\r\n\t", "\u2028"])
def test_only_whitespace_including_line_breaks_is_empty(value):
    assert parse_date(pd.Series([value])).status.iloc[0] == EMPTY
    assert parse_number(pd.Series([value])).status.iloc[0] == EMPTY


@pytest.mark.parametrize("value,status", [(" 12 ", NONSTANDARD), ("\t₹1,299.00", NONSTANDARD), ("₹ 1,299", NONSTANDARD),
                                          ("12\n", INVALID), ("\n12", INVALID), ("1\n2", INVALID),
                                          ("₹1,299\r\n", INVALID), ("Rs.\n500", INVALID), ("1,234\u2028", INVALID)])
def test_numbers_follow_the_same_whitespace_policy(value, status):
    assert parse_number(pd.Series([value])).status.iloc[0] == status, repr(value)


def test_ambiguous_dates_stay_ambiguous_with_spaces_and_invalid_with_breaks():
    d = parse_date(pd.Series(["05/03/2026", " 05/03/2026 ", "05/03/2026\n"]))
    assert d.status.tolist() == [AMBIGUOUS, AMBIGUOUS, INVALID]
    assert d.value.isna().all()
