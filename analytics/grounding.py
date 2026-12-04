"""Deterministic grounding check (CP 3.3; docs/stage-3-kpi-catalogue.md §12, C-15).

``check_grounding(text, results)`` finds every numeric token in ``text`` and checks that it equals, after the
approved formatting, a value in one of ``results`` (the cited results: KPI result objects or dicts, or tool
envelopes from analytics.tools). It is a pure function: no file access, no randomness, no model.

Formats (decisions G-1 to G-5):
- money: exactly 2 decimals, with or without a currency marker (₹, Rs, Rs., INR); a value with no paisa may also be
  written without decimals (that is exact, not rounding); or scaled with a word (thousand/k, lakh/L, crore/Cr) and
  rounded to the 0-2 decimals the token shows. Whole-rupee rounding of a value that has paisa does not match;
- rates: value × 100 to exactly 1 decimal, with ``%`` or ``pp`` / ``percentage points``;
- counts: the exact integer;
- days: the integer when the value is a whole number of days, otherwise exactly 1 decimal;
- ratios: exactly 2 decimals.
An unsigned token may match a negative value (the text says "fell 5.2%"); an explicit sign must match the value's
sign. Unsupported scales (million, bn) and malformed digit grouping are unmatched. Western (1,234,567.89) and Indian
(12,34,567.89) grouping are both accepted.

Exempt (removed before tokenising): result IDs (kpi:/tool:), entity IDs (P0161, C000016, ...), ISO dates and date
ranges, YYYY-MM months, ISO weeks, written dates, quarter labels, ordinals (1st, 3rd), "top N", list markers at the
start of a line, and bare years inside the dataset window (taken from the cited results' periods).

Candidates are typed: each numeric leaf of a result gets a kind (money, rate, count, days, ratio) from the result's
unit and metric, or from the field name (``FIELD_KINDS``). A leaf with no kind is never a candidate; the tests run
every KPI and tool and require that every numeric leaf has one, so a new field cannot slip in untyped.

Citations (G-4): the supplied results are the citation set. A kpi:/tool: ID in the text that is not among them is an
unknown citation and makes the text not grounded.

SCOPE. The check verifies numerical support only: each number equals a value in the supplied results. It does not
establish that the sentence is semantically correct (a matched number may be attached to the wrong metric, period,
member or direction), nor that a cited result is relevant to the claim. "grounded: true" means "no unsupported
number", not "correct answer". Choosing the right results is enforced separately (CP 3.4) using what this check
returns: for each token, the result IDs and field paths it matched; per supplied result, the tokens it supported;
the supplied results that supported nothing; and unknown citations.
"""

import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from analytics.results import COUNT, FRACTION, FRACTIONS, INR, RATIO

MONEY, RATE, COUNT_KIND, DAYS, RATIO_KIND = "money", "rate", "count", "days", "ratio"
MAX_LISTED_MATCHES = 10

UNIT_KINDS = {INR: MONEY, FRACTION: RATE, FRACTIONS: RATE, COUNT: COUNT_KIND, "days": DAYS, RATIO: RATIO_KIND,
              "list + count": COUNT_KIND, "count / list": COUNT_KIND}

# Kind of a ranking row's "value", by the result's metric
METRIC_KINDS = {"net_realised_revenue": MONEY, "net_sales": MONEY, "units": COUNT_KIND, "shortfall": COUNT_KIND,
                "days_of_cover": DAYS, "customers": COUNT_KIND, "recency_days": DAYS, "returned_units": COUNT_KIND,
                "mom_change": MONEY, "amount": MONEY}

_MONEY_FIELDS = ("gross_sales", "discounts", "net_sales", "refunds", "net_realised_revenue", "avg_unit_price", "cogs",
                 "gross_profit", "realised_gross_profit", "restocked_cost", "flagged_amount", "flagged_expense_amount",
                 "marketing_spend", "min_amount", "net_realised_revenue_identified", "opex", "spend", "cac",
                 "cohort_revenue_30d", "mom_change", "previous_amount", "trailing_mean", "vs_trailing_change",
                 "net_realised_revenue_m", "net_realised_revenue_m_minus_1", "base", "current", "operating_profit")
_COUNT_FIELDS = ("orders", "units", "cogs_units", "core_units", "restockable_units", "defective_units_no_add_back",
                 "clicks", "impressions", "closing_stock", "reorder_point", "shortfall", "units_sold_28d",
                 "new_customers", "cohort_size", "records", "flagged_records", "excluded_signups_incomplete_window",
                 "unclassified_units", "min_orders", "orders_m", "orders_m_minus_1", "orders_r", "business_orders_r",
                 "rank", "members_total", "top_n", "count", "warnings", "checked", "failed", "not_checkable",
                 "blocking", "warning", "inactive_total", "inactive_listed", "inactive_cap", "buckets",
                 "returned_units", "default", "integer_range", "opening_stock", "units_received", "units_returned",
                 "units_sold", "stockout_days", "product_days", "products")
_DAYS_FIELDS = ("cover_threshold_days", "demand_window_days", "stockout_lookback_days", "inactive_after_days",
                "cohort_window_days", "min_history_days")
_RATE_FIELDS = ("growth_gap", "return_rate_gap", "min_fraction", "share_sum", "share", "g_b", "g_c", "r_b", "r_c",
                "mom_fraction", "vs_trailing_fraction", "percent_change")
_RATIO_FIELDS = ("mean_daily_units_sold",)
FIELD_KINDS = {**{k: MONEY for k in _MONEY_FIELDS}, **{k: COUNT_KIND for k in _COUNT_FIELDS},
               **{k: DAYS for k in _DAYS_FIELDS}, **{k: RATE for k in _RATE_FIELDS},
               **{k: RATIO_KIND for k in _RATIO_FIELDS}}
COUNT_SECTIONS = ("counts", "status_counts", "failed_by_severity", "checks", "flags_in_scope",
                  "approved_empty_values", "params", "request")
UNIT_SECTIONS = ("by_channel",)           # values in the result's own unit
MONEY_SECTIONS = ("by_category",)
VALUE_FIELDS = ("value", "change", "value_a", "value_b", "rounding", "sum_of_changes")


# ---------- typed harvest ----------

def _unit_kind(unit):
    return UNIT_KINDS.get(unit)


def _kind(context: dict, keys: tuple):
    """The kind of a numeric leaf, or None. ``keys`` are the dict keys from the unit context down to the leaf
    (list positions omitted); ``context`` is the innermost result-like dict (with a unit)."""
    if not keys:
        return None
    field = keys[-1]
    unit = context.get("unit") if context else None
    if "coverage" in keys or "quarantined_excluded" in keys or "undated_quarantined" in keys:
        if field == "readable_total":
            return COUNT_KIND if len(keys) >= 2 and keys[-2] == "quantity" else MONEY
        return COUNT_KIND
    if any(section in keys for section in COUNT_SECTIONS):
        if "params" in keys and field in FIELD_KINDS and FIELD_KINDS[field] != COUNT_KIND:
            return FIELD_KINDS[field]
        return COUNT_KIND
    if "points" in keys and field == "value":
        return _unit_kind(unit)
    if "rows" in keys and field == "value":
        metric = context.get("metric")
        return METRIC_KINDS.get(metric) or _unit_kind(_metric_unit(metric)) or _unit_kind(unit)
    if field == "percent_change":
        return RATE
    if field in VALUE_FIELDS and "rows" not in keys:
        return _unit_kind(unit)
    if len(keys) >= 2 and keys[-2] in UNIT_SECTIONS:
        return _unit_kind(unit)
    if len(keys) >= 2 and keys[-2] in MONEY_SECTIONS:
        return MONEY
    if keys[-2:-1] == ("organic_reported_separately",):
        return COUNT_KIND
    if field == "total":
        return COUNT_KIND if (context.get("params") or {}).get("metric") == "units" else MONEY
    return FIELD_KINDS.get(field)


def _metric_unit(metric):
    if not isinstance(metric, str):
        return None
    from analytics.catalogue import REGISTRY             # local import: grounding has no other catalogue need
    definition = REGISTRY.get(metric)
    return definition.unit if definition else None


def _as_dict(item):
    return item.to_dict() if hasattr(item, "to_dict") else item


def harvest(results) -> tuple[list, list, list]:
    """(candidates, citation_ids, top_ids). A candidate is (kind, value, result_id, path)."""
    candidates, ids, top_ids = [], [], []

    def add_id(value):
        if isinstance(value, str) and value not in ids:
            ids.append(value)

    def walk(node, path, unit_context, keys, current_id, top_id):
        if isinstance(node, dict):
            node_id = node.get("tool_id") or node.get("result_id")
            if isinstance(node_id, str):
                add_id(node_id)
                current_id = node_id
            for extra in ("result_id_a", "result_id_b"):
                add_id(node.get(extra)) if node.get(extra) else None
            if "unit" in node and ("kpi_id" in node or "result_id" in node):
                unit_context, keys = node, ()
            for key, value in node.items():
                walk(value, f"{path}.{key}" if path else str(key), unit_context, keys + (str(key),), current_id,
                     top_id)
        elif isinstance(node, list):
            for position, value in enumerate(node):
                walk(value, f"{path}[{position}]", unit_context, keys, current_id, top_id)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            if node != node:                                  # NaN
                return
            leaf_keys = tuple(k for k in keys if k not in ("result",))
            candidates.append((_kind(unit_context, leaf_keys), node, current_id, top_id, path))

    for item in results or ():
        item = _as_dict(item)
        if not isinstance(item, dict):
            raise TypeError("each cited result must be a result object or a dict")
        top_id = item.get("tool_id") or item.get("result_id")
        top_ids.append(top_id)
        walk(item, "", None, (), top_id, top_id)
    return candidates, ids, top_ids


def untyped_leaves(results) -> list:
    """Paths of numeric leaves that have no kind (used by the tests to keep the field table complete)."""
    return [c[4] for c in harvest(results)[0] if c[0] is None]


# ---------- exemptions ----------

_MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December|"
           "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec")
EXEMPT_PATTERNS = (
    ("result_id", re.compile(r"\b(?:kpi|tool):[0-9a-f]{16}\b")),
    ("entity_id", re.compile(r"\b[A-Z]{1,3}\d{3,}\b")),
    ("date", re.compile(r"\b\d{4}-\d{2}-\d{2}(?:\s*(?:\.\.|to|–|—)\s*\d{4}-\d{2}-\d{2})?\b")),
    ("week", re.compile(r"\b\d{4}-W\d{2}\b")),
    ("month", re.compile(r"\b\d{4}-\d{2}\b")),
    ("written_date", re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTHS})\b(?:,?\s+\d{{4}})?")),
    ("written_date", re.compile(rf"\b(?:{_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b")),
    ("written_date", re.compile(rf"\b(?:{_MONTHS})\s+\d{{4}}\b")),
    ("quarter", re.compile(r"\bQ[1-4](?:\s+\d{4})?\b")),
    ("ordinal", re.compile(r"\b\d+(?:st|nd|rd|th)\b")),
    ("top_n", re.compile(r"\b[Tt]op[\s-]+\d+\b")),
    ("list_marker", re.compile(r"(?m)^[ \t]*\d+[.)](?=\s)")),
)
_YEAR = re.compile(r"(?<![\w.,])(\d{4})(?![\w,]|\.\d)")


# ---------- tokens ----------

_SCALES = {"k": 1_000, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000, "l": 100_000,
           "crore": 10_000_000, "crores": 10_000_000, "cr": 10_000_000}
_UNSUPPORTED = ("million", "millions", "mn", "bn", "billion", "billions", "m")
TOKEN = re.compile(
    r"(?<![\w.])"
    r"(?P<sign>(?:(?<=^)|(?<=[\s(\[:=]))[-+])?"
    r"(?P<currency>₹|Rs\.?|INR)?\s?"
    r"(?P<sign2>[-+])?"
    r"(?P<number>\d+(?:,\d+)*(?:\.\d+)?)"
    r"(?:\s?(?P<suffix>%|pp\b|percentage\s+points?\b|percent\b|thousand\b|lakhs?\b|crores?\b|millions?\b|billions?\b"
    r"|mn\b|bn\b|Cr\b|cr\b|[kK]\b|L\b|M\b))?"
)
_PLAIN = re.compile(r"\d+(?:\.\d+)?")
_WESTERN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_INDIAN = re.compile(r"\d{1,2}(?:,\d{2})*,\d{3}(?:\.\d+)?")


def _normalise(text: str) -> str:
    """Same length as the input, so spans refer to the original text."""
    return (text.replace("−", "-").replace(" ", " ").replace(" ", " ").replace(" ", " ")
            .replace("–", "-") if text else "")


def _valid_grouping(number: str) -> bool:
    if "," not in number:
        return bool(_PLAIN.fullmatch(number))
    return bool(_WESTERN.fullmatch(number) or _INDIAN.fullmatch(number))


def _q(value: Decimal, places: int) -> Decimal:
    return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _decimal(value) -> Decimal | None:
    try:
        return Decimal(repr(float(value)))
    except (InvalidOperation, ValueError, OverflowError):
        return None


def _matches(token: dict, kind: str, value) -> bool:
    v = _decimal(value)
    if v is None:
        return False
    if token["explicit_sign"] == "-" and not v < 0:
        return False
    if token["explicit_sign"] == "+" and not v > 0:
        return False
    v, t, places = abs(v), token["magnitude"], token["places"]
    tkind = token["kind"]
    if kind == MONEY:
        if tkind == "scaled":
            return places <= 2 and _q(v / token["scale"], places) == t
        if tkind not in ("money", "plain"):
            return False
        if places == 2:
            return _q(v, 2) == t
        if places == 0 and tkind == "money":
            return _q(v, 2) == _q(v, 0) and _q(v, 0) == t          # a value with no paisa, written exactly
        return False
    if kind == RATE:
        return tkind in ("percent", "points") and places == 1 and _q(v * 100, 1) == t
    if tkind != "plain":
        return False
    if kind == COUNT_KIND:
        return places == 0 and v == _q(v, 0) and v == t
    if kind == DAYS:
        if v == _q(v, 0):
            return places == 0 and v == t
        return places == 1 and _q(v, 1) == t
    if kind == RATIO_KIND:
        return places == 2 and _q(v, 2) == t
    return False


def _token(match) -> dict:
    number = match.group("number")
    suffix = (match.group("suffix") or "").strip()
    suffix_key = re.sub(r"\s+", " ", suffix.lower())
    sign = match.group("sign") or match.group("sign2")
    token = {"text": match.group(0).strip(), "span": [match.start(), match.end()], "explicit_sign": sign,
             "problem": None, "scale": None}
    if not _valid_grouping(number):
        token.update(kind="malformed", problem="invalid digit grouping")
        return token
    magnitude = Decimal(number.replace(",", ""))
    token["magnitude"] = magnitude
    token["places"] = len(number.split(".")[1]) if "." in number else 0
    if suffix in ("%",) or suffix_key == "percent":
        token["kind"] = "percent"
    elif suffix_key in ("pp", "percentage point", "percentage points"):
        token["kind"] = "points"
    elif suffix_key in _UNSUPPORTED:
        token.update(kind="unsupported", problem=f"unsupported scale {suffix!r}")
    elif suffix_key in _SCALES:
        token.update(kind="scaled", scale=Decimal(_SCALES[suffix_key]))
    elif match.group("currency"):
        token["kind"] = "money"
    else:
        token["kind"] = "plain"
    return token


# ---------- the check ----------

def _window_years(results) -> set:
    years = set()

    def walk(node):
        if isinstance(node, dict):
            for key in ("start", "end"):
                value = node.get(key)
                if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                    years.add(value[:4])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for item in results or ():
        walk(_as_dict(item))
    return years


def check_grounding(text: str, results) -> dict:
    """Check every numeric token of ``text`` against the supplied (cited) results. See the module docstring,
    including SCOPE: numerical support only, not semantic correctness or relevance."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    results = [_as_dict(r) for r in (results or ())]
    candidates, ids, top_ids = harvest(results)
    work = _normalise(text)
    cited_in_text = []
    for match in EXEMPT_PATTERNS[0][1].finditer(work):
        if match.group(0) not in cited_in_text:
            cited_in_text.append(match.group(0))
    exempt = []

    def blank(span, reason):
        nonlocal work
        start, end = span
        exempt.append({"text": text[start:end], "span": [start, end], "reason": reason})
        work = work[:start] + " " * (end - start) + work[end:]

    for reason, pattern in EXEMPT_PATTERNS:
        for match in list(pattern.finditer(work)):
            blank(match.span(), reason)
    years = _window_years(results)
    for match in list(_YEAR.finditer(work)):
        before, after = work[:match.start(1)].rstrip(), work[match.end(1):].lstrip()
        if match.group(1) in years and not before.endswith(("₹", "Rs", "Rs.", "INR", "-", "+")) and \
                not after.startswith(("%", "pp", "percent")):
            blank(match.span(1), "year_in_window")

    typed = [c for c in candidates if c[0] is not None]
    tokens, unmatched = [], []
    used = {}
    for match in TOKEN.finditer(work):
        if not match.group("number"):
            continue
        token = _token(match)
        token["text"] = text[token["span"][0]:token["span"][1]].strip()
        found = []
        if token["problem"] is None:
            for kind, value, result_id, top_id, path in typed:
                if _matches(token, kind, value):
                    found.append({"result_id": result_id, "path": path, "kind": kind, "top": top_id})
        status = "matched" if found else "unmatched"
        for f in found:
            used.setdefault(f["top"], [])
            if token["text"] not in used[f["top"]]:
                used[f["top"]].append(token["text"])
        entry = {"text": token["text"], "span": token["span"], "kind": token["kind"], "status": status,
                 "match_count": len(found),
                 "matches": [{k: f[k] for k in ("result_id", "path", "kind")} for f in found[:MAX_LISTED_MATCHES]]}
        if token["problem"]:
            entry["problem"] = token["problem"]
        tokens.append(entry)
        if not found:
            unmatched.append(token["text"])
    unknown = [i for i in cited_in_text if i not in ids]
    exempt.sort(key=lambda e: e["span"])
    return {
        "grounded": not unmatched and not unknown,
        "tokens": tokens,
        "unmatched": unmatched,
        "unknown_citations": unknown,
        "cited_in_text": cited_in_text,
        "results_used": [{"id": top, "tokens": used[top]} for top in top_ids if top in used],
        "results_unused": [top for top in top_ids if top not in used],
        "exempt": exempt,
        "scope": "numerical support only: does not establish semantic correctness or the relevance of a cited "
                 "result to the claim",
    }
