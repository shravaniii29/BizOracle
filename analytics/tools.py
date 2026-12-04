"""The analytics tool contract (CP 3.3; docs/stage-3-kpi-catalogue.md §12 as amended by §15, C-14).

Eleven read-only tools over a verified AnalyticsDataset. Every number comes from analytics.catalogue.compute,
compute_series or the existing analytics.kpis helpers: nothing here defines a KPI, and no tool opens a file.

Two ways in:
- the tool functions (``get_kpi(ds, ...)`` and so on) validate their input and raise ToolRequestError (a subclass of
  the catalogue's InvalidRequestError), UnknownKPIError or PeriodError; nothing is reinterpreted;
- ``call_tool(ds, name, arguments)`` checks the arguments against the tool's schema (``list_tools()``) and returns
  either a result envelope ``{"ok": true, ...}`` or a structured error ``{"ok": false, "error": {...}}`` for a
  caller mistake. Any other exception is a bug and propagates.

Periods: ``start``/``end`` (ISO dates) are given their canonical form: a single day is a day period, an exact
calendar month a month period, an exact ISO week (Monday to Sunday) a week period, anything else an explicit range.
The dates covered are exactly the dates given; only the label changes, so a month asked as dates and as "2026-05"
gives the same result and the same result_id, and growth KPIs get the previous period they need.

Result IDs: KPI results keep their ``kpi:`` IDs (the same request as a direct compute call gives the same ID).
Each tool envelope also has a deterministic ``tool:`` ID over {tool, normalised request, data fingerprint digest},
and lists the ``kpi:`` IDs of every result inside it, so an answer can cite either.

Approved behaviour (CP 3.3 decisions): optional ``params`` on get_kpi, get_trend and rank (T-1); optional
``filters`` on compare_periods (T-2); get_trend refuses as-of and ranking KPIs (T-3); product rankings of costly
KPIs are allowed and slow (T-4: one compute call per product, about a minute for cogs over 405 products);
compare_periods breaks a change down by member for additive KPIs only, with values rounded to paisa (counts exact)
and a rounding line so the contributions sum exactly to the change (T-5).
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import timedelta
from decimal import ROUND_HALF_UP, Decimal

from analytics import periods as P
from analytics.catalogue import (REGISTRY, SERIES_KPIS, TOP_N_CAP, InvalidRequestError, UnknownKPIError, compute,
                                 compute_series, earliest_as_of, get_definition, is_calendar_month,
                                 normalise_filters, normalise_params, REFUSE, INACTIVE_LIST_CAP)
from analytics.data import FILTER_KEYS, UNKNOWN, scope_coverage
from analytics.kpis import CORE_KPIS, common_fields, core_by_member, growth
from analytics.results import COUNT, FRACTION, INR, OK, UNDEFINED, RankingResult, SeriesResult, canonical_json
from pipeline.quality.config import get_contract

TOOL_PREFIX = "tool:"
ATTRIBUTION_LABEL = "acquisition-channel attribution"
RANK_DIMENSIONS = FILTER_KEYS + ("acquisition_channel", "marketing_channel")
ADDITIVE_KPIS = ("gross_sales", "discounts", "net_sales", "refunds", "net_realised_revenue", "units",
                 "returned_units", "restockable_returned_units", "stockout_days", "cogs", "restocked_cost",
                 "gross_profit", "realised_gross_profit", "spend", "impressions", "clicks", "opex",
                 "marketing_spend")
MARKETING_EFFICIENCY_KPIS = ("ctr", "cpc", "attributed_cac", "cohort_revenue_30d")     # C-7
INVENTORY_STATUS_KPIS = ("below_reorder", "shortage_list", "days_of_cover")
CUSTOMER_ACTIVITY_KPIS = ("customer_status", "inactive_customers")
EXPENSE_CHANGE_KPIS = ("expense_change", "rising_expenses")
PAISA = Decimal("0.01")

# error types returned by call_tool
UNKNOWN_TOOL, UNKNOWN_KPI, INVALID_PARAMETER = "unknown_tool", "unknown_kpi", "invalid_parameter"
UNEXPECTED_PARAMETER, MISSING_PARAMETER, REFUSED = "unexpected_parameter", "missing_parameter", "refused"


class ToolRequestError(InvalidRequestError):
    """A tool request that is not valid, with the error type and the parameter concerned."""

    def __init__(self, message: str, error_type: str = INVALID_PARAMETER, parameter: str | None = None,
                 allowed=None):
        super().__init__(message)
        self.error_type, self.parameter, self.allowed = error_type, parameter, allowed


# ---------- shared validation ----------

def _period(ds, start, end, names=("start", "end")) -> P.Period:
    """The canonical period for an inclusive start and end date (see the module docstring)."""
    try:
        first = P.parse_date(start)
    except P.PeriodError as error:
        raise ToolRequestError(str(error), parameter=names[0]) from None
    try:
        last = P.parse_date(end)
    except P.PeriodError as error:
        raise ToolRequestError(str(error), parameter=names[1]) from None
    window = ds.window
    if first > last:
        raise ToolRequestError(f"{names[0]} {first} is after {names[1]} {last}", parameter=names[0])
    for name, value in zip(names, (first, last)):
        if not window[0] <= value <= window[1]:
            raise ToolRequestError(f"{name} {value} is outside the window {window[0]}..{window[1]}", parameter=name)
    if first == last:
        return P.day(first, window)
    if first.day == 1 and (first.year, first.month) == (last.year, last.month) and \
            (last + timedelta(days=1)).day == 1:
        return P.month(f"{first.year:04d}-{first.month:02d}", window)
    year, week, weekday = first.isocalendar()
    if weekday == 1 and last == first + timedelta(days=6):
        return P.iso_week(f"{year:04d}-W{week:02d}", window)
    return P.make_range(first, last, window)


def _period_label(ds, label, name: str) -> P.Period:
    """compare_periods: 'YYYY-MM', 'YYYY-Www', 'YYYY-MM-DD' or 'YYYY-MM-DD..YYYY-MM-DD'."""
    if not isinstance(label, str):
        raise ToolRequestError(f"{name} must be text", parameter=name)
    try:
        if ".." in label:
            first, last = label.split("..", 1)
            return _period(ds, first, last, (name, name))
        if P._WEEK.fullmatch(label):
            return P.iso_week(label, ds.window)
        if P._MONTH.fullmatch(label):
            return P.month(label, ds.window)
        return _period(ds, label, label, (name, name))
    except P.PeriodError as error:
        raise ToolRequestError(str(error), parameter=name) from None


def _definition(kpi_id):
    if not isinstance(kpi_id, str) or kpi_id not in REGISTRY:
        get_definition(kpi_id)                                 # raises UnknownKPIError with the known ids
    return REGISTRY[kpi_id]


def _filters(definition, filters, ds) -> dict:
    if filters is not None and not isinstance(filters, dict):
        raise ToolRequestError("filters must be an object", parameter="filters")
    try:
        return normalise_filters(definition, filters, ds)
    except InvalidRequestError as error:
        raise ToolRequestError(str(error), parameter="filters", allowed=list(definition.dimensions)) from None


def _params(definition, params, ds) -> dict:
    if params is not None and not isinstance(params, dict):
        raise ToolRequestError("params must be an object", parameter="params")
    try:
        return normalise_params(definition, dict(params or {}), ds)
    except InvalidRequestError as error:
        raise ToolRequestError(str(error), parameter="params", allowed=sorted(definition.params)) from None


def _check_period_rules(definition, period, ds, names=("start", "end")) -> None:
    """The catalogue's as-of and month-only rules, as structured refusals."""
    if definition.as_of:
        if period.start != period.end:
            raise ToolRequestError(f"{definition.kpi_id} is computed as of one date: give start equal to end",
                                   REFUSED, names[1])
        earliest = earliest_as_of(definition, ds)
        if period.start < earliest:
            raise ToolRequestError(f"{definition.kpi_id} needs as_of on or after {earliest.isoformat()}",
                                   REFUSED, names[0])
    if definition.month_only == REFUSE and not is_calendar_month(period):
        raise ToolRequestError(f"{definition.kpi_id} needs a period that is exactly one calendar month",
                               REFUSED, names[0])


def _top_n(value, cap: int = TOP_N_CAP) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= cap:
        raise ToolRequestError(f"top_n must be an integer from 1 to {cap}", parameter="top_n")
    return value


def _vocabulary(ds, key: str) -> tuple:
    if key in ds.vocabularies:
        return tuple(ds.vocabularies[key])
    return tuple(get_contract(ds.business_id).vocabularies[key].canonical)


def _members(ds, dimension: str, filters: dict) -> tuple:
    """Members of a dimension that can match the other filters (no impossible combinations)."""
    if dimension == "subcategory" and "category" in filters:
        return tuple(ds.subcategories_by_category.get(filters["category"], ())) + (UNKNOWN,)
    if dimension == "product_id" and ({"category", "subcategory"} & set(filters)):
        products = ds.table("products")
        keep = products["product_id"].notna()
        for key in ("category", "subcategory"):
            if key in filters:
                column = products[key].astype(object).where(products[key].notna(), UNKNOWN)
                keep &= column == filters[key]
        return tuple(sorted(products.loc[keep, "product_id"].astype(str)))
    return _vocabulary(ds, dimension)


# ---------- envelopes and IDs ----------

def _tool_id(tool: str, request: dict, ds) -> str:
    payload = canonical_json({"tool": tool, "request": request, "data_fingerprint": ds.fingerprint["digest"]})
    return TOOL_PREFIX + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _kpi_ids(obj, found: list) -> list:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.startswith("result_id") and isinstance(value, str) and value.startswith("kpi:") and \
                    value not in found:
                found.append(value)
            else:
                _kpi_ids(value, found)
    elif isinstance(obj, list):
        for value in obj:
            _kpi_ids(value, found)
    return found


def _envelope(tool: str, request: dict, result: dict, ds) -> dict:
    request = json.loads(canonical_json(request))
    return {"ok": True, "tool": tool, "tool_id": _tool_id(tool, request, ds), "request": request,
            "result": result, "result_ids": _kpi_ids(result, []), "data_fingerprint": ds.fingerprint["digest"]}


def _brief(result: dict) -> dict:
    """The fields of a KPI result needed to read a comparison or a table without the full object."""
    return {key: result.get(key) for key in ("result_id", "kpi_id", "unit", "period", "filters", "value", "status",
                                             "reason")}


# ---------- the tools ----------

def list_kpis(ds=None) -> dict:
    """Every catalogue KPI with its parameters (choices, defaults, required status) and period rules."""
    entries = []
    for kpi_id, d in REGISTRY.items():
        params = {name: {"choices": list(spec.choices) if spec.choices is not None else None,
                         "default": spec.default, "required": spec.required,
                         "integer_range": list(spec.integer_range) if spec.integer_range else None,
                         "validated": spec.validator is not None}
                  for name, spec in d.params.items()}
        entries.append({"kpi_id": kpi_id, "name": d.name, "formula": d.formula, "unit": d.unit, "kind": d.kind,
                        "family": d.family, "dimensions": list(d.dimensions), "params": params, "as_of": d.as_of,
                        "month_only": d.month_only, "min_history_days": d.min_history_days,
                        "labels": list(d.labels)})
    result = {"kpis": entries, "count": len(entries)}
    request = {}
    if ds is None:
        return {"ok": True, "tool": "list_kpis", "request": request, "result": result, "result_ids": []}
    return _envelope("list_kpis", request, result, ds)


def get_kpi(ds, kpi_id, start, end, filters=None, params=None) -> dict:
    """One KPI for a period: the catalogue result object, identical to a direct compute call."""
    definition = _definition(kpi_id)
    period = _period(ds, start, end)
    clean_filters = _filters(definition, filters, ds)
    clean_params = _params(definition, params, ds)
    _check_period_rules(definition, period, ds)
    result = compute(ds, kpi_id, period, clean_filters, **dict(params or {})).to_dict()
    request = {"kpi_id": kpi_id, "period": period.to_dict(), "filters": clean_filters, "params": clean_params}
    return _envelope("get_kpi", request, result, ds)


def get_trend(ds, kpi_id, start, end, granularity, filters=None, params=None) -> dict:
    """A KPI per day, ISO week or month. Partial buckets are flagged; as-of and ranking KPIs are refused (T-3)."""
    definition = _definition(kpi_id)
    period = _period(ds, start, end)
    if granularity not in P.GRANULARITIES:
        raise ToolRequestError(f"granularity must be one of {', '.join(P.GRANULARITIES)}", parameter="granularity",
                               allowed=list(P.GRANULARITIES))
    if definition.kind != "kpi":
        raise ToolRequestError(f"{kpi_id} is a ranking; get_trend takes single-value KPIs", REFUSED, "kpi_id")
    if definition.as_of:
        raise ToolRequestError(f"{kpi_id} is computed as of a date; get_trend does not take as-of KPIs (CP 3.3)",
                               REFUSED, "kpi_id")
    clean_filters = _filters(definition, filters, ds)
    clean_params = _params(definition, params, ds)
    buckets = P.buckets(period, granularity, ds.window)
    if definition.month_only == REFUSE and (granularity != P.MONTH or not all(map(is_calendar_month, buckets))):
        raise ToolRequestError(f"{kpi_id} needs whole calendar months: use granularity month and a range of "
                               "complete months", REFUSED, "granularity")
    if kpi_id in SERIES_KPIS:
        result = compute_series(ds, kpi_id, period, granularity, clean_filters).to_dict()
    else:
        result = trend_by_bucket(ds, definition, period, buckets, granularity, clean_filters,
                                 dict(params or {}), clean_params)
    request = {"kpi_id": kpi_id, "period": period.to_dict(), "granularity": granularity, "filters": clean_filters,
               "params": clean_params}
    return _envelope("get_trend", request, result, ds)


def trend_by_bucket(ds, definition, period, buckets, granularity, filters, params, clean_params) -> dict:
    """The general path: one compute call per bucket, each point carrying its own result_id."""
    points = []
    for bucket in buckets:
        r = compute(ds, definition.kpi_id, bucket, filters, **params)
        points.append({"period": bucket.to_dict(), "value": r.value, "status": r.status, "reason": r.reason,
                       "counts": r.counts, "result_id": r.result_id})
    fields = common_fields(ds, definition, period, filters, {"granularity": granularity, **clean_params})
    return SeriesResult(**fields, status=OK, reason=None, counts={"buckets": len(points)},
                        granularity=granularity, points=tuple(points)).to_dict()


def rank(ds, kpi_id, dimension, start, end, top_n=10, order="desc", filters=None, params=None) -> dict:
    """Members of a dimension ordered by a KPI. Members whose value is undefined are listed separately."""
    definition = _definition(kpi_id)
    if definition.kind != "kpi":
        raise ToolRequestError(f"{kpi_id} is already a ranking; use get_kpi", REFUSED, "kpi_id")
    if dimension not in RANK_DIMENSIONS or dimension not in definition.dimensions:
        raise ToolRequestError(f"{kpi_id} cannot be ranked by {dimension!r}", parameter="dimension",
                               allowed=[d for d in definition.dimensions if d in RANK_DIMENSIONS])
    period = _period(ds, start, end)
    top_n = _top_n(top_n)
    if order not in ("desc", "asc"):
        raise ToolRequestError("order must be desc or asc", parameter="order", allowed=["desc", "asc"])
    clean_filters = _filters(definition, filters, ds)
    if dimension in clean_filters:
        raise ToolRequestError(f"cannot rank by {dimension} and also filter on it", parameter="filters")
    clean_params = _params(definition, params, ds)
    _check_period_rules(definition, period, ds)
    members = _members(ds, dimension, clean_filters)
    values = member_values(ds, definition, period, clean_filters, dimension, members, dict(params or {}))
    defined = [m for m in members if values[m]["value"] is not None]
    undefined = [{"member": m, "status": values[m]["status"], "reason": values[m]["reason"]}
                 for m in members if values[m]["value"] is None]
    sign = -1 if order == "desc" else 1
    ordered = sorted(defined, key=lambda m: (sign * values[m]["value"], m))
    rows = []
    for position, member in enumerate(ordered[:top_n], start=1):
        row = {"rank": position, "member": member, "value": values[member]["value"], "share": None}
        if values[member].get("result_id"):
            row["result_id"] = values[member]["result_id"]
        rows.append(row)
    rank_params = {"tool": "rank", "dimension": dimension, "top_n": top_n, "order": order, **clean_params}
    fields = common_fields(ds, definition, period, clean_filters, rank_params)
    result = RankingResult(**fields, status=OK if defined else UNDEFINED,
                           reason=None if defined else "no_defined_member",
                           counts={"members": len(members), "defined": len(defined), "undefined": len(undefined)},
                           details={"undefined_members": undefined, "path": values["__path__"]},
                           dimension=dimension, metric=kpi_id, order=order, top_n=top_n,
                           members_total=len(members), rows=tuple(rows)).to_dict()
    request = {"kpi_id": kpi_id, "dimension": dimension, "period": period.to_dict(), "top_n": top_n, "order": order,
               "filters": clean_filters, "params": clean_params}
    return _envelope("rank", request, result, ds)


def member_values(ds, definition, period, filters, dimension, members, params) -> dict:
    """KPI value per member: core.metrics on member partitions for the core KPIs (fast path, proven equal to
    filtered calls), otherwise one compute call per member with the member as a filter."""
    out = {}
    if definition.kpi_id in CORE_KPIS and dimension in FILTER_KEYS:
        cores = core_by_member(ds, period, filters, dimension, members)
        for member in members:
            value = cores[member][definition.kpi_id]
            out[member] = {"value": value, "status": OK if value is not None else UNDEFINED,
                           "reason": None if value is not None else "no_units"}
        out["__path__"] = "core_by_member"
        return out
    for member in members:
        r = compute(ds, definition.kpi_id, period, {**filters, dimension: member}, **params)
        out[member] = {"value": r.value, "status": r.status, "reason": r.reason, "result_id": r.result_id}
    out["__path__"] = "compute_per_member"
    return out


def _exact(value, unit: str):
    """Values used in change arithmetic: money as paisa Decimals, counts as ints, others unchanged."""
    if value is None:
        return None
    if unit == INR:
        return Decimal(repr(float(value))).quantize(PAISA, rounding=ROUND_HALF_UP)
    if unit == COUNT:
        return int(value)
    return value


def _plain(value):
    return float(value) if isinstance(value, Decimal) else value


def compare_periods(ds, kpi_id, period_a, period_b, by=None, filters=None) -> dict:
    """Change of a KPI from period_a to period_b, with contributions by member for additive KPIs (T-5)."""
    definition = _definition(kpi_id)
    if definition.kind != "kpi":
        raise ToolRequestError(f"{kpi_id} is a ranking; compare_periods takes single-value KPIs", REFUSED, "kpi_id")
    required = [name for name, spec in definition.params.items() if spec.required]
    if required:
        raise ToolRequestError(f"{kpi_id} needs the parameter(s) {', '.join(required)}, which compare_periods does "
                               "not take", REFUSED, "kpi_id")
    a, b = _period_label(ds, period_a, "period_a"), _period_label(ds, period_b, "period_b")
    clean_filters = _filters(definition, filters, ds)
    for period, name in ((a, "period_a"), (b, "period_b")):
        _check_period_rules(definition, period, ds, (name, name))
    if by is not None:
        if definition.kpi_id not in ADDITIVE_KPIS:
            raise ToolRequestError(f"{kpi_id} is not additive across members, so its change cannot be split by "
                                   f"{by!r}; additive KPIs: {', '.join(ADDITIVE_KPIS)}", REFUSED, "by")
        if by not in RANK_DIMENSIONS or by not in definition.dimensions:
            raise ToolRequestError(f"{kpi_id} cannot be split by {by!r}", parameter="by",
                                   allowed=[d for d in definition.dimensions if d in RANK_DIMENSIONS])
        if by in clean_filters:
            raise ToolRequestError(f"cannot split by {by} and also filter on it", parameter="filters")
    result_a = compute(ds, kpi_id, a, clean_filters).to_dict()
    result_b = compute(ds, kpi_id, b, clean_filters).to_dict()
    unit = definition.unit
    value_a, value_b = _exact(result_a["value"], unit), _exact(result_b["value"], unit)
    change = None if value_a is None or value_b is None else value_b - value_a
    if unit == FRACTION:
        percent, percent_status, percent_reason = None, UNDEFINED, "rate_kpi_use_change_in_points"
    else:
        percent, percent_status, percent_reason = growth(_plain(value_b), _plain(value_a))
    out = {"kpi_id": kpi_id, "unit": unit, "period_a": _brief(result_a), "period_b": _brief(result_b),
           "change": _plain(change), "change_unit": "fraction (difference of rates)" if unit == FRACTION else unit,
           "percent_change": percent, "percent_change_status": percent_status, "percent_change_reason": percent_reason,
           "results": [result_a, result_b], "contributions": None}
    if by is not None:
        out["contributions"] = contributions(ds, definition, a, b, clean_filters, by, change)
    request = {"kpi_id": kpi_id, "period_a": a.to_dict(), "period_b": b.to_dict(), "by": by,
               "filters": clean_filters}
    return _envelope("compare_periods", request, out, ds)


def contributions(ds, definition, a, b, filters, by, change) -> dict:
    """Member changes (paisa or exact counts) plus a rounding line, summing exactly to the change."""
    unit = definition.unit
    members = _members(ds, by, filters)
    values_a = member_values(ds, definition, a, filters, by, members, {})
    values_b = member_values(ds, definition, b, filters, by, members, {})
    rows, total = [], (Decimal(0) if unit == INR else 0)
    for member in members:
        va, vb = _exact(values_a[member]["value"], unit), _exact(values_b[member]["value"], unit)
        if va is None or vb is None:
            raise RuntimeError(f"additive KPI {definition.kpi_id} has no value for member {member}")
        rows.append({"member": member, "value_a": _plain(va), "value_b": _plain(vb), "change": _plain(vb - va),
                     "result_id_a": values_a[member].get("result_id"),
                     "result_id_b": values_b[member].get("result_id")})
        total += vb - va
    if change is None:
        raise RuntimeError(f"{definition.kpi_id} has no change to split")
    rounding = change - total
    tolerance = PAISA * len(members) if unit == INR else 0
    if abs(rounding) > tolerance:
        raise RuntimeError(f"members of {by} do not add up to the total of {definition.kpi_id} "
                           f"(difference {rounding}): the partition is incomplete")
    rows.sort(key=lambda r: (-abs(r["change"]), r["member"]))
    for row in rows:
        if row["result_id_a"] is None:
            del row["result_id_a"], row["result_id_b"]
    return {"by": by, "members": rows, "rounding": _plain(rounding), "sum_of_changes": _plain(total + rounding),
            "path": values_a["__path__"],
            "note": "member changes are rounded to paisa (counts are exact); the rounding line makes them sum "
                    "exactly to the change"}


def underperforming_categories(ds) -> dict:
    """The §8 underperformer table, as of the data end."""
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    result = compute(ds, "underperforming_categories", window).to_dict()
    return _envelope("underperforming_categories", {}, result, ds)


def _as_of(ds, as_of) -> P.Period:
    value = ds.window[1].isoformat() if as_of is None else as_of
    return _period(ds, value, value, ("as_of", "as_of"))


def _composite(ds, kpis, period, filters=None, extra=None, names=("as_of", "as_of")) -> list:
    results = []
    for kpi_id in kpis:
        definition = REGISTRY[kpi_id]
        clean = _filters(definition, filters, ds)
        _check_period_rules(definition, period, ds, names)
        results.append(compute(ds, kpi_id, period, clean, **(extra or {}).get(kpi_id, {})).to_dict())
    return results


def inventory_status(ds, as_of=None, filters=None) -> dict:
    """below_reorder, shortage_list and days_of_cover as of a date (default: the data end, C-8)."""
    period = _as_of(ds, as_of)
    results = _composite(ds, INVENTORY_STATUS_KPIS, period, filters)
    request = {"as_of": period.start.isoformat(), "filters": results[0]["filters"]}
    return _envelope("inventory_status", request, {"as_of": period.start.isoformat(), "results": results}, ds)


def customer_activity(ds, as_of=None) -> dict:
    """Customer status counts and the inactive list (capped at 100, with the total), as of a date."""
    period = _as_of(ds, as_of)
    results = _composite(ds, CUSTOMER_ACTIVITY_KPIS, period,
                         extra={"inactive_customers": {"top_n": INACTIVE_LIST_CAP}})
    inactive = results[1]
    out = {"as_of": period.start.isoformat(), "status_counts": {r["member"]: r["value"] for r in results[0]["rows"]},
           "inactive_total": inactive["members_total"], "inactive_listed": len(inactive["rows"]),
           "inactive_cap": INACTIVE_LIST_CAP, "results": results}
    return _envelope("customer_activity", {"as_of": period.start.isoformat()}, out, ds)


def expense_changes(ds, month) -> dict:
    """expense_change and rising_expenses for one calendar month ('YYYY-MM')."""
    if not isinstance(month, str) or not P._MONTH.fullmatch(month):
        raise ToolRequestError("month must be YYYY-MM", parameter="month")
    try:
        period = P.month(month, ds.window)
    except P.PeriodError as error:
        raise ToolRequestError(str(error), parameter="month") from None
    if not period.complete:
        raise ToolRequestError(f"{month} is not wholly inside the window", REFUSED, "month")
    results = _composite(ds, EXPENSE_CHANGE_KPIS, period, names=("month", "month"))
    return _envelope("expense_changes", {"month": month}, {"month": month, "results": results}, ds)


def marketing_efficiency(ds, start, end) -> dict:
    """CTR, CPC, attributed CAC and 30-day cohort revenue, overall and per marketing channel (C-7).
    Acquisition-channel attribution, not return on ad spend."""
    period = _period(ds, start, end)
    channels = []
    results = []
    for channel in (None,) + _vocabulary(ds, "marketing_channel"):
        filters = {} if channel is None else {"marketing_channel": channel}
        row = {"channel": channel or "all"}
        for kpi_id in MARKETING_EFFICIENCY_KPIS:
            r = compute(ds, kpi_id, period, filters).to_dict()
            results.append(r)
            row[kpi_id] = _brief(r)
        channels.append(row)
    out = {"label": ATTRIBUTION_LABEL, "period": period.to_dict(), "channels": channels,
           "note": "Acquisition-channel attribution through the approved channel mapping (D-3). There is no "
                   "campaign-to-sale or click-to-sale link, so this is not a return on ad spend.",
           "results": results}
    return _envelope("marketing_efficiency", {"period": period.to_dict()}, out, ds)


def data_quality_context(ds, dataset=None, start=None, end=None) -> dict:
    """Validation gate, warnings and per-check results, plus quarantine, duplicate, approved-empty and flag
    coverage for one dataset (or all) over a period (default: the whole window)."""
    datasets = tuple(get_contract(ds.business_id).load_order)
    if dataset is not None and dataset not in datasets:
        raise ToolRequestError(f"unknown dataset {dataset!r}", parameter="dataset", allowed=list(datasets))
    if (start is None) != (end is None):
        raise ToolRequestError("give both start and end, or neither", MISSING_PARAMETER,
                               "end" if end is None else "start")
    if start is None:
        period = P.make_range(ds.window[0], ds.window[1], ds.window)
    else:
        period = _period(ds, start, end)
    tables = datasets if dataset is None else (dataset,)
    coverage = scope_coverage(ds, tables, period, {})
    validation = ds.validation
    out = {"business_id": ds.business_id, "contract_version": ds.contract_version, "validation_gate": ds.gate,
           "warnings": ds.warnings, "failed_by_severity": dict(validation.get("failed_by_severity", {})),
           "checks": {k: dict(v) for k, v in validation.get("checks", {}).items()},
           "datasets": list(tables), "period": period.to_dict(), "coverage": coverage,
           "data_fingerprint": ds.fingerprint["digest"]}
    request = {"dataset": dataset, "period": period.to_dict()}
    return _envelope("data_quality_context", request, out, ds)


# ---------- tool table and dispatcher ----------

@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict           # name -> {"type": ..., "required": bool, "default": ..., "enum": ..., "description"}
    function: object


def _p(kind, description, required=False, default=None, enum=None, minimum=None, maximum=None) -> dict:
    spec = {"type": kind, "description": description, "required": required}
    if not required:
        spec["default"] = default
    if enum is not None:
        spec["enum"] = list(enum)
    if minimum is not None:
        spec["minimum"], spec["maximum"] = minimum, maximum
    return spec


_KPI = _p("string", "catalogue KPI id (see list_kpis)", True)
_START = _p("string", "first date, YYYY-MM-DD, inside the window", True)
_END = _p("string", "last date, YYYY-MM-DD, inside the window (equal to start for as-of KPIs)", True)
_FILTERS = _p("object", "filter key -> exact catalogue value; keys the KPI accepts only", default={})
_PARAMS = _p("object", "KPI parameters (see list_kpis); omitted ones take the catalogue default", default={})

TOOLS = {t.name: t for t in (
    ToolDefinition("list_kpis", "Catalogue KPIs with units, dimensions, parameters (choices, defaults, required) "
                   "and period rules", {}, list_kpis),
    ToolDefinition("get_kpi", "One KPI for a period (result object with coverage and result_id)",
                   {"kpi_id": _KPI, "start": _START, "end": _END, "filters": _FILTERS, "params": _PARAMS}, get_kpi),
    ToolDefinition("get_trend", "A KPI per day, ISO week or month; partial buckets flagged; as-of and ranking KPIs "
                   "refused", {"kpi_id": _KPI, "start": _START, "end": _END,
                               "granularity": _p("string", "bucket size", True, enum=P.GRANULARITIES),
                               "filters": _FILTERS, "params": _PARAMS}, get_trend),
    ToolDefinition("rank", "Members of a dimension ordered by a KPI (product rankings of cost KPIs are slow)",
                   {"kpi_id": _KPI, "dimension": _p("string", "a dimension the KPI accepts", True,
                                                    enum=RANK_DIMENSIONS),
                    "start": _START, "end": _END,
                    "top_n": _p("integer", "rows to return", default=10, minimum=1, maximum=TOP_N_CAP),
                    "order": _p("string", "desc or asc", default="desc", enum=("desc", "asc")),
                    "filters": _FILTERS, "params": _PARAMS}, rank),
    ToolDefinition("compare_periods", "Change of a KPI between two periods; contributions by member for additive "
                   "KPIs sum exactly to the change",
                   {"kpi_id": _KPI,
                    "period_a": _p("string", "YYYY-MM, YYYY-Www, YYYY-MM-DD or YYYY-MM-DD..YYYY-MM-DD", True),
                    "period_b": _p("string", "same forms as period_a", True),
                    "by": _p(["string", "null"], "dimension to split the change by (additive KPIs only)",
                             enum=RANK_DIMENSIONS + (None,)),
                    "filters": _FILTERS}, compare_periods),
    ToolDefinition("underperforming_categories", "The underperforming-category table (catalogue §8), as of the "
                   "data end", {}, underperforming_categories),
    ToolDefinition("inventory_status", "below_reorder, shortage_list and days_of_cover as of a date",
                   {"as_of": _p(["string", "null"], "YYYY-MM-DD; default the data end (2026-06-30)"),
                    "filters": _p("object", "category or product_id", default={})}, inventory_status),
    ToolDefinition("customer_activity", "Customer status counts and the inactive list (cap 100, with total)",
                   {"as_of": _p(["string", "null"], "YYYY-MM-DD; default the data end (2026-06-30)")},
                   customer_activity),
    ToolDefinition("expense_changes", "expense_change and rising_expenses for one calendar month",
                   {"month": _p("string", "YYYY-MM, wholly inside the window", True)}, expense_changes),
    ToolDefinition("marketing_efficiency", "CTR, CPC, attributed CAC and 30-day cohort revenue per marketing "
                   "channel (acquisition-channel attribution, not ROAS)",
                   {"start": _START, "end": _END}, marketing_efficiency),
    ToolDefinition("data_quality_context", "Validation gate, warnings, check results and coverage for a dataset "
                   "and period", {"dataset": _p(["string", "null"], "one dataset, or all"),
                                  "start": _p(["string", "null"], "YYYY-MM-DD, with end; default the window"),
                                  "end": _p(["string", "null"], "YYYY-MM-DD, with start")}, data_quality_context),
)}


def list_tools() -> list:
    """Schemas of the tools, for binding (CP 3.4)."""
    return [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in TOOLS.values()]


_TYPES = {"string": str, "integer": int, "object": dict, "null": type(None)}


def _type_ok(value, kind) -> bool:
    kinds = kind if isinstance(kind, list) else [kind]
    if isinstance(value, bool):
        return False
    return any(isinstance(value, _TYPES[k]) for k in kinds)


def _error(tool, error_type, message, parameter=None, allowed=None) -> dict:
    error = {"type": error_type, "message": message, "parameter": parameter}
    if allowed is not None:
        error["allowed"] = list(allowed)
    return {"ok": False, "tool": tool, "error": error}


def call_tool(ds, name, arguments=None) -> dict:
    """Run a tool by name. Caller mistakes come back as {"ok": false, "error": {...}}; bugs propagate."""
    if name not in TOOLS:
        return _error(name, UNKNOWN_TOOL, f"unknown tool {name!r}", allowed=list(TOOLS))
    tool = TOOLS[name]
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return _error(name, INVALID_PARAMETER, "arguments must be an object")
    for key in sorted(arguments):
        if key not in tool.parameters:
            return _error(name, UNEXPECTED_PARAMETER, f"{name} has no parameter {key!r}", key,
                          allowed=list(tool.parameters))
    for key, spec in tool.parameters.items():
        if spec["required"] and key not in arguments:
            return _error(name, MISSING_PARAMETER, f"{name} needs the parameter {key!r}", key)
        if key in arguments and not _type_ok(arguments[key], spec["type"]):
            return _error(name, INVALID_PARAMETER, f"{key} must be of type {spec['type']}", key)
        if key in arguments and "enum" in spec and arguments[key] not in spec["enum"]:
            return _error(name, INVALID_PARAMETER, f"invalid {key} {arguments[key]!r}", key, allowed=spec["enum"])
    try:
        if name == "list_kpis":
            return list_kpis(ds)
        return tool.function(ds, **arguments)
    except ToolRequestError as error:
        return _error(name, error.error_type, str(error), error.parameter, error.allowed)
    except UnknownKPIError as error:
        return _error(name, UNKNOWN_KPI, str(error.args[0]) if error.args else "unknown KPI", "kpi_id")
    except P.PeriodError as error:
        return _error(name, INVALID_PARAMETER, str(error))
    except InvalidRequestError as error:
        return _error(name, REFUSED, str(error))
