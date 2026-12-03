"""Result objects returned by every KPI (docs/stage-3-kpi-catalogue.md §2).

KPIResult holds one value, SeriesResult values over time, RankingResult values by dimension, ordered.
Every result carries what is needed to audit it: KPI id, name, formula and unit from the catalogue; the period;
the normalised filters; status and reason; row and entity counts; coverage (what was excluded in its scope); and
the data fingerprint. ``result_id`` is deterministic: "kpi:" + the first 16 hex digits of SHA-256 over the
canonical JSON of {kpi_id, params, data_fingerprint}. It depends on the request and the data, never on values.

Stored values: money as computed (to the paisa), rates as unrounded fractions, counts as integers. Rounding
happens only for display (format_value).
"""

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date

OK, NOT_MATURE, INSUFFICIENT_DATA, UNDEFINED, INCOMPLETE_PERIOD = (
    "ok", "not_mature", "insufficient_data", "undefined", "incomplete_period")
STATUSES = (OK, NOT_MATURE, INSUFFICIENT_DATA, UNDEFINED, INCOMPLETE_PERIOD)

# Units, written exactly as in the catalogue tables
INR, COUNT, FRACTION, FRACTIONS, RATIO, RANKING = "₹", "count", "fraction", "fractions", "ratio", "ranking"


def json_safe(value):
    """Plain JSON types only: NaN and infinities become None, numpy scalars become Python numbers,
    dates become ISO text, tuples become lists."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, "item") and not isinstance(value, (int, float)):
        value = value.item()                               # numpy scalar
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else float(value)
    try:
        if value != value:                                 # pandas NA / NaT
            return None
    except TypeError:
        return None
    return str(value)


def canonical_json(obj) -> str:
    return json.dumps(json_safe(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def make_result_id(kpi_id: str, params: dict, data_fingerprint: dict) -> str:
    payload = canonical_json({"kpi_id": kpi_id, "params": params, "data_fingerprint": data_fingerprint})
    return "kpi:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class _Result:
    result_id: str
    kpi_id: str
    name: str
    formula: str
    unit: str
    period: dict
    filters: dict
    params: dict
    status: str
    reason: str | None
    counts: dict
    coverage: dict
    labels: tuple
    data_fingerprint: dict
    details: dict = field(default_factory=dict)

    result_type = "kpi"

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r}")

    def _common(self) -> dict:
        return {"result_type": self.result_type, "result_id": self.result_id, "kpi_id": self.kpi_id,
                "name": self.name, "formula": self.formula, "unit": self.unit, "period": self.period,
                "filters": self.filters, "params": self.params, "status": self.status, "reason": self.reason}

    def _tail(self) -> dict:
        return {"counts": self.counts, "details": self.details, "labels": list(self.labels),
                "coverage": self.coverage, "data_fingerprint": self.data_fingerprint}

    def to_dict(self) -> dict:
        raise NotImplementedError


@dataclass(frozen=True)
class KPIResult(_Result):
    value: float | int | None = None

    result_type = "kpi"

    def to_dict(self) -> dict:
        return json_safe({**self._common(), "value": self.value, **self._tail()})


@dataclass(frozen=True)
class SeriesResult(_Result):
    granularity: str = "month"
    points: tuple = ()          # dicts: period, value, status, reason, counts

    result_type = "series"

    def to_dict(self) -> dict:
        return json_safe({**self._common(), "granularity": self.granularity, "points": list(self.points),
                          **self._tail()})


@dataclass(frozen=True)
class RankingResult(_Result):
    dimension: str = ""
    metric: str = ""
    order: str = "desc"
    top_n: int | None = None
    members_total: int = 0
    rows: tuple = ()            # dicts: rank, member, value, share, counts (and extra fields per KPI)

    result_type = "ranking"

    def to_dict(self) -> dict:
        return json_safe({**self._common(), "dimension": self.dimension, "metric": self.metric,
                          "order": self.order, "top_n": self.top_n, "members_total": self.members_total,
                          "rows": list(self.rows), **self._tail()})


def format_value(value, unit: str) -> str:
    """Display form: money to 2 decimals, rates as percentages to 1 decimal, counts as integers."""
    if value is None:
        return "-"
    if unit == INR:
        return f"₹{value:,.2f}"
    if unit in (FRACTION, FRACTIONS):
        return f"{value * 100:.1f}%"
    if unit == COUNT:
        return f"{int(value):,}"
    return f"{value:,.2f}"
