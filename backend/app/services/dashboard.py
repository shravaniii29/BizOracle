"""Dashboard data: every figure comes from the CP 3.3 analytics tools (analytics.tools.call_tool). No KPI is computed
here: this module only chooses which tool requests a dashboard view needs and returns the tool envelopes unchanged
({ok, tool, tool_id, request, result, result_ids, data_fingerprint}).

- A tool's structured error becomes ApiError (unknown KPI 404, any other caller mistake 422).
- Views with several KPI cards keep going when one card cannot be computed: the card says why (not_applicable when
  the KPI does not take a requested filter, otherwise the tool's message). The period and filters are checked first
  with net_sales, which accepts every filter, so an invalid request is still a 422 for the whole view.
- The dataset is verified and immutable while the process runs, so tool envelopes are cached (bounded LRU).
"""

import calendar
import json
import re
import threading
from collections import OrderedDict
from datetime import date, timedelta

from analytics.tools import call_tool
from backend.app.errors import ApiError

FILTER_KEYS = ("category", "subcategory", "channel", "payment_method")
SUMMARY_KPIS = ("net_sales", "net_realised_revenue", "orders", "aov", "units", "gross_margin", "refund_ratio",
                "active_customers", "new_customers")
CUSTOMER_KPIS = ("new_customers", "active_customers", "repeat_rate", "revenue_per_customer")
RETURN_KPIS = ("refund_ratio", "returned_units", "defective_rate", "return_reason_mix")
INVENTORY_KPIS = ("stockout_rate",)
EXPENSE_KPIS = ("expense_by_category", "opex")
CHECK_KPI = "net_sales"                 # accepts every filter: used to validate a view's period and filters
CACHE_SIZE = 512
_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def make_filters(category=None, subcategory=None, channel=None, payment_method=None) -> dict:
    """The filters a request gave (empty values are left out)."""
    values = {"category": category, "subcategory": subcategory, "channel": channel, "payment_method": payment_method}
    return {k: v.strip() for k, v in values.items() if isinstance(v, str) and v.strip()}


class DashboardService:
    def __init__(self, ds, cache_size: int = CACHE_SIZE):
        self.ds = ds
        self._cache, self._cache_size, self._lock = OrderedDict(), cache_size, threading.Lock()
        catalogue = self.tool("list_kpis", {})
        self._kpis = catalogue
        self._dimensions = {k["kpi_id"]: frozenset(k.get("dimensions") or ()) for k in catalogue["result"]["kpis"]}

    # ----- tool calls -----

    def tool(self, name: str, arguments: dict) -> dict:
        """One tool call through the validated dispatcher; ApiError for a caller mistake."""
        key = json.dumps([name, arguments], sort_keys=True, default=str)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        envelope = call_tool(self.ds, name, arguments)
        if not envelope.get("ok"):
            raise ApiError.from_tool(envelope.get("error"))
        with self._lock:
            self._cache[key] = envelope
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return envelope

    def window(self) -> tuple:
        start, end = self.ds.window
        return start.isoformat(), end.isoformat()

    def period(self, start=None, end=None) -> tuple:
        """The requested period, defaulting to the whole data window (the tools validate it)."""
        first, last = self.window()
        return (start or first), (end or last)

    def _check(self, start, end, filters) -> dict:
        args = {"kpi_id": CHECK_KPI, "start": start, "end": end}
        if filters:
            args["filters"] = filters
        return self.tool("get_kpi", args)

    def _card(self, kpi_id, start, end, filters, compare=False) -> dict:
        unsupported = sorted(set(filters) - self._dimensions.get(kpi_id, frozenset()))
        if unsupported:
            return {"kpi_id": kpi_id, "available": False, "reason": "not_applicable",
                    "message": f"{kpi_id} cannot be filtered by {', '.join(unsupported)}"}
        args = {"kpi_id": kpi_id, "start": start, "end": end}
        if filters:
            args["filters"] = filters
        try:
            card = {"kpi_id": kpi_id, "available": True, "data": self.tool("get_kpi", args)}
        except ApiError as error:
            return {"kpi_id": kpi_id, "available": False, "reason": error.type, "message": error.message}
        if compare:
            card["comparison"] = self._comparison(kpi_id, start, end, filters)
        return card

    def previous_period(self, start: str, end: str):
        """The period of the same length just before [start, end], or None if it starts before the data."""
        first = date.fromisoformat(self.window()[0])
        a, b = date.fromisoformat(start), date.fromisoformat(end)
        prev_end = a - timedelta(days=1)
        prev_start = prev_end - (b - a)
        if prev_start < first:
            return None
        return prev_start.isoformat(), prev_end.isoformat()

    def _comparison(self, kpi_id, start, end, filters) -> dict:
        previous = self.previous_period(start, end)
        if previous is None:
            return {"available": False, "reason": "no_previous_period",
                    "message": "the previous period of the same length starts before the data window"}
        args = {"kpi_id": kpi_id, "period_a": f"{previous[0]}..{previous[1]}", "period_b": f"{start}..{end}"}
        if filters:
            args["filters"] = filters
        try:
            return {"available": True, "data": self.tool("compare_periods", args)}
        except ApiError as error:
            return {"available": False, "reason": error.type, "message": error.message}

    def _cards(self, kpis, start, end, filters, compare=False) -> list:
        return [self._card(k, start, end, filters, compare) for k in kpis]

    # ----- views -----

    def meta(self) -> dict:
        ds = self.ds
        vocab = ds.vocabularies
        return {"business": {"business_id": ds.business_id, "name": getattr(ds.business, "name", ds.business_id)},
                "window": {"start": self.window()[0], "end": self.window()[1]},
                "data": {"gate": ds.gate, "warnings": ds.warnings, "contract_version": ds.contract_version,
                         "fingerprint": dict(ds.fingerprint)},
                "filters": {"category": list(vocab.get("category", ())),
                            "subcategory_by_category": {k: list(v) for k, v in ds.subcategories_by_category.items()},
                            "channel": list(vocab.get("channel", ())),
                            "payment_method": list(vocab.get("payment_method", ())),
                            "products": len(vocab.get("product_id", ()))},
                "granularities": ["day", "week", "month"],
                "kpis": self._kpis["result"]["kpis"]}

    def kpi(self, kpi_id, start=None, end=None, filters=None) -> dict:
        start, end = self.period(start, end)
        args = {"kpi_id": kpi_id, "start": start, "end": end}
        if filters:
            args["filters"] = filters
        return self.tool("get_kpi", args)

    def summary(self, start=None, end=None, filters=None) -> dict:
        start, end = self.period(start, end)
        filters = filters or {}
        self._check(start, end, filters)
        previous = self.previous_period(start, end)
        return {"period": {"start": start, "end": end}, "filters": filters,
                "previous_period": {"start": previous[0], "end": previous[1]} if previous else None,
                "cards": self._cards(SUMMARY_KPIS, start, end, filters, compare=True)}

    def trends(self, kpi_id="net_sales", granularity="week", start=None, end=None, filters=None) -> dict:
        start, end = self.period(start, end)
        args = {"kpi_id": kpi_id, "start": start, "end": end, "granularity": granularity}
        if filters:
            args["filters"] = filters
        return self.tool("get_trend", args)

    def categories(self, kpi_id="net_sales", start=None, end=None, filters=None) -> dict:
        start, end = self.period(start, end)
        filters = {k: v for k, v in (filters or {}).items() if k not in ("category", "subcategory")}
        args = {"kpi_id": kpi_id, "dimension": "category", "start": start, "end": end, "top_n": 50}
        if filters:
            args["filters"] = filters
        return {"ranking": self.tool("rank", args), "underperforming": self.tool("underperforming_categories", {})}

    def products(self, kpi_id="net_sales", top_n=10, order="desc", start=None, end=None, filters=None) -> dict:
        start, end = self.period(start, end)
        args = {"kpi_id": kpi_id, "dimension": "product_id", "start": start, "end": end, "top_n": top_n,
                "order": order}
        if filters:
            args["filters"] = filters
        return self.tool("rank", args)

    def customers(self, start=None, end=None, filters=None) -> dict:
        start, end = self.period(start, end)
        filters = filters or {}
        self._check(start, end, filters)
        return {"period": {"start": start, "end": end}, "activity": self.tool("customer_activity", {"as_of": end}),
                "cards": self._cards(CUSTOMER_KPIS, start, end, filters)}

    def inventory(self, start=None, end=None, filters=None) -> dict:
        start, end = self.period(start, end)
        filters = filters or {}
        self._check(start, end, filters)
        status_filters = {k: v for k, v in filters.items() if k in ("category", "subcategory")}
        args = {"as_of": end}
        if status_filters:
            args["filters"] = status_filters
        return {"period": {"start": start, "end": end}, "status": self.tool("inventory_status", args),
                "cards": self._cards(INVENTORY_KPIS, start, end, filters)}

    def returns(self, start=None, end=None, filters=None) -> dict:
        start, end = self.period(start, end)
        filters = filters or {}
        self._check(start, end, filters)
        return {"period": {"start": start, "end": end}, "cards": self._cards(RETURN_KPIS, start, end, filters)}

    def expenses(self, month=None, end=None) -> dict:
        """One calendar month: the requested month, else the month of `end`, else the last month of the data."""
        month = month or (end or self.window()[1])[:7]
        if not isinstance(month, str) or not _MONTH.match(month):
            raise ApiError(422, "invalid_parameter", "month must be YYYY-MM", "month")
        year, number = int(month[:4]), int(month[5:])
        start, last = f"{month}-01", f"{month}-{calendar.monthrange(year, number)[1]:02d}"
        return {"month": month, "changes": self.tool("expense_changes", {"month": month}),
                "cards": self._cards(EXPENSE_KPIS, start, last, {})}

    def marketing(self, start=None, end=None) -> dict:
        start, end = self.period(start, end)
        return self.tool("marketing_efficiency", {"start": start, "end": end})

    def data_quality(self, dataset=None, start=None, end=None) -> dict:
        args = {k: v for k, v in (("dataset", dataset), ("start", start), ("end", end)) if v}
        return self.tool("data_quality_context", args)
