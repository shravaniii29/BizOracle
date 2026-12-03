"""KPI report for one period and set of filters, as JSON (CP 3.1).

Usage (from the project root, after validation):
    python -m analytics.report --business fashion_retail --month 2026-05
    python -m analytics.report --business fashion_retail --week 2026-W20 --channel online
    python -m analytics.report --business fashion_retail --start 2026-03-01 --end 2026-04-30 --granularity month
    python -m analytics.report --business fashion_retail --month 2026-05 --output reports/may.json

Options: exactly one of --month, --week or --start/--end; filters --category, --subcategory, --product, --channel,
--payment-method (exact catalogue values; "unknown" selects an empty subcategory or payment method); --kpi ID
(repeatable; default: every KPI that accepts the filters); --granularity day|week|month adds series of the core
revenue KPIs; --top-n (1-50, default 10); --data-dir; --output FILE [--overwrite].

KPIs computed as of a date (inventory status, customer status; CP 3.2a) use the last day of the report period as
their as-of date, and are listed under "skipped" with the reason when that date is too early for them;
recency_days is never requested by default (it needs a customer_id). Expense KPIs that need exactly one calendar
month (CP 3.2b) are skipped with the reason for other periods; expense_to_revenue and operating_profit are returned
as undefined: month_granularity_required instead.

Output: one JSON document with no timestamps, so the same request on the same data gives identical bytes.
Without --output it is printed to standard output (UTF-8). --output writes UTF-8 and refuses any path inside the
data folder except data/analytics/, and refuses to replace an existing file unless --overwrite is given.

Reads only through analytics.data (which refuses unvalidated or changed data). Writes nothing else.
Exit codes: 0 success; 1 refused (data not trusted, invalid period, filter, KPI or output path); 2 usage error.
"""

import argparse
import json
import sys
from pathlib import Path

from analytics import periods as P
from analytics.catalogue import (REFUSE, REGISTRY, InvalidRequestError, UnknownKPIError, compute, compute_series,
                                 earliest_as_of, get_definition, is_calendar_month)
from analytics.data import AnalyticsInputError, load_dataset
from analytics.kpis import CORE_KPIS
from core.paths import DATA_DIR

EXIT_OK, EXIT_REFUSED = 0, 1
SEPARATE = ("underperforming_categories",)
NEEDS_PARAMETER = {"recency_days": "needs a customer_id"}      # never requested by default


class OutputPathError(ValueError):
    """The requested output file is not allowed or already exists."""


def _default_requests(filters: dict, period: P.Period, top_n: int) -> tuple[list, list]:
    """(requests, skipped): every KPI that accepts the filters, with default parameters."""
    requests, skipped = [], []
    keys = set(filters)
    for kpi_id, definition in REGISTRY.items():
        if kpi_id in SEPARATE:
            continue
        if not keys <= set(definition.dimensions):
            skipped.append({"kpi_id": kpi_id, "reason": "does not accept the filters " + ", ".join(sorted(keys))})
            continue
        if kpi_id == "revenue_growth" and period.granularity == P.RANGE:
            skipped.append({"kpi_id": kpi_id, "reason": "growth needs a month, ISO week or day period"})
            continue
        if kpi_id in NEEDS_PARAMETER:
            skipped.append({"kpi_id": kpi_id, "reason": NEEDS_PARAMETER[kpi_id]})
            continue
        if definition.month_only == REFUSE and not is_calendar_month(period):
            skipped.append({"kpi_id": kpi_id, "reason": "needs a period that is exactly one calendar month"})
            continue
        if kpi_id == "top_products":
            requests.append((kpi_id, {"dimension": "product_id", "top_n": top_n}))
            requests.append((kpi_id, {"dimension": "category", "top_n": 50}))     # every category
        elif kpi_id == "revenue_share":
            for dimension in ("category", "channel"):
                if dimension not in keys:
                    requests.append((kpi_id, {"dimension": dimension}))
        else:
            requests.append((kpi_id, {}))
    return requests, skipped


def build_report(ds, period: P.Period, filters: dict | None = None, kpis: list | None = None,
                 granularity: str | None = None, top_n: int = 10) -> dict:
    filters = dict(sorted((filters or {}).items()))
    if kpis:
        requests, skipped = [], []
        for kpi_id in kpis:
            get_definition(kpi_id)
            params = {"top_n": top_n} if kpi_id == "top_products" else {}
            requests.append((kpi_id, params))
    else:
        requests, skipped = _default_requests(filters, period, top_n)
    results = []
    for kpi_id, params in requests:
        if kpi_id in SEPARATE:
            continue
        definition = get_definition(kpi_id)
        kpi_period = period
        if definition.as_of:                                # as-of KPIs: the report period's last day (CP 3.2a)
            kpi_period = P.day(period.end, ds.window)
            if kpi_period.start < earliest_as_of(definition, ds):
                if kpis:
                    raise InvalidRequestError(f"{kpi_id} needs as_of on or after "
                                              f"{earliest_as_of(definition, ds).isoformat()}")
                skipped.append({"kpi_id": kpi_id, "reason": "needs as_of on or after "
                                f"{earliest_as_of(definition, ds).isoformat()}"})
                continue
        results.append(compute(ds, kpi_id, kpi_period, filters, **params).to_dict())
    series = []
    if granularity is not None:
        if granularity not in P.GRANULARITIES:
            raise InvalidRequestError(f"unknown granularity {granularity!r}")
        series = [compute_series(ds, kpi_id, period, granularity, filters).to_dict() for kpi_id in CORE_KPIS]
    report = {
        "report_type": "kpi_report",
        "business_id": ds.business_id,
        "contract_version": ds.contract_version,
        "validation_gate": ds.gate,
        "data_fingerprint": ds.fingerprint,
        "period": period.to_dict(),
        "filters": filters,
        "results": results,
        "series": series,
        "skipped": skipped,
    }
    if not kpis or "underperforming_categories" in kpis:
        window = P.make_range(ds.window[0], ds.window[1], ds.window)
        report["underperforming_categories"] = compute(ds, "underperforming_categories", window).to_dict()
    return report


def to_json(document: dict) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def check_output_path(path: Path, data_dir: Path, overwrite: bool) -> Path:
    """Refuse paths inside the data folder (except data/analytics/) and existing files without overwrite."""
    target = Path(path).resolve()
    data_root = Path(data_dir).resolve()
    allowed = data_root / "analytics"
    inside_data = target == data_root or data_root in target.parents
    if inside_data and not (allowed in target.parents):
        raise OutputPathError(f"refusing to write inside the data folder ({target}); only {allowed} is allowed")
    if target.is_dir():
        raise OutputPathError(f"{target} is a folder")
    if target.exists() and not overwrite:
        raise OutputPathError(f"{target} exists; use --overwrite to replace it")
    return target


def write_json_output(document: dict, path: Path, data_dir: Path, overwrite: bool) -> Path:
    target = check_output_path(path, data_dir, overwrite)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(to_json(document), encoding="utf-8", newline="\n")
    return target


def print_json(document: dict) -> None:
    data = to_json(document).encode("utf-8")
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None:
        sys.stdout.flush()
        buffer.write(data)
        buffer.flush()
    else:
        sys.stdout.write(data.decode("utf-8"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m analytics.report",
                                     description="KPI report as JSON for one period and set of filters.")
    parser.add_argument("--business", required=True)
    parser.add_argument("--month")
    parser.add_argument("--week")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--category")
    parser.add_argument("--subcategory")
    parser.add_argument("--product", dest="product_id")
    parser.add_argument("--channel")
    parser.add_argument("--payment-method", dest="payment_method")
    parser.add_argument("--kpi", action="append", dest="kpis")
    parser.add_argument("--granularity", choices=P.GRANULARITIES)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None, table_format=None) -> int:
    args = _parser().parse_args(argv)
    filters = {key: getattr(args, key) for key in ("category", "subcategory", "product_id", "channel",
                                                    "payment_method") if getattr(args, key) is not None}
    try:
        if args.output is not None:
            check_output_path(args.output, args.data_dir, args.overwrite)
        ds = load_dataset(args.business, args.data_dir, table_format)
        period = P.parse_period(ds.window, args.month, args.week, args.start, args.end)
        report = build_report(ds, period, filters, args.kpis, args.granularity, args.top_n)
        if args.output is not None:
            target = write_json_output(report, args.output, args.data_dir, args.overwrite)
            print(f"KPI report written to {target} ({len(report['results'])} results)")
        else:
            print_json(report)
    except (AnalyticsInputError, P.PeriodError, InvalidRequestError, UnknownKPIError, OutputPathError,
            ValueError) as error:
        print(f"Refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
