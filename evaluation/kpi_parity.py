"""KPI parity against the answer key (CP 3.1, roadmap R-3). DIAGNOSTIC ONLY.

Usage (from the project root, once, after the CP 3.1 KPI code is frozen):
    python -m evaluation.kpi_parity --business fashion_retail [--output FILE [--overwrite]]

Compares the analytics revenue figures with the answer key's overall revenue figures for the key's two
measurement periods (baseline and comparison): gross_sales, discounts, net_sales, refunds, net_realised_revenue,
and the percentage change of net_realised_revenue. The key is read ONLY through evaluation.answer_key, at run time.
Analytics figures come through the normal path (analytics.data.load_dataset and analytics.catalogue.compute).

The key describes the clean simulated data; analytics sees the processed data, from which quarantined records are
excluded. Each difference is therefore shown next to the quarantine coverage of the same scope and classified:
- exact: |difference| <= 0.01;
- explained: the key is higher (excluded records) and the difference is no larger than the readable amount of the
  excluded quarantined records in scope plus the amount of quarantined records with no placeable date;
  net_realised_revenue (net_sales - refunds) is explained when both of its parts are exact or explained, and the
  percentage change when both periods' net_realised_revenue are;
- unexplained: otherwise;
- not_comparable: the key has no such figure.
There is no pass/fail threshold, and these results are never used to change a KPI (P-15, D-12).
"""

import argparse
import sys
from pathlib import Path

from analytics import periods as P
from analytics.catalogue import compute
from analytics.data import AnalyticsInputError, load_dataset
from analytics.report import OutputPathError, print_json, write_json_output
from core.paths import DATA_DIR
from evaluation.answer_key import load_answer_key

METRICS = ("gross_sales", "discounts", "net_sales", "refunds", "net_realised_revenue")
LABELS = ("baseline", "comparison")
TOLERANCE = 0.01
EXACT, EXPLAINED, UNEXPLAINED, NOT_COMPARABLE = "exact", "explained", "unexplained", "not_comparable"
# metric -> (dataset, quarantine measure) used to bound the difference
_BOUND = {"gross_sales": ("sales", "gross"), "discounts": ("sales", "discount_amount"),
          "net_sales": ("sales", "net_amount"), "refunds": ("returns", "refund_amount")}


def _excluded_amount(coverage: dict, dataset: str, measure: str) -> float:
    dated = coverage["quarantined_excluded"].get(dataset, {}).get("amounts", {}).get(measure, {})
    undated = coverage["undated_quarantined"].get(dataset, {}).get("amounts", {}).get(measure, {})
    return round(dated.get("readable_total", 0.0) + undated.get("readable_total", 0.0), 2)


def _classify(key_value, analytics_value, bound) -> str:
    difference = key_value - analytics_value
    if abs(difference) <= TOLERANCE:
        return EXACT
    if difference > 0 and difference <= bound + TOLERANCE:
        return EXPLAINED
    return UNEXPLAINED


def _period_rows(ds, label: str, period, recorded: dict) -> list:
    rows, status_of = [], {}
    for metric in METRICS:
        result = compute(ds, metric, period)
        key_value = recorded.get(metric) if isinstance(recorded, dict) else None
        row = {"period": label, "metric": metric, "key": key_value, "analytics": result.value,
               "result_id": result.result_id}
        if key_value is None or result.value is None:
            row.update(difference=None, classification=NOT_COMPARABLE)
        else:
            row["difference"] = round(key_value - result.value, 2)
            if metric in _BOUND:
                bound = _excluded_amount(result.coverage, *_BOUND[metric])
                row["explanation_bound"] = bound
                row["classification"] = _classify(key_value, result.value, bound)
            else:
                parts = (status_of.get("net_sales"), status_of.get("refunds"))
                row["classification"] = (EXACT if abs(row["difference"]) <= TOLERANCE
                                         else EXPLAINED if all(p in (EXACT, EXPLAINED) for p in parts)
                                         else UNEXPLAINED)
        row["coverage"] = {"quarantined_excluded": result.coverage["quarantined_excluded"],
                           "undated_quarantined": result.coverage["undated_quarantined"],
                           "removed_exact_duplicates": result.coverage["removed_exact_duplicates"]}
        status_of[metric] = row["classification"]
        rows.append(row)
    return rows


def kpi_parity(business_id: str, data_dir: Path = DATA_DIR, table_format=None) -> dict:
    key = load_answer_key(business_id, data_dir)
    ds = load_dataset(business_id, data_dir, table_format)
    periods = key.get("measurement_periods", {}) if isinstance(key, dict) else {}
    overall = key.get("business_effects", {}).get("overall", {}) if isinstance(key, dict) else {}
    rows, nrr = [], {}
    for label in LABELS:
        bounds = periods.get(label)
        if not bounds or len(bounds) != 2:
            rows.append({"period": label, "metric": None, "classification": NOT_COMPARABLE,
                         "detail": "the key has no such measurement period"})
            continue
        period = P.make_range(bounds[0], bounds[1], ds.window)
        period_rows = _period_rows(ds, label, period, overall.get(label, {}))
        nrr[label] = next(r for r in period_rows if r["metric"] == "net_realised_revenue")
        rows += period_rows
    change = {"metric": "net_realised_revenue_change_pct", "key": overall.get("net_realised_revenue_change_pct")}
    if len(nrr) == 2 and nrr["baseline"]["analytics"]:
        base, comp = nrr["baseline"]["analytics"], nrr["comparison"]["analytics"]
        change["analytics"] = round((comp - base) / base * 100, 1)
    else:
        change["analytics"] = None
    if change["key"] is None or change["analytics"] is None:
        change["classification"] = NOT_COMPARABLE
    else:
        change["difference"] = round(change["key"] - change["analytics"], 1)
        parts = [nrr[label]["classification"] for label in LABELS]
        change["classification"] = (EXACT if change["difference"] == 0
                                    else EXPLAINED if all(p in (EXACT, EXPLAINED) for p in parts) else UNEXPLAINED)
    rows.append(change)
    summary = {}
    for row in rows:
        summary[row["classification"]] = summary.get(row["classification"], 0) + 1
    return {
        "report_type": "kpi_parity",
        "business_id": business_id,
        "diagnostic_only": True,
        "note": "No pass/fail threshold; never used to change a KPI (P-15).",
        "data_fingerprint": ds.fingerprint,
        "periods": {label: periods.get(label) for label in LABELS},
        "rows": rows,
        "summary": dict(sorted(summary.items())),
    }


def _print_table(report: dict) -> None:
    print(f"KPI parity (diagnostic) - {report['business_id']}")
    print(f"{'period':<12}{'metric':<34}{'key':>18}{'analytics':>18}{'difference':>14}  classification")
    for row in report["rows"]:
        def fmt(v):
            return "-" if v is None else f"{v:,.2f}"
        print(f"{str(row.get('period') or ''):<12}{str(row.get('metric') or ''):<34}{fmt(row.get('key')):>18}"
              f"{fmt(row.get('analytics')):>18}{fmt(row.get('difference')):>14}  {row['classification']}")
    print(f"Summary: {report['summary']}")


def main(argv: list[str] | None = None, table_format=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.kpi_parity",
                                     description="Diagnostic KPI parity against the answer key.")
    parser.add_argument("--business", required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--json", action="store_true", help="print the full JSON instead of the table")
    args = parser.parse_args(argv)
    try:
        report = kpi_parity(args.business, args.data_dir, table_format)
        if args.output is not None:
            target = write_json_output(report, args.output, args.data_dir, args.overwrite)
            print(f"Parity report written to {target}")
        if args.json:
            print_json(report)
        else:
            _print_table(report)
    except (AnalyticsInputError, OutputPathError, FileNotFoundError, ValueError) as error:
        print(f"Refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
