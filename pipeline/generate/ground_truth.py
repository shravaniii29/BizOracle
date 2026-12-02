"""Ground truth: what was deliberately injected, and what it actually did.

This file is written only by the generator and read only by evaluation/.
It must never be loaded into PostgreSQL or read by the backend or agents.

Anomaly effects are *measured* from the clean simulation, never assumed:
- "baseline" vs "comparison" period values (e.g. March-April vs May-June);
- a counterfactual run with the same seed but no anomalies, which estimates
  how much each problem actually cost.

Revenue figures use the shared definitions and reporting convention in
core/metrics.py (refunds count in the period they are processed, including
refunds for sales from earlier periods). The headline comparison uses
net_realised_revenue.
"""

import json
from datetime import date
from pathlib import Path

import pandas as pd

from core.businesses import BusinessInfo
from core.metrics import OTHER_DEFINITIONS, PRIMARY_REVENUE_METRIC, REVENUE_DEFINITIONS, revenue_metrics
from core.paths import DATA_DIR
from pipeline.generate.anomalies import MarketingInefficiency, PriceIncrease, RestockDelay
from pipeline.generate.engine import SimulationResult
from pipeline.generate.specs import GeneratorConfig

GENERATOR_VERSION = "0.1.0"


def ground_truth_path(business_id: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / "ground_truth" / business_id / "ground_truth.json"


def _pct(new: float, old: float) -> float | None:
    return None if old == 0 else round((new - old) / old * 100, 1)


def _in_period(dates: pd.Series, period: tuple[date, date]) -> pd.Series:
    return (dates >= pd.Timestamp(period[0])) & (dates <= pd.Timestamp(period[1]))


def _comparison(base: dict, comp: dict, counterfactual: dict | None) -> dict:
    result = {
        "baseline": base,
        "comparison": comp,
        f"{PRIMARY_REVENUE_METRIC}_change_pct": _pct(comp[PRIMARY_REVENUE_METRIC], base[PRIMARY_REVENUE_METRIC]),
        "units_change_pct": _pct(comp["units"], base["units"]),
    }
    if counterfactual is not None:
        result["counterfactual_comparison"] = counterfactual
        result[f"{PRIMARY_REVENUE_METRIC}_impact_vs_counterfactual"] = round(
            comp[PRIMARY_REVENUE_METRIC] - counterfactual[PRIMARY_REVENUE_METRIC], 2)
        result[f"{PRIMARY_REVENUE_METRIC}_impact_vs_counterfactual_pct"] = _pct(
            comp[PRIMARY_REVENUE_METRIC], counterfactual[PRIMARY_REVENUE_METRIC])
    return result


def measure_effects(config: GeneratorConfig, actual: SimulationResult,
                    counterfactual: SimulationResult | None) -> dict:
    base_period, comp_period = config.baseline_period, config.comparison_period
    t = actual.tables

    def metrics(result: SimulationResult, period, **filters) -> dict:
        tables = result.tables
        return revenue_metrics(tables["sales"], tables["returns"], tables["products"],
                               config.business_id, period, **filters)

    def compare(**filters) -> dict:
        cf = metrics(counterfactual, comp_period, **filters) if counterfactual is not None else None
        return _comparison(metrics(actual, base_period, **filters), metrics(actual, comp_period, **filters), cf)

    overall = {"primary_revenue_metric": PRIMARY_REVENUE_METRIC,
               "definitions": {**REVENUE_DEFINITIONS, **OTHER_DEFINITIONS}, **compare()}

    inventory = t["inventory"].assign(date=pd.to_datetime(t["inventory"]["snapshot_date"]))
    marketing = t["marketing"].assign(date=pd.to_datetime(t["marketing"]["spend_date"]))
    expenses = t["expenses"].assign(date=pd.to_datetime(t["expenses"]["expense_date"]))
    lost = actual.lost_lines.assign(date=pd.to_datetime(actual.lost_lines["date"]))

    anomalies = []
    for anomaly in config.anomalies:
        entry = {"anomaly_id": anomaly.anomaly_id, "type": anomaly.type, "title": anomaly.title,
                 "start_date": anomaly.start.isoformat()}

        if isinstance(anomaly, PriceIncrease):
            cat = anomaly.category
            entry.update({
                "affected": {"category": cat},
                "configured": {"price_multiplier": anomaly.price_multiplier,
                               "price_elasticity": anomaly.price_elasticity},
                "measured": compare(category=cat),
                "causal_role": "revenue_driver",
                "expected_findings": {
                    "entities": [cat],
                    "signals": ["average unit price increased", "units sold decreased"],
                    "supported_conclusion": (f"The {cat} price increase from {anomaly.start.isoformat()} "
                                             f"is the likely driver of lower {cat} units sold."),
                },
            })

        elif isinstance(anomaly, RestockDelay):
            cat = anomaly.category
            delayed = actual.delayed_product_ids[anomaly.anomaly_id]
            inv = inventory[inventory["product_id"].isin(delayed)]
            lst = lost[lost["product_id"].isin(delayed)]
            measured = compare(category=cat)
            for label, period in (("baseline", base_period), ("comparison", comp_period)):
                measured[label]["delayed_products_stockout_day_share"] = round(
                    float(inv[_in_period(inv["date"], period)]["is_stockout"].mean()), 3)
                measured[label]["delayed_products_lost_sales_lines"] = int(
                    lst[_in_period(lst["date"], period)]["lost_lines"].sum())
            entry.update({
                "end_date": anomaly.end.isoformat(),
                "affected": {"category": cat, "product_ids": delayed},
                "configured": {"extra_lead_days": list(anomaly.extra_lead_days),
                               "top_n_products": anomaly.top_n_products},
                "measured": measured,
                "causal_role": "revenue_driver",
                "expected_findings": {
                    "entities": [cat] + delayed,
                    "signals": ["stockouts increased", "lost sales on best-selling products"],
                    "supported_conclusion": (f"Stockouts on top {cat} products, caused by delayed "
                                             f"restocking, reduced {cat} sales."),
                },
            })

        elif isinstance(anomaly, MarketingInefficiency):
            ch = anomaly.channel
            m = marketing[marketing["channel"] == ch]
            spend_b = float(m[_in_period(m["date"], base_period)]["spend"].sum())
            spend_c = float(m[_in_period(m["date"], comp_period)]["spend"].sum())
            clicks_b = int(m[_in_period(m["date"], base_period)]["clicks"].sum())
            clicks_c = int(m[_in_period(m["date"], comp_period)]["clicks"].sum())
            online = compare(channel="online")
            entry.update({
                "affected": {"channel": ch},
                "configured": {"spend_multiplier": anomaly.spend_multiplier,
                               "ctr_multiplier": round(anomaly.ctr_multiplier, 4)},
                "measured": {
                    "spend_baseline": round(spend_b, 2),
                    "spend_comparison": round(spend_c, 2),
                    "spend_change_pct": _pct(spend_c, spend_b),
                    "clicks_baseline": clicks_b,
                    "clicks_comparison": clicks_c,
                    "clicks_change_pct": _pct(clicks_c, clicks_b),
                    "cost_per_click_baseline": round(spend_b / clicks_b, 2) if clicks_b else None,
                    "cost_per_click_comparison": round(spend_c / clicks_c, 2) if clicks_c else None,
                    "online_channel": online,
                },
                "causal_role": "profit_driver_not_revenue_driver",
                "expected_findings": {
                    "entities": [ch],
                    "signals": ["marketing spend increased", "clicks did not increase",
                                "cost per click increased"],
                    "supported_conclusion": (f"Higher {ch} spend raised costs and reduced profit without "
                                             f"bringing more clicks; it does not explain the revenue decline."),
                    "unsupported_conclusions": [f"Increased {ch} spend caused the revenue decline."],
                },
            })
        anomalies.append(entry)

    utilities = expenses[expenses["category"] == "utilities"]
    confounders = [{
        "name": "seasonal_utilities",
        "description": ("Utilities are higher in May-June because of summer cooling. "
                        "This is normal seasonality, not a planted problem."),
        "utilities_baseline": round(float(utilities[_in_period(utilities["date"], base_period)]["amount"].sum()), 2),
        "utilities_comparison": round(float(utilities[_in_period(utilities["date"], comp_period)]["amount"].sum()), 2),
    }]
    return {"overall": overall, "anomalies": anomalies, "confounders": confounders}


def build_ground_truth(config: GeneratorConfig, business: BusinessInfo, seed: int, scale: float,
                       raw_files: dict, issues: list[dict], effects: dict) -> dict:
    by_type: dict[str, int] = {}
    for issue in issues:
        by_type[issue["type"]] = by_type.get(issue["type"], 0) + issue["count"]
    return {
        "business_id": business.business_id,
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "scale": scale,
        "currency": business.currency,
        "date_range": {"start": business.start_date.isoformat(), "end": business.end_date.isoformat()},
        "measurement_periods": {
            "baseline": [d.isoformat() for d in config.baseline_period],
            "comparison": [d.isoformat() for d in config.comparison_period],
        },
        "definitions": {
            "stockout_day": "a product-day whose closing_stock is 0",
            "lost_sales_line": "a demanded sales line that could not be fulfilled from available stock",
        },
        "raw_files": raw_files,
        "dq_issue_summary": by_type,
        "dq_issues": issues,
        "business_effects": effects,
    }


def write_ground_truth(ground_truth: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ground_truth, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
