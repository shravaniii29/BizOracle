"""Train, evaluate and save both models, then write a readable report.

    .venv\\Scripts\\python.exe -m ml.training.train --business fashion_retail

Reads the verified marts and processed expenses (ml.data); never reads anything else. Writes:
    ml/artifacts/<business>/forecast/   model.json (XGBoost), model_card.json, evaluation.json, output.json
    ml/artifacts/<business>/anomalies/  <type>_iforest.joblib, model_card.json, evaluation.json, anomalies.json
    ml/artifacts/<business>/manifest.json   SHA-256 of every file, the data fingerprint and the data cutoff
    ml/eval/<business>-report.md            the evaluation in plain words
The new artifacts are written to a temporary folder first and swapped in only when everything succeeded; the
previous set is kept as <business>.previous. Single-threaded throughout (8 GB machines).
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from core.paths import DATA_DIR, PROJECT_ROOT
from ml import anomalies as an
from ml import forecasting as fc
from ml.data import load_inputs
from ml.features import (
    HORIZON,
    TARGET,
    business_day_features,
    category_day_features,
    forecast_frame,
    product_day_features,
)

ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
EVAL_DIR = PROJECT_ROOT / "ml" / "eval"
ARTIFACT_VERSION = "1.0.0"
CONTEXT_BEFORE, CONTEXT_AFTER = 14, 7


def _progress(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default) + "\n", encoding="utf-8")


def _default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()[:10]
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> dict:
    import sklearn
    out = {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
           "scikit-learn": sklearn.__version__}
    try:
        import xgboost
        out["xgboost"] = xgboost.__version__
    except ImportError:
        out["xgboost"] = None
    return out


def _round(x, digits=2):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), digits)


# ------------------------------------------------------------ forecasting

def train_forecast(inputs, factory, out_dir: Path, trained_at: str, grid=fc.GRID) -> dict:
    frame, features = forecast_frame(inputs.category_day, HORIZON)
    cutoff = frame.loc[~frame["is_future"], "date"].max()
    _progress(f"forecast: {len(frame)} category-day rows incl. {int(frame['is_future'].sum())} future; tuning")
    params, tuning = fc.tune(frame, features, factory, grid)
    _progress(f"forecast: chosen {params}; backtesting 8 weekly folds")
    preds, evaluation, test_blocks = fc.backtest(frame, features, factory, params)
    model, rows = fc.fit_final(frame, features, factory, params)
    future = fc.forecast(model, frame, features)
    version = f"forecast-{trained_at[:10]}-{inputs.data_fingerprint[:8]}"
    if hasattr(model, "save"):
        model.save(out_dir / "model.json")

    actuals = frame.loc[~frame["is_future"], ["date", "category", TARGET]].rename(columns={TARGET: "actual"})
    output = {
        "version": version, "cutoff": cutoff.date().isoformat(), "horizon": HORIZON, "target": TARGET,
        "unit": "₹", "categories": sorted(frame["category"].astype(str).unique().tolist()),
        "actuals": [{"date": d.date().isoformat(), "category": str(c), "actual": _round(v)}
                    for d, c, v in actuals.itertuples(index=False)],
        "backtest": [{"date": pd.Timestamp(r.date).date().isoformat(), "category": r.category, "fold": int(r.fold),
                      "origin": r.origin, "actual": _round(r.actual), "predicted": _round(r.xgboost),
                      "seasonal_naive": _round(r.seasonal_naive), "weekday_average": _round(r.weekday_average)}
                     for r in preds.itertuples(index=False)],
        "forecast": [{"date": pd.Timestamp(d).date().isoformat(), "category": c, "predicted": _round(v)}
                     for d, c, v in future.itertuples(index=False)],
    }
    card = {
        "model": "XGBoost regressor (native API), one global model across categories", "version": version,
        "artifact_version": ARTIFACT_VERSION, "trained_at": trained_at, "target": TARGET,
        "granularity": "category-day", "horizon_days": HORIZON, "cutoff": cutoff.date().isoformat(),
        "forecast_dates": [future["date"].min().date().isoformat(), future["date"].max().date().isoformat()],
        "training_window": [rows["date"].min().date().isoformat(), rows["date"].max().date().isoformat()],
        "training_rows": len(rows), "features": features, "params": {**fc.BASE_PARAMS, **params},
        "data_fingerprint": inputs.data_fingerprint, "packages": _versions(),
        "leakage_rule": f"every feature for date d uses data from d-{HORIZON} or earlier",
        "intervals": "none: not statistically supported with 181 days of data; backtest error is reported instead",
    }
    eval_out = {"test_blocks": test_blocks, "chosen_params": params, "tuning": tuning, "metrics": evaluation,
                "feature_importance": fc.feature_importance(model),
                "notes": [("Rolling-origin backtest: each 7-day block is predicted by a model trained only on "
                           "earlier days."),
                          ("R² at category-day level includes differences between categories; the business total R² "
                           "is the stricter measure.")]}
    _json(out_dir / "output.json", output)
    _json(out_dir / "model_card.json", card)
    _json(out_dir / "evaluation.json", eval_out)
    return {"card": card, "evaluation": eval_out}


# ------------------------------------------------------------ anomalies

def _context(frame: pd.DataFrame, record: dict) -> list:
    """The top metric and its reference for the entity, 14 days before to 7 days after the flagged day."""
    metric = record.get("metric")
    if not metric or metric not in frame:
        return []
    date = pd.Timestamp(record["date"])
    rows = frame[(frame["entity_id"].astype(str) == record["entity_id"])
                 & (frame["date"] >= date - pd.Timedelta(days=CONTEXT_BEFORE))
                 & (frame["date"] <= date + pd.Timedelta(days=CONTEXT_AFTER))]
    ref = f"ref_{metric}"
    return [{"date": d.date().isoformat(), "observed": _round(o, 4), "reference": _round(r, 4) if ref in rows else None}
            for d, o, r in zip(rows["date"], rows[metric], rows[ref] if ref in rows else [None] * len(rows))]


def gap_check(product_day: pd.DataFrame) -> dict:
    """How often inventory units_sold differs from units in the sales records (decides the gap feature)."""
    sold = pd.to_numeric(product_day["units_sold"], errors="coerce")
    known = sold.notna()
    differs = (sold[known] - product_day.loc[known, "units"].astype(float)) != 0
    return {"product_days_with_inventory": int(known.sum()), "differing": int(differs.sum()),
            "share_differing": float(differs.mean()) if known.any() else 0.0}


def train_anomalies(inputs, out_dir: Path, trained_at: str) -> dict:
    gap = gap_check(inputs.product_day)
    use_gap = gap["differing"] > 0
    _progress(f"anomalies: inventory/sales unit gap on {gap['differing']} of {gap['product_days_with_inventory']} "
              f"product-days -> gap feature {'used' if use_gap else 'dropped (always zero)'}")
    builders = {
        "business": lambda: business_day_features(inputs.business_day, inputs.variable_expenses),
        "category": lambda: category_day_features(inputs.category_day, inputs.product_day),
        "product": lambda: product_day_features(inputs.product_day, use_gap=use_gap),
    }
    all_records, evaluation, models = [], {}, {}
    for entity_type, build in builders.items():
        frame, z_cols, inputs_cols = build()
        _progress(f"anomalies: {entity_type}-day, {int(frame['scorable'].sum())} rows scored")
        result = an.run_model(frame, z_cols, inputs_cols, entity_type)
        for rec in result["records"]:
            rec["context"] = _context(frame, rec)
        all_records += result["records"]
        joblib.dump(result["model"], out_dir / f"{entity_type}_iforest.joblib")
        evaluation[entity_type] = result["evaluation"]
        models[entity_type] = {"features": z_cols, "inputs": inputs_cols,
                               "scored_window": [frame.loc[frame["scorable"], "date"].min().date().isoformat(),
                                                 frame["date"].max().date().isoformat()],
                               "candidate_rate": an.CANDIDATE_RATES[entity_type]}
        examples = sorted(result["records"], key=lambda r: -r["score"])[:5]
        evaluation[entity_type]["examples"] = [{k: r[k] for k in ("id", "entity_id", "date", "severity", "score",
                                                                  "max_abs_z", "explanation")} for r in examples]
    version = f"anomaly-{trained_at[:10]}-{inputs.data_fingerprint[:8]}"
    card = {"model": "Isolation Forest (scikit-learn), one per granularity", "version": version,
            "artifact_version": ARTIFACT_VERSION, "trained_at": trained_at, "data_fingerprint": inputs.data_fingerprint,
            "window": list(inputs.window), "params": an.IF_PARAMS, "seed": 0, "models": models,
            "rule": {"candidate": "score percentile above 1 - candidate_rate", "evidence_z": an.EVIDENCE_Z,
                     "severity": {lv: f">= {t}" for lv, t in an.SEVERITY_RULE}},
            "inventory_sales_gap": gap, "packages": _versions(),
            "disclaimer": ("Unsupervised scores, not verified labels. Severity measures statistical deviation from "
                           "the entity's own history, not confirmed financial or business impact.")}
    all_records.sort(key=lambda r: (r["date"], -r["score"]))
    _json(out_dir / "anomalies.json", {"version": version, "window": list(inputs.window), "items": all_records})
    _json(out_dir / "model_card.json", card)
    _json(out_dir / "evaluation.json", evaluation)
    return {"card": card, "evaluation": evaluation, "count": len(all_records)}


# ------------------------------------------------------------ report

def _metric_row(name, m):
    def f(x, pct=False):
        if x is None:
            return "n/a"
        return f"{x * 100:.1f}%" if pct else f"{x:,.0f}"
    r2 = "n/a" if m["r2"] is None else f"{m['r2']:.3f}"
    return f"| {name} | {f(m['mae'])} | {f(m['rmse'])} | {r2} | {f(m['wape'], True)} |"


def write_report(path: Path, business: str, forecast: dict, anomaly: dict, manifest: dict) -> None:
    fe, card = forecast["evaluation"], forecast["card"]
    lines = [f"# BizOracle ML evaluation — {business}", "",
             (f"Generated {manifest['created_at']}. Data window {manifest['window'][0]} to {manifest['window'][1]} "
              f"(data cutoff {manifest['cutoff']}). Data fingerprint `{manifest['data_fingerprint'][:16]}…`."), "",
             "## Forecast (XGBoost, daily net sales per category, 7 days ahead)", "",
             (f"Backtest blocks: {', '.join(f'{a}–{b}' for a, b in fe['test_blocks'])}. "
              f"Chosen parameters (on the 4 weeks before the backtest): `{fe['chosen_params']}`."), ""]
    for level, title in (("business_total", "Business total per day"), ("category_day", "All category-days")):
        lines += [f"**{title}**", "", "| Method | MAE (₹) | RMSE (₹) | R² | WAPE |", "|---|---|---|---|---|"]
        for method, label in (("xgboost", "XGBoost"), ("seasonal_naive", "Seasonal naive"),
                              ("weekday_average", "Weekday average (4 weeks)")):
            lines.append(_metric_row(label, fe["metrics"][level][method]))
        lines.append("")
    best = min(("xgboost", "seasonal_naive", "weekday_average"),
               key=lambda m: fe["metrics"]["business_total"][m]["mae"] or float("inf"))
    lines += [(f"Lowest business-total MAE: **{best.replace('_', ' ')}**. These are backtest results on six months "
               "of data; they do not establish accuracy for other periods."), "",
              (f"Forecast dates: {card['forecast_dates'][0]} to {card['forecast_dates'][1]}, the week after the data "
               "cutoff. No prediction intervals are given."), "",
              "## Anomaly detection (Isolation Forest)", "",
              ("Unsupervised scores, not verified labels. Severity measures statistical deviation (|robust z| ≥ 5 "
               "high, ≥ 4 medium, ≥ 3 low), not business impact."), "",
              ("| Model | Rows scored | Candidates | Without evidence | Flagged | High | Medium | Low "
               "| Seed stability (mean Jaccard) |"),
              "|---|---|---|---|---|---|---|---|---|"]
    for name, ev in anomaly["evaluation"].items():
        s = ev["by_severity"]
        lines.append(f"| {name}-day | {ev['rows_scored']:,} | {ev['candidates']:,} "
                     f"| {ev['candidates_without_evidence']:,} | {ev['flagged']:,} | {s['high']} | {s['medium']} "
                     f"| {s['low']} "
                     f"| {ev['stability']['mean_pairwise_jaccard']:.2f} |")
    lines += ["", "### Sensitivity (flagged rows by candidate rate)", ""]
    for name, ev in anomaly["evaluation"].items():
        cells = ", ".join(f"{s['rate'] * 100:g}% → {s['flagged']} (overlap {s['overlap_with_chosen_rate']:.2f})"
                          for s in ev["sensitivity"])
        lines.append(f"- {name}-day: {cells}")
    lines += ["", "### Most anomalous examples per model", ""]
    for name, ev in anomaly["evaluation"].items():
        lines.append(f"**{name}-day**")
        for ex in ev["examples"]:
            lines.append(f"- {ex['date']} · {ex['severity']} · score {ex['score']:.3f} · {ex['explanation']}")
        lines.append("")
    gap = anomaly["card"]["inventory_sales_gap"]
    lines += [(f"Inventory/sales unit gap: {gap['differing']:,} of {gap['product_days_with_inventory']:,} "
               "product-days differ."), ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------ main

def run(business: str, data_dir: Path = DATA_DIR, artifacts_dir: Path = ARTIFACTS_DIR, eval_dir: Path = EVAL_DIR,
        factory=None, inputs=None, grid=fc.GRID) -> dict:
    factory = factory or fc.xgb_factory
    trained_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    _progress(f"loading verified inputs for {business}")
    inputs = inputs or load_inputs(business, data_dir)
    target = Path(artifacts_dir) / business
    staging = Path(artifacts_dir) / f"{business}.tmp-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "forecast").mkdir(parents=True)
    (staging / "anomalies").mkdir(parents=True)
    try:
        forecast = train_forecast(inputs, factory, staging / "forecast", trained_at, grid)
        anomaly = train_anomalies(inputs, staging / "anomalies", trained_at)
        files = {str(p.relative_to(staging)).replace("\\", "/"): _sha256(p)
                 for p in sorted(staging.rglob("*")) if p.is_file()}
        manifest = {"business_id": business, "artifact_version": ARTIFACT_VERSION, "created_at": trained_at,
                    "data_fingerprint": inputs.data_fingerprint, "window": list(inputs.window),
                    "cutoff": inputs.window[1], "forecast_version": forecast["card"]["version"],
                    "anomaly_version": anomaly["card"]["version"], "files": files}
        _json(staging / "manifest.json", manifest)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    previous = Path(artifacts_dir) / f"{business}.previous"
    if target.exists():
        if previous.exists():
            shutil.rmtree(previous)
        target.rename(previous)
    staging.rename(target)
    Path(eval_dir).mkdir(parents=True, exist_ok=True)
    report = Path(eval_dir) / f"{business}-report.md"
    write_report(report, business, forecast, anomaly, manifest)
    _progress(f"done: artifacts in {target}, report {report}")
    return {"manifest": manifest, "forecast": forecast, "anomaly": anomaly, "report": str(report)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ml.training.train", description="Train and evaluate both models.")
    parser.add_argument("--business", default="fashion_retail")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    from analytics.marts import limit_native_threads
    limit_native_threads()
    run(args.business, args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
