"""Independent evaluation of the saved XGBoost forecast.

    python -m evaluation.forecasting.evaluate --business fashion_retail

Reads only the saved artifacts in ml/artifacts/<business>/ (nothing is trained, nothing in the project changes):
1. checks the SHA-256 of the forecast files against manifest.json;
2. checks the backtest structure for leakage: each fold's origin is the day before its first predicted date, folds
   are consecutive non-overlapping 7-day blocks, and no predicted date is after the data cutoff;
3. recomputes MAE, RMSE, R², WAPE, bias and MAPE (when valid) from the stored backtest predictions for XGBoost and
   the two baselines, at three levels: business total per day, all category-days, and each category;
4. compares them with the metrics the training run reported (forecast/evaluation.json);
5. writes evaluation/results/forecasting.md and forecasting.json.

The stored predictions are rounded to the paisa, so agreement with the training report is checked within rounding.
Standard library only; no dependency on the production ML code.
"""

import argparse
import datetime as dt
import hashlib
import itertools
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

from evaluation.forecasting.metrics import forecast_metrics, same

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METHODS = {"xgboost": "predicted", "seasonal_naive": "seasonal_naive", "weekday_average": "weekday_average"}
LABELS = {"xgboost": "XGBoost", "seasonal_naive": "Seasonal naive (same weekday last week)",
          "weekday_average": "Weekday average (same weekday, previous 4 weeks)"}
FORECAST_FILES = ("forecast/output.json", "forecast/evaluation.json", "forecast/model.json")
# Agreement with the training report, allowing for predictions stored to the paisa.
TOLERANCE = {"mae": 1.0, "rmse": 1.0, "r2": 1e-4, "wape": 1e-4}


class EvaluationError(RuntimeError):
    """The artifacts are missing, changed since training, or their backtest structure is invalid."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_artifacts(folder: Path) -> dict:
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise EvaluationError(f"no manifest at {manifest_path}; train the models first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    for name in FORECAST_FILES:
        expected = (manifest.get("files") or {}).get(name)
        path = folder / name
        if not expected:
            problems.append(f"{name} is not in the manifest")
        elif not path.is_file():
            problems.append(f"{name} is missing")
        elif _sha256(path) != expected:
            problems.append(f"{name} changed since training (SHA-256 differs)")
    if problems:
        raise EvaluationError("; ".join(problems))
    return manifest


def check_backtest(output: dict) -> dict:
    """Leakage and structure checks on the stored backtest. Raises EvaluationError on any violation."""
    rows = output["backtest"]
    cutoff = dt.date.fromisoformat(output["cutoff"])
    categories = set(output["categories"])
    folds = defaultdict(set)
    problems = []
    for r in rows:
        day, origin = dt.date.fromisoformat(r["date"]), dt.date.fromisoformat(r["origin"])
        folds[r["fold"]].add((day, origin))
        if day <= origin:
            problems.append(f"{r['date']} is not after its fold origin {r['origin']}")
        if day > cutoff:
            problems.append(f"{r['date']} is after the data cutoff {output['cutoff']}")
    blocks = []
    for fold in sorted(folds):
        days = sorted(d for d, _ in folds[fold])
        origins = {o for _, o in folds[fold]}
        if len(origins) != 1:
            problems.append(f"fold {fold} has {len(origins)} origins")
            continue
        origin = origins.pop()
        if days[0] != origin + dt.timedelta(days=1):
            problems.append(f"fold {fold}: origin {origin} is not the day before its first date {days[0]}")
        if (days[-1] - days[0]).days != len(days) - 1:
            problems.append(f"fold {fold}: dates are not consecutive")
        blocks.append((days[0], days[-1]))
    for (_, end), (start, _) in itertools.pairwise(blocks):
        if start <= end:
            problems.append(f"folds overlap or are out of order at {start}")
    per_day = defaultdict(set)
    for r in rows:
        per_day[r["date"]].add(r["category"])
    incomplete = sorted(d for d, cats in per_day.items() if cats != categories)
    if problems:
        raise EvaluationError("backtest structure: " + "; ".join(problems[:5]))
    actuals = {(a["date"], a["category"]): a["actual"] for a in output["actuals"]}
    disagree = sum(1 for r in rows if actuals.get((r["date"], r["category"])) != r["actual"])
    return {"rows": len(rows), "folds": len(blocks), "first_date": blocks[0][0].isoformat(),
            "last_date": blocks[-1][1].isoformat(), "fold_days": sorted({(e - s).days + 1 for s, e in blocks}),
            "categories": len(categories), "days_missing_a_category": len(incomplete),
            "actuals_disagreeing_with_history": disagree}


def _total(values) -> float | None:
    """Sum of the non-missing values; None when all are missing (as the training run's daily totals)."""
    present = [v for v in values if v is not None]
    return sum(present) if present else None


def recompute(output: dict) -> dict:
    rows = output["backtest"]
    by_date = defaultdict(list)
    by_category = defaultdict(list)
    for r in rows:
        by_date[r["date"]].append(r)
        by_category[r["category"]].append(r)
    dates = sorted(by_date)
    out = {"business_total": {}, "category_day": {}, "by_category": {}}
    for method, field in METHODS.items():
        out["business_total"][method] = forecast_metrics(
            [_total(r["actual"] for r in by_date[d]) for d in dates],
            [_total(r[field] for r in by_date[d]) for d in dates])
        out["category_day"][method] = forecast_metrics([r["actual"] for r in rows], [r[field] for r in rows])
    for category in sorted(by_category):
        group = by_category[category]
        out["by_category"][category] = {m: forecast_metrics([r["actual"] for r in group], [r[f] for r in group])
                                        for m, f in METHODS.items()}
    return out


def compare(recomputed: dict, reported: dict) -> list:
    """Differences from the training report beyond rounding, as readable lines (empty when everything agrees)."""
    issues = []
    for level in ("business_total", "category_day"):
        for method in METHODS:
            for key, tol in TOLERANCE.items():
                mine, theirs = recomputed[level][method][key], (reported[level].get(method) or {}).get(key)
                if not same(mine, theirs, rel=0.0, abs_tol=tol):
                    issues.append(f"{level} / {method} / {key}: recomputed {mine}, reported {theirs}")
    for category, methods in recomputed["by_category"].items():
        for method in METHODS:
            for key, tol in TOLERANCE.items():
                mine = methods[method][key]
                theirs = ((reported.get("by_category", {}).get(category) or {}).get(method) or {}).get(key)
                if not same(mine, theirs, rel=0.0, abs_tol=tol):
                    issues.append(f"{category} / {method} / {key}: recomputed {mine}, reported {theirs}")
    return issues


# ------------------------------------------------------------ report

def _money(x) -> str:
    return "n/a" if x is None else f"₹{x:,.0f}"


def _pct(x, digits=1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def _num(x, digits=3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _signed_money(x) -> str:
    return "n/a" if x is None else ("+" if x >= 0 else "−") + f"₹{abs(x):,.0f}"


def _signed_pct(x) -> str:
    return "n/a" if x is None else ("+" if x >= 0 else "−") + f"{100 * abs(x):.1f}%"


def _table(level: dict) -> list:
    lines = ["| Method | n | MAE | RMSE | R² | WAPE | Bias (mean) | Bias (% of actual) | MAPE |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    best = min(METHODS, key=lambda m: level[m]["mae"] if level[m]["mae"] is not None else float("inf"))
    for method in METHODS:
        m = level[method]
        name = f"**{LABELS[method]}**" if method == best else LABELS[method]
        lines.append(f"| {name} | {m['n']} | {_money(m['mae'])} | {_money(m['rmse'])} | {_num(m['r2'])} | "
                     f"{_pct(m['wape'])} | {_signed_money(m['bias'])} | {_signed_pct(m['bias_pct'])} | "
                     f"{_pct(m['mape']) if m['mape'] is not None else 'n/a'} |")
    notes = {m["mape_note"] for m in level.values() if m["mape_note"]}
    if notes:
        lines.append("")
        lines.append("MAPE: " + "; ".join(sorted(notes)) + ".")
    lines.append("")
    lines.append(f"Lowest MAE in bold: {LABELS[best]}.")
    return lines


def _verdict(level: dict, name: str) -> str:
    x = level["xgboost"]["wape"]
    parts = []
    for base in ("seasonal_naive", "weekday_average"):
        b = level[base]["wape"]
        if x is None or b is None:
            parts.append(f"cannot be compared with {LABELS[base].split(' (')[0].lower()} (missing WAPE)")
        elif x < b:
            parts.append(f"beats {LABELS[base].split(' (')[0].lower()} ({_pct(x)} vs {_pct(b)} WAPE)")
        elif x > b:
            parts.append(f"does not beat {LABELS[base].split(' (')[0].lower()} ({_pct(x)} vs {_pct(b)} WAPE)")
        else:
            parts.append(f"ties with {LABELS[base].split(' (')[0].lower()} ({_pct(x)} WAPE)")
    return f"At {name} level, XGBoost " + " and ".join(parts) + "."


def write_report(out_dir: Path, business: str, manifest: dict, output: dict, structure: dict, recomputed: dict,
                 issues: list, artifacts: Path) -> tuple:
    out_dir.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
    hashes = {name: manifest["files"][name] for name in FORECAST_FILES}
    lines = [
        f"# Forecast evaluation — {business}", "",
        (f"Generated {now} by `python -m evaluation.forecasting.evaluate --business {business}`. Recomputed from the "
        "saved backtest predictions; nothing was retrained."), "",
        "## Model and data", "",
        "| | |", "|---|---|",
        f"| Model | XGBoost, `{output['version']}` (trained {manifest.get('created_at', 'n/a')}) |",
        (f"| Target | daily {output['target']} ({output['unit']}) per category; business total = sum of "
        f"{structure['categories']} categories |"),
        f"| Data window / cutoff | {' to '.join(manifest.get('window', []))} / {output['cutoff']} |",
        f"| Data fingerprint | `{str(manifest.get('data_fingerprint', ''))[:16]}…` |",
        (f"| Backtest | {structure['folds']} rolling-origin folds of {', '.join(map(str, structure['fold_days']))} "
        f"days, {structure['first_date']} to {structure['last_date']} |"),
        (f"| Evaluated rows | {structure['rows']} category-days; {recomputed['business_total']['xgboost']['n']} "
        "business-days |"),
        "",
        "## Integrity and leakage checks (all passed)", "",
        ("- SHA-256 of `forecast/output.json`, `forecast/evaluation.json` and `forecast/model.json` match "
        "`manifest.json`."),
        ("- Every fold's origin is the day before its first predicted date; folds are consecutive, non-overlapping "
        "and in time order; no predicted date is after the data cutoff."),
        ("- By design (`ml/features.py`), every feature for date d uses data from d−7 or earlier, and each fold's "
        "model is trained only on days before the fold (`ml/forecasting.py`). This script checks the stored "
        "structure; it does not re-run training."),
        (f"- Days missing a category in the backtest: {structure['days_missing_a_category']}. Backtest actuals "
        f"that disagree with the stored history: {structure['actuals_disagreeing_with_history']}."),
        "",
        "## Business total per day", "", *_table(recomputed["business_total"]), "",
        _verdict(recomputed["business_total"], "business-total"), "",
        "## All category-days", "", *_table(recomputed["category_day"]), "",
        _verdict(recomputed["category_day"], "category-day"), "",
        "## WAPE by category", "",
        "| Category | XGBoost | Seasonal naive | Weekday average | Lowest |", "|---|---:|---:|---:|---|",
    ]
    for category, methods in recomputed["by_category"].items():
        best = min(METHODS, key=lambda m: methods[m]["wape"] if methods[m]["wape"] is not None else float("inf"))
        lines.append(f"| {category} | {_pct(methods['xgboost']['wape'])} | {_pct(methods['seasonal_naive']['wape'])}"
                     f" | {_pct(methods['weekday_average']['wape'])} | {LABELS[best].split(' (')[0]} |")
    lines += ["", "## Agreement with the training report", ""]
    if issues:
        lines.append("Differences beyond rounding (MAE/RMSE ±₹1, R²/WAPE ±0.0001):")
        lines += [f"- {i}" for i in issues]
    else:
        lines.append("MAE, RMSE, R² and WAPE for every method, level and category agree with "
                     "`forecast/evaluation.json` within rounding (MAE/RMSE ±₹1, R²/WAPE ±0.0001).")
    lines += [
        "", "## Limitations", "",
        ("- Six months of synthetic data with one cutoff: the backtest covers the last 8 weeks only and does not "
        "establish accuracy for other periods or seasons; yearly seasonality and festivals are not modelled."),
        ("- Each fold is one 7-day block, so the 8 folds are a small sample; differences of a fraction of a "
        "percentage point between methods are not strong evidence."),
        "- No prediction intervals; error is reported as backtest error instead.",
        "- Bias and MAPE are computed here; they were not part of the training report.",
        "", "## Reproducibility", "",
        f"- Artifacts: `{artifacts.relative_to(PROJECT_ROOT).as_posix() if artifacts.is_relative_to(PROJECT_ROOT) else artifacts.name}`",
        *[f"- `{name}` SHA-256 `{digest}`" for name, digest in hashes.items()],
        f"- Python {platform.python_version()}; standard library only.",
    ]
    md = out_dir / "forecasting.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    js = out_dir / "forecasting.json"
    js.write_text(json.dumps({"business": business, "generated": now, "model_version": output["version"],
                              "cutoff": output["cutoff"], "artifact_sha256": hashes, "backtest": structure,
                              "metrics": recomputed, "differences_from_training_report": issues},
                             indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return md, js


def run(business: str, artifacts_root: Path, out_dir: Path) -> dict:
    folder = artifacts_root / business
    manifest = verify_artifacts(folder)
    output = json.loads((folder / "forecast" / "output.json").read_text(encoding="utf-8"))
    reported = json.loads((folder / "forecast" / "evaluation.json").read_text(encoding="utf-8"))["metrics"]
    structure = check_backtest(output)
    recomputed = recompute(output)
    issues = compare(recomputed, reported)
    md, js = write_report(out_dir, business, manifest, output, structure, recomputed, issues, folder)
    return {"report": md, "json": js, "issues": issues, "metrics": recomputed, "structure": structure}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.forecasting.evaluate",
                                     description="Recompute forecast metrics from the saved backtest (no training).")
    parser.add_argument("--business", default="fashion_retail")
    parser.add_argument("--artifacts-dir", type=Path, default=PROJECT_ROOT / "ml" / "artifacts")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "evaluation" / "results")
    args = parser.parse_args(argv)
    try:
        result = run(args.business, args.artifacts_dir, args.out_dir)
    except (EvaluationError, FileNotFoundError, KeyError, ValueError) as error:
        print(f"Forecast evaluation stopped: {error}", file=sys.stderr)
        return 1
    for level, name in (("business_total", "Business total per day"), ("category_day", "All category-days")):
        print(name)
        for method in METHODS:
            m = result["metrics"][level][method]
            print(f"  {LABELS[method]:<52} MAE {_money(m['mae']):>10}  RMSE {_money(m['rmse']):>10}  "
                  f"R² {_num(m['r2'])}  WAPE {_pct(m['wape'])}  bias {_signed_pct(m['bias_pct'])}")
    print("Agreement with the training report: "
          + ("all metrics agree within rounding" if not result["issues"] else f"{len(result['issues'])} differences"))
    print(f"Report: {result['report']}")
    return 0 if not result["issues"] else 2


if __name__ == "__main__":
    sys.exit(main())
