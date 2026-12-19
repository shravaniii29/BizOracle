"""Serves the saved ML outputs (forecast and anomalies). Pure Python, no FastAPI import.

The models are trained offline (python -m ml.training.train). At startup this service reads the artifact set once,
checks every file against the artifact manifest's SHA-256, and refuses a set trained on different data than the
dataset now loaded. Requests never touch the marts or the models: they filter the saved outputs in memory.
"""

import hashlib
import json
from datetime import date
from pathlib import Path

from backend.app.errors import ApiError

ENTITY_TYPES = ("business", "category", "product")
SEVERITIES = ("high", "medium", "low")
METHODS = ("xgboost", "seasonal_naive", "weekday_average")
MAX_LIMIT = 500
STALE_NOTICE = ("The data ends on {cutoff}, {days} days before today. Forecasts cover the {horizon} days after the "
                "data cutoff ({first} to {last}), not the coming week, and nothing here describes current business "
                "performance.")
ANOMALY_DISCLAIMER = ("Unsupervised Isolation Forest scores, not verified labels. Severity measures statistical "
                      "deviation from the entity's own history (|robust z| >= 5 high, >= 4 medium, >= 3 low), not "
                      "confirmed financial or business impact.")


class MLUnavailable(RuntimeError):
    """The artifact set is missing, incomplete, changed, or built from other data."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _iso(value: str | None, name: str):
    if value is None:
        return None
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        raise ApiError(422, "invalid_parameter", f"{name} must be a date (YYYY-MM-DD)", parameter=name) from None


class MLService:
    def __init__(self, folder: Path, expected_fingerprint: str | None = None, today=None):
        self.folder = Path(folder)
        self.today = today
        manifest_path = self.folder / "manifest.json"
        if not manifest_path.is_file():
            raise MLUnavailable("The ML models have not been trained yet (no artifact manifest). "
                                "Run: python -m ml.training.train")
        self.manifest = _read(manifest_path)
        for rel, digest in (self.manifest.get("files") or {}).items():
            path = self.folder / rel
            if not path.is_file() or _sha256(path) != digest:
                raise MLUnavailable(f"The ML artifact {rel} is missing or changed since training; retrain the models")
        if expected_fingerprint and self.manifest.get("data_fingerprint") != expected_fingerprint:
            raise MLUnavailable("The ML models were trained on different data than the dataset now loaded; "
                                "retrain the models")
        self.forecast_output = _read(self.folder / "forecast" / "output.json")
        self.forecast_card = _read(self.folder / "forecast" / "model_card.json")
        self.forecast_eval = _read(self.folder / "forecast" / "evaluation.json")
        anomalies = _read(self.folder / "anomalies" / "anomalies.json")
        self.anomaly_card = _read(self.folder / "anomalies" / "model_card.json")
        self.anomaly_eval = _read(self.folder / "anomalies" / "evaluation.json")
        self.items = anomalies["items"]
        self.by_id = {item["id"]: item for item in self.items}
        self.categories = list(self.forecast_output["categories"])

    # ---------------------------------------------------------- common

    def _today(self) -> date:
        return self.today or date.today()           # noqa: DTZ011 - the reader's local calendar day

    def data_status(self) -> dict:
        cutoff = date.fromisoformat(self.manifest["cutoff"])
        forecast_dates = self.forecast_card["forecast_dates"]
        days = (self._today() - cutoff).days
        return {"window": self.manifest["window"], "cutoff": cutoff.isoformat(), "days_since_cutoff": days,
                "stale": days > 1, "forecast_dates": forecast_dates,
                "notice": STALE_NOTICE.format(cutoff=cutoff.isoformat(), days=days,
                                              horizon=self.forecast_card["horizon_days"], first=forecast_dates[0],
                                              last=forecast_dates[1]) if days > 1 else None}

    # ---------------------------------------------------------- forecast

    def forecast(self, category: str | None = None, horizon: int = 7, history_days: int = 56) -> dict:
        max_h = int(self.forecast_card["horizon_days"])
        if not 1 <= int(horizon) <= max_h:
            raise ApiError(422, "invalid_parameter", f"horizon must be between 1 and {max_h} days",
                           parameter="horizon", allowed=list(range(1, max_h + 1)))
        if category is not None and category not in self.categories:
            raise ApiError(422, "invalid_parameter", f"unknown category '{category}'", parameter="category",
                           allowed=self.categories)
        if not 7 <= int(history_days) <= 181:
            raise ApiError(422, "invalid_parameter", "history_days must be between 7 and 181",
                           parameter="history_days")
        out = self.forecast_output

        def pick(rows):
            return [r for r in rows if category is None or r["category"] == category]

        def total(rows, fields):
            acc = {}
            for r in rows:
                slot = acc.setdefault(r["date"], {f: 0.0 for f in fields})
                for f in fields:
                    if slot[f] is not None and r.get(f) is not None:
                        slot[f] += r[f]
                    else:
                        slot[f] = None
            return [{"date": d, **{f: (round(v, 2) if v is not None else None) for f, v in acc[d].items()}}
                    for d in sorted(acc)]

        forecast = total(pick(out["forecast"]), ["predicted"])
        dates = sorted({r["date"] for r in out["forecast"]})[: int(horizon)]
        forecast = [r for r in forecast if r["date"] in dates]
        actuals = total(pick(out["actuals"]), ["actual"])[-int(history_days):]
        backtest = total(pick(out["backtest"]), ["actual", "predicted", "seasonal_naive", "weekday_average"])
        metrics = self.forecast_eval["metrics"]
        scope_metrics = metrics["business_total"] if category is None else metrics["by_category"][category]
        maes = {m: (scope_metrics[m] or {}).get("mae") for m in METHODS}
        ranked = sorted((v, m) for m, v in maes.items() if v is not None)
        card = self.forecast_card
        return {
            "scope": "business_total" if category is None else "category", "category": category,
            "target": out["target"], "unit": out["unit"], "horizon": int(horizon), "max_horizon": max_h,
            "categories": self.categories, "data": self.data_status(),
            "forecast": forecast, "history": actuals, "backtest": backtest,
            "backtest_blocks": self.forecast_eval["test_blocks"],
            "metrics": {m: scope_metrics[m] for m in METHODS}, "best_method": ranked[0][1] if ranked else None,
            "xgboost_beats_baselines": bool(ranked) and ranked[0][1] == "xgboost",
            "model": {"version": card["version"], "trained_at": card["trained_at"],
                      "training_window": card["training_window"], "training_rows": card["training_rows"],
                      "features": len(card["features"]), "params": {k: card["params"].get(k) for k in
                                                                   ("max_depth", "eta", "num_boost_round")},
                      "packages": card.get("packages", {})},
            "notes": [card["intervals"], card["leakage_rule"],
                      "Backtest metrics come from 8 rolling weekly folds before the cutoff."],
        }

    # ---------------------------------------------------------- anomalies

    def _model_info(self) -> dict:
        card = self.anomaly_card
        return {"version": card["version"], "trained_at": card["trained_at"],
                "candidate_rates": {k: v["candidate_rate"] for k, v in card["models"].items()},
                "scored_windows": {k: v["scored_window"] for k, v in card["models"].items()},
                "rule": card["rule"]}

    def anomalies(self, start=None, end=None, entity_type=None, category=None, severity=None,
                  limit: int = 100, offset: int = 0) -> dict:
        start, end = _iso(start, "start"), _iso(end, "end")
        if start and end and start > end:
            raise ApiError(422, "invalid_parameter", "start must not be after end", parameter="start")
        if entity_type is not None and entity_type not in ENTITY_TYPES:
            raise ApiError(422, "invalid_parameter", f"unknown entity_type '{entity_type}'",
                           parameter="entity_type", allowed=list(ENTITY_TYPES))
        if severity is not None and severity not in SEVERITIES:
            raise ApiError(422, "invalid_parameter", f"unknown severity '{severity}'", parameter="severity",
                           allowed=list(SEVERITIES))
        if category is not None and category not in self.categories:
            raise ApiError(422, "invalid_parameter", f"unknown category '{category}'", parameter="category",
                           allowed=self.categories)
        if not 1 <= int(limit) <= MAX_LIMIT or int(offset) < 0:
            raise ApiError(422, "invalid_parameter", f"limit must be 1-{MAX_LIMIT} and offset >= 0",
                           parameter="limit")

        def keep(item, ignore_severity=False):
            return ((start is None or item["date"] >= start) and (end is None or item["date"] <= end)
                    and (entity_type is None or item["entity_type"] == entity_type)
                    and (category is None or item.get("category") == category)
                    and (ignore_severity or severity is None or item["severity"] == severity))

        in_scope = [i for i in self.items if keep(i, ignore_severity=True)]
        matched = [i for i in in_scope if severity is None or i["severity"] == severity]
        order = {s: n for n, s in enumerate(SEVERITIES)}
        matched.sort(key=lambda i: (order[i["severity"]], -i["max_abs_z"], i["date"]))
        page = matched[int(offset): int(offset) + int(limit)]
        return {
            "total": len(matched), "limit": int(limit), "offset": int(offset),
            "counts": {"by_severity": {s: sum(1 for i in in_scope if i["severity"] == s) for s in SEVERITIES},
                       "by_entity_type": {t: sum(1 for i in in_scope if i["entity_type"] == t) for t in ENTITY_TYPES}},
            "items": [{k: v for k, v in i.items() if k != "context"} for i in page],
            "filters": {"start": start, "end": end, "entity_type": entity_type, "category": category,
                        "severity": severity},
            "categories": self.categories, "data": self.data_status(), "model": self._model_info(),
            "disclaimer": ANOMALY_DISCLAIMER,
        }

    def anomaly(self, anomaly_id: str) -> dict:
        item = self.by_id.get(anomaly_id)
        if item is None:
            raise ApiError(404, "not_found", f"no anomaly '{anomaly_id}'", parameter="anomaly_id")
        evaluation = self.anomaly_eval.get(item["entity_type"], {})
        return {**item, "model": self._model_info(), "disclaimer": ANOMALY_DISCLAIMER,
                "model_summary": {k: evaluation.get(k) for k in ("rows_scored", "candidates", "flagged",
                                                                  "by_severity", "candidate_rate")}}
