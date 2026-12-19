"""The backend's ML service over a synthetic artifact set (pure Python; the HTTP layer is in tests/backend)."""

import dataclasses
import json
from datetime import date

import pytest

from backend.app.errors import ApiError
from backend.app.services.ml import MLService, MLUnavailable
from ml.training import train
from tests.ml.synthetic import SMALL_GRID, SklearnForecaster

TODAY = date(2026, 12, 5)


@pytest.fixture(scope="module")
def folder(tmp_path_factory, inputs):
    root = tmp_path_factory.mktemp("svc")
    train.run("synthetic", artifacts_dir=root / "a", eval_dir=root / "e",
              factory=lambda p, f: SklearnForecaster(p, f), inputs=inputs, grid=SMALL_GRID[:1])
    return root / "a" / "synthetic"


@pytest.fixture(scope="module")
def svc(folder, inputs):
    return MLService(folder, inputs.data_fingerprint, today=TODAY)


def test_missing_changed_or_foreign_artifacts_are_refused(folder, tmp_path, inputs):
    with pytest.raises(MLUnavailable, match="not been trained"):
        MLService(tmp_path / "nothing")
    with pytest.raises(MLUnavailable, match="different data"):
        MLService(folder, "0" * 64)
    copy = tmp_path / "copy"
    import shutil
    shutil.copytree(folder, copy)
    (copy / "forecast" / "output.json").write_text("{}", encoding="utf-8")
    with pytest.raises(MLUnavailable, match="changed since training"):
        MLService(copy, inputs.data_fingerprint)


def test_stale_data_notice(svc, inputs):
    status = svc.data_status()
    cutoff = date.fromisoformat(inputs.window[1])
    assert status["cutoff"] == inputs.window[1] and status["stale"] is True
    assert status["days_since_cutoff"] == (TODAY - cutoff).days
    assert "not the coming week" in status["notice"] and inputs.window[1] in status["notice"]


def test_business_total_forecast_sums_the_categories(svc, folder):
    out = json.loads((folder / "forecast" / "output.json").read_text(encoding="utf-8"))
    total = svc.forecast()
    first = total["forecast"][0]
    expected = sum(r["predicted"] for r in out["forecast"] if r["date"] == first["date"])
    assert first["predicted"] == pytest.approx(expected, abs=0.05)
    assert total["scope"] == "business_total" and len(total["forecast"]) == 7
    assert all(r["date"] > total["data"]["cutoff"] for r in total["forecast"])
    assert set(total["metrics"]) == {"xgboost", "seasonal_naive", "weekday_average"}
    assert total["best_method"] in total["metrics"]


def test_category_forecast_horizon_and_history(svc):
    out = svc.forecast("Denim", horizon=3, history_days=14)
    assert out["scope"] == "category" and len(out["forecast"]) == 3 and len(out["history"]) == 14
    assert out["history"][-1]["date"] == out["data"]["cutoff"]


@pytest.mark.parametrize("kwargs,param", [({"horizon": 8}, "horizon"), ({"horizon": 0}, "horizon"),
                                          ({"category": "Hats"}, "category"), ({"history_days": 3}, "history_days")])
def test_forecast_rejects_bad_parameters(svc, kwargs, param):
    with pytest.raises(ApiError) as caught:
        svc.forecast(**kwargs)
    assert caught.value.status == 422 and caught.value.parameter == param


def test_anomaly_filters_counts_and_paging(svc):
    everything = svc.anomalies(limit=500)
    assert everything["total"] == len(svc.items)
    assert sum(everything["counts"]["by_severity"].values()) == everything["total"]
    high = svc.anomalies(severity="high", limit=500)
    assert all(i["severity"] == "high" for i in high["items"])
    assert high["counts"] == everything["counts"]                  # counts ignore the severity filter
    prod = svc.anomalies(entity_type="product", category="Tops", limit=500)
    assert all(i["entity_type"] == "product" and i["category"] == "Tops" for i in prod["items"])
    one = svc.anomalies(limit=1, offset=1)
    assert len(one["items"]) <= 1 and one["total"] == everything["total"]
    assert all("context" not in i for i in everything["items"])
    assert "not verified labels" in everything["disclaimer"]


def test_anomaly_period_filter(svc):
    items = svc.items
    day = items[0]["date"]
    out = svc.anomalies(start=day, end=day, limit=500)
    assert out["total"] == sum(1 for i in items if i["date"] == day)


@pytest.mark.parametrize("kwargs,param", [({"start": "2026-13-01"}, "start"), ({"entity_type": "store"}, "entity_type"),
                                          ({"severity": "critical"}, "severity"), ({"category": "Hats"}, "category"),
                                          ({"start": "2026-03-02", "end": "2026-03-01"}, "start")])
def test_anomaly_rejects_bad_parameters(svc, kwargs, param):
    with pytest.raises(ApiError) as caught:
        svc.anomalies(**kwargs)
    assert caught.value.status == 422 and caught.value.parameter == param


def test_anomaly_detail_and_not_found(svc):
    item = svc.items[0]
    detail = svc.anomaly(item["id"])
    assert detail["id"] == item["id"] and "context" in detail and detail["model_summary"]["flagged"] >= 1
    with pytest.raises(ApiError) as caught:
        svc.anomaly("cat-000000000000")
    assert caught.value.status == 404


def test_service_does_not_need_xgboost_or_the_marts(folder, inputs, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith(("xgboost", "pyarrow")):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    assert MLService(folder, inputs.data_fingerprint, today=TODAY).forecast()["forecast"]


def test_inputs_dataclass_is_frozen(inputs):
    with pytest.raises(dataclasses.FrozenInstanceError):
        inputs.business_id = "x"
