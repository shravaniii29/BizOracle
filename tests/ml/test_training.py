"""The training pipeline end to end on synthetic inputs, the mart checks in ml.data, and input isolation."""

import json
from pathlib import Path

import pandas as pd
import pytest

from ml import data as mldata
from ml.training import train
from tests.ml.synthetic import SMALL_GRID, SklearnForecaster


@pytest.fixture(scope="module")
def trained(tmp_path_factory, inputs):
    root = tmp_path_factory.mktemp("ml")
    result = train.run("synthetic", artifacts_dir=root / "artifacts", eval_dir=root / "eval",
                       factory=lambda p, f: SklearnForecaster(p, f), inputs=inputs, grid=SMALL_GRID)
    return root, result


def test_artifacts_and_manifest(trained):
    root, result = trained
    folder = root / "artifacts" / "synthetic"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for rel, digest in manifest["files"].items():
        assert train._sha256(folder / rel) == digest
    for name in ("forecast/output.json", "forecast/model_card.json", "forecast/evaluation.json",
                 "anomalies/anomalies.json", "anomalies/model_card.json", "anomalies/evaluation.json",
                 "anomalies/business_iforest.joblib", "anomalies/category_iforest.joblib",
                 "anomalies/product_iforest.joblib"):
        assert name in manifest["files"]
    assert manifest["cutoff"] == result["manifest"]["window"][1]
    assert not list((root / "artifacts").glob("*.tmp-*"))


def test_forecast_output_shape(trained):
    root, _ = trained
    out = json.loads((root / "artifacts/synthetic/forecast/output.json").read_text(encoding="utf-8"))
    assert out["horizon"] == 7 and len(out["forecast"]) == 7 * len(out["categories"])
    assert min(r["date"] for r in out["forecast"]) > out["cutoff"]
    assert {"actual", "predicted", "seasonal_naive", "weekday_average"} <= set(out["backtest"][0])
    card = json.loads((root / "artifacts/synthetic/forecast/model_card.json").read_text(encoding="utf-8"))
    assert card["intervals"].startswith("none") and card["horizon_days"] == 7


def test_anomaly_output_and_disclaimer(trained):
    root, _ = trained
    out = json.loads((root / "artifacts/synthetic/anomalies/anomalies.json").read_text(encoding="utf-8"))
    assert out["items"] and all(i["severity"] in ("high", "medium", "low") for i in out["items"])
    assert all("context" in i for i in out["items"])
    card = json.loads((root / "artifacts/synthetic/anomalies/model_card.json").read_text(encoding="utf-8"))
    assert "not verified labels" in card["disclaimer"]
    assert card["inventory_sales_gap"]["differing"] == 0
    assert "z_inventory_sales_gap" not in card["models"]["product"]["features"]


def test_report_is_written(trained):
    _, result = trained
    text = Path(result["report"]).read_text(encoding="utf-8")
    assert "Seasonal naive" in text and "not verified labels" in text


def test_second_run_keeps_the_previous_set(tmp_path, inputs):
    kwargs = {"artifacts_dir": tmp_path / "a", "eval_dir": tmp_path / "e",
              "factory": lambda p, f: SklearnForecaster(p, f), "inputs": inputs, "grid": SMALL_GRID[:1]}
    train.run("synthetic", **kwargs)
    train.run("synthetic", **kwargs)
    assert (tmp_path / "a" / "synthetic").is_dir() and (tmp_path / "a" / "synthetic.previous").is_dir()


def test_failed_run_leaves_no_staging_and_no_partial_set(tmp_path, inputs):
    def broken(params, features):
        raise RuntimeError("boom")
    with pytest.raises(RuntimeError):
        train.run("synthetic", artifacts_dir=tmp_path / "a", eval_dir=tmp_path / "e", factory=broken,
                  inputs=inputs, grid=SMALL_GRID[:1])
    assert not (tmp_path / "a" / "synthetic").exists()
    assert not list((tmp_path / "a").glob("*.tmp-*"))


def test_gap_check_counts_differences():
    pdays = pd.DataFrame({"units": [1, 2, 3], "units_sold": pd.array([1, 5, None], dtype="Int64")})
    assert train.gap_check(pdays) == {"product_days_with_inventory": 2, "differing": 1, "share_differing": 0.5}


def test_daily_variable_expenses_uses_logistics_and_packaging_only():
    exp = pd.DataFrame({"expense_date": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
                        "category": ["logistics", "rent", "Packaging", "salaries"],
                        "amount": [100.0, 5000.0, 40.0, 9000.0]})
    out = mldata.daily_variable_expenses(exp, "2026-01-01", "2026-01-03")
    assert out["variable_expense"].tolist() == [100.0, 40.0, 0.0]


def test_read_marts_refuses_a_missing_or_mismatched_manifest(tmp_path):
    with pytest.raises(mldata.MLInputError, match="no mart manifest"):
        mldata.read_marts("fashion_retail", "abc", tmp_path)
    folder = tmp_path / "analytics" / "fashion_retail" / "marts"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"mart_version": "1.0.0", "data_fingerprint": {"digest": "x"},
                                                      "files": {}}), encoding="utf-8")
    with pytest.raises(mldata.MLInputError, match="changed since the marts were built"):
        mldata.read_marts("fashion_retail", "abc", tmp_path)


def test_ml_code_never_names_the_answer_key():
    root = Path(__file__).resolve().parents[2] / "ml"
    forbidden = ("ground" + "_truth", "inject" + "_issues", "pipeline.generate")
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not any(word in text for word in forbidden), path
