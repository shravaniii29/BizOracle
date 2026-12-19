"""ML endpoints over HTTP (TestClient), with a synthetic artifact set built for the test dataset's fingerprint.
REQUIRES FASTAPI, SQLALCHEMY AND HTTPX (project .venv). No network, no real data, no training on real marts."""

import dataclasses

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from backend.app.config import Settings  # noqa: E402
from backend.app.db.session import Database  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from ml.training import train  # noqa: E402
from tests.ml.synthetic import SMALL_GRID, SklearnForecaster, make_inputs  # noqa: E402


def settings():
    return Settings(database_url="sqlite://", cors_origins=("http://localhost:5173",))


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory, rich_ds):
    root = tmp_path_factory.mktemp("mlapi")
    inputs = dataclasses.replace(make_inputs(), data_fingerprint=rich_ds.fingerprint["digest"])
    train.run(settings().business_id, artifacts_dir=root / "a", eval_dir=root / "e",
              factory=lambda p, f: SklearnForecaster(p, f), inputs=inputs, grid=SMALL_GRID[:1])
    return root / "a"


def client(dataset, artifacts_dir):
    app = create_app(settings(), dataset=dataset, database=Database("sqlite://"), chat_client_factory=lambda: None,
                     load_data=False, ml_artifacts_dir=artifacts_dir)
    return TestClient(app)


@pytest.fixture
def api(rich_ds, artifacts):
    with client(rich_ds, artifacts) as c:
        yield c


def test_forecast_endpoint(api):
    r = api.get("/api/ml/forecast")
    body = r.json()
    assert r.status_code == 200 and body["ok"] is True
    data = body["data"]
    assert data["scope"] == "business_total" and len(data["forecast"]) == 7
    assert data["data"]["stale"] is True and data["data"]["notice"]
    r = api.get("/api/ml/forecast", params={"category": "Tops", "horizon": 3})
    assert r.status_code == 200 and len(r.json()["data"]["forecast"]) == 3


def test_forecast_validation_uses_the_error_envelope(api):
    r = api.get("/api/ml/forecast", params={"category": "Hats"})
    assert r.status_code == 422 and r.json()["error"]["parameter"] == "category"
    assert "Tops" in r.json()["error"]["allowed"]
    r = api.get("/api/ml/forecast", params={"horizon": 9})
    assert r.status_code == 422 and r.json()["ok"] is False


def test_anomaly_endpoints(api):
    r = api.get("/api/ml/anomalies", params={"limit": 500})
    data = r.json()["data"]
    assert r.status_code == 200 and data["total"] >= 1 and data["disclaimer"]
    first = data["items"][0]
    r = api.get(f"/api/ml/anomalies/{first['id']}")
    assert r.status_code == 200 and r.json()["data"]["id"] == first["id"] and "context" in r.json()["data"]
    r = api.get("/api/ml/anomalies/cat-000000000000")
    assert r.status_code == 404 and r.json()["error"]["type"] == "not_found"
    r = api.get("/api/ml/anomalies", params={"severity": "critical"})
    assert r.status_code == 422


def test_model_unavailable_until_trained(rich_ds, tmp_path):
    with client(rich_ds, tmp_path) as c:
        r = c.get("/api/ml/forecast")
        assert r.status_code == 503 and r.json()["error"]["type"] == "model_unavailable"
        assert c.get("/api/ml/anomalies").status_code == 503
        assert c.get("/api/health").status_code == 200        # the rest of the API is unaffected


def test_existing_endpoints_still_work_with_ml_loaded(api):
    assert api.get("/api/meta").status_code == 200
    assert api.get("/api/dashboard/summary").status_code == 200
