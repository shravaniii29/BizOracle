"""Isolation Forest: scoring, the candidate/evidence/severity rules, explanations, persistence and evaluation."""

import joblib
import numpy as np
import pandas as pd
import pytest

from ml import anomalies as an
from ml.features import business_day_features, category_day_features, model_matrix, product_day_features


@pytest.mark.parametrize("z,level", [(5.0, "high"), (7.2, "high"), (4.99, "medium"), (4.0, "medium"),
                                     (3.99, "low"), (3.0, "low"), (2.99, None)])
def test_severity_rule_is_absolute(z, level):
    assert an.severity(z) == level


def test_detect_needs_both_a_high_score_and_evidence():
    frame = pd.DataFrame({"z_a": [0.5, 3.5, 6.0, 0.2, 4.2]})
    scores = np.array([0.1, 0.2, 0.9, 0.95, 0.3])
    d = an.detect(frame, ["z_a"], scores, rate=0.4)            # candidates: the two highest scores
    assert d["candidate"].tolist() == [False, False, True, True, False]
    assert d["flagged"].tolist() == [False, False, True, False, False]      # row 3 has no evidence
    assert d.loc[2, "severity"] == "high"
    assert pd.isna(d.loc[1, "severity"])                          # evidence but a normal score


def test_levels_are_not_forced():
    frame = pd.DataFrame({"z_a": [3.1, 3.2, 3.3, 0.0]})
    d = an.detect(frame, ["z_a"], np.array([0.9, 0.8, 0.7, 0.1]), rate=0.75)
    assert set(d.loc[d["flagged"], "severity"]) == {"low"}


def test_planted_category_spike_is_flagged_with_its_explanation(inputs):
    frame, z_cols, cols = category_day_features(inputs.category_day, inputs.product_day)
    result = an.run_model(frame, z_cols, cols, "category")
    day = (pd.Timestamp(inputs.window[0]) + pd.Timedelta(days=100)).date().isoformat()
    hits = [r for r in result["records"] if r["entity_id"] == "Dresses" and r["date"] == day]
    assert hits, "the planted spike was not flagged"
    rec = hits[0]
    assert rec["severity"] == "high" and rec["metric"] in ("net_sales", "orders")
    assert rec["observed"] > rec["reference"] and "Dresses" in rec["explanation"]
    assert 0 < rec["score_percentile"] <= 1


def test_planted_receipt_and_spend_spike_are_flagged(inputs):
    frame, z_cols, cols = product_day_features(inputs.product_day, use_gap=False)
    prod = an.run_model(frame, z_cols, cols, "product")
    assert any(r["entity_id"] == "P0003" and r["metric"] == "units_received" for r in prod["records"])
    frame, z_cols, cols = business_day_features(inputs.business_day, inputs.variable_expenses)
    biz = an.run_model(frame, z_cols, cols, "business")
    assert any(r["metric"] == "marketing_spend" and r["severity"] == "high" for r in biz["records"])


def test_records_have_the_documented_fields(inputs):
    frame, z_cols, cols = category_day_features(inputs.category_day, inputs.product_day)
    rec = an.run_model(frame, z_cols, cols, "category")["records"][0]
    for key in ("id", "entity_type", "entity_id", "category", "date", "metric", "observed", "reference", "score",
                "score_percentile", "max_abs_z", "severity", "deviations", "explanation"):
        assert key in rec
    assert all(abs(d["z"]) >= an.EVIDENCE_Z for d in rec["deviations"])
    assert rec["id"] == an.anomaly_id(rec["entity_type"], rec["entity_id"], rec["date"])


def test_no_expected_value_is_invented_without_history():
    row = pd.Series({"z_net_sales": 4.5, "net_sales": 100.0, "ref_net_sales": np.nan})
    items = an.deviations(row, ["net_sales"])
    assert items[0]["reference"] is None
    assert "usual" not in an.explain("Category X", items, [])


def test_model_persists_and_reloads_with_identical_scores(inputs, tmp_path):
    frame, _, cols = business_day_features(inputs.business_day, inputs.variable_expenses)
    matrix = model_matrix(frame[frame["scorable"]], cols)
    model = an.fit_isolation_forest(matrix)
    joblib.dump(model, tmp_path / "m.joblib")
    again = joblib.load(tmp_path / "m.joblib")
    np.testing.assert_array_equal(an.anomaly_scores(model, matrix), an.anomaly_scores(again, matrix))


def test_sensitivity_grows_with_the_rate_and_stability_is_reported(inputs):
    frame, z_cols, cols = category_day_features(inputs.category_day, inputs.product_day)
    ev = an.run_model(frame, z_cols, cols, "category")["evaluation"]
    counts = [s["flagged"] for s in ev["sensitivity"]]
    assert counts == sorted(counts)
    assert [s["factor"] for s in ev["sensitivity"]] == list(an.SENSITIVITY_FACTORS)
    assert 0 <= ev["stability"]["mean_pairwise_jaccard"] <= 1
    assert ev["flagged"] == sum(ev["by_severity"].values())
    assert ev["candidates"] >= ev["flagged"]
