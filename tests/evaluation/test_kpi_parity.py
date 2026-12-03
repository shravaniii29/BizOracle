"""evaluation.kpi_parity: the mechanics of the diagnostic parity report (structure, classification rules, missing
key figures). It asserts no threshold and no key value: the report is diagnostic only (P-15)."""

import json

import evaluation.kpi_parity as parity
from evaluation.kpi_parity import (EXACT, EXPLAINED, METRICS, NOT_COMPARABLE, UNEXPLAINED, _classify, kpi_parity,
                                   main)
from pipeline.quality import clean_log as L

B = "fashion_retail"
FMT = L.PickleTableFormat()
CLASSES = {EXACT, EXPLAINED, UNEXPLAINED, NOT_COMPARABLE}


def test_classification_rules():
    assert _classify(100.0, 100.0, 0.0) == EXACT
    assert _classify(100.005, 100.0, 0.0) == EXACT
    assert _classify(150.0, 100.0, 60.0) == EXPLAINED            # key higher, within the excluded amount
    assert _classify(150.0, 100.0, 49.99) == EXPLAINED            # within the 0.01 tolerance
    assert _classify(150.0, 100.0, 49.98) == UNEXPLAINED          # larger than the excluded amount
    assert _classify(100.0, 150.0, 60.0) == UNEXPLAINED           # analytics higher: not explained by exclusion


def test_report_structure_on_generated_data(evaluated_data):
    report = kpi_parity(B, evaluated_data, FMT)
    assert report["report_type"] == "kpi_parity" and report["diagnostic_only"] is True
    assert set(report["periods"]) == {"baseline", "comparison"}
    rows = report["rows"]
    for label in ("baseline", "comparison"):
        assert [r["metric"] for r in rows if r.get("period") == label] == list(METRICS)
    assert rows[-1]["metric"] == "net_realised_revenue_change_pct"
    for row in rows:
        assert row["classification"] in CLASSES
        if row.get("period") and row["classification"] != NOT_COMPARABLE:
            assert row["result_id"].startswith("kpi:") and "coverage" in row
            if row["metric"] != "net_realised_revenue":
                assert "explanation_bound" in row
    assert sum(report["summary"].values()) == len(rows)
    json.dumps(report, allow_nan=False)


def test_missing_key_figures_are_not_comparable(evaluated_data, monkeypatch):
    monkeypatch.setattr(parity, "load_answer_key", lambda business_id, data_dir: {
        "measurement_periods": {"baseline": ["2026-03-01", "2026-04-30"]},
        "business_effects": {"overall": {"baseline": {"net_sales": None}}}})
    report = kpi_parity(B, evaluated_data, FMT)
    assert all(r["classification"] == NOT_COMPARABLE for r in report["rows"])
    assert any(r.get("detail") == "the key has no such measurement period" for r in report["rows"])


def test_command_line(evaluated_data, tmp_path, capsys):
    target = tmp_path / "parity.json"
    assert main(["--business", B, "--data-dir", str(evaluated_data), "--output", str(target)], table_format=FMT) == 0
    out = capsys.readouterr().out
    assert "KPI parity (diagnostic)" in out and "Summary:" in out
    assert json.loads(target.read_text(encoding="utf-8"))["report_type"] == "kpi_parity"
    assert main(["--business", B, "--data-dir", str(evaluated_data), "--output",
                 str(evaluated_data / "processed" / "x.json")], table_format=FMT) == 1
