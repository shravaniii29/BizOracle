"""python -m analytics.report: periods, filters, series, refusals and exit codes, output files, and
byte-identical output for identical requests. Runs with the test format (main(table_format=...)); the Parquet
command line is run in a subprocess when pyarrow is installed."""

import json
import subprocess
import sys

import pytest

from analytics.report import EXIT_OK, EXIT_REFUSED, build_report, main
from analytics import periods as P
from core.paths import PROJECT_ROOT
from pipeline.quality import clean_log as L
from tests.analytics.conftest import B

FMT = L.PickleTableFormat()


def run(capsysbinary, *args, data_dir):
    code = main(["--business", B, "--data-dir", str(data_dir), *args], table_format=FMT)
    captured = capsysbinary.readouterr()
    return code, captured.out, captured.err.decode("utf-8")


def test_month_report_to_stdout(capsysbinary, tiny_dir):
    code, out, err = run(capsysbinary, "--month", "2026-03", data_dir=tiny_dir)
    assert code == EXIT_OK, err
    report = json.loads(out.decode("utf-8"))
    assert report["report_type"] == "kpi_report" and report["period"]["label"] == "2026-03"
    assert report["validation_gate"] == "PASS_WITH_WARNINGS" and report["data_fingerprint"]["digest"]
    ids = [r["kpi_id"] for r in report["results"]]
    for kpi_id in ("net_realised_revenue", "aov", "revenue_growth", "refund_ratio", "cohort_return_rate",
                   "return_reason_mix", "top_products", "revenue_share"):
        assert kpi_id in ids
    assert ids.count("top_products") == 2 and ids.count("revenue_share") == 2
    nrr = next(r for r in report["results"] if r["kpi_id"] == "net_realised_revenue")
    assert nrr["value"] == 5300.0 and nrr["unit"] == "₹"
    assert report["underperforming_categories"]["kpi_id"] == "underperforming_categories"
    assert "generated" not in out.decode("utf-8").lower()           # no timestamps


def test_identical_requests_give_identical_bytes(capsysbinary, tiny_dir):
    first = run(capsysbinary, "--week", "2026-W11", "--channel", "online", "--granularity", "day", data_dir=tiny_dir)
    second = run(capsysbinary, "--week", "2026-W11", "--channel", "online", "--granularity", "day", data_dir=tiny_dir)
    assert first[0] == second[0] == EXIT_OK and first[1] == second[1]


def test_filters_skip_kpis_that_do_not_accept_them(tiny):
    report = build_report(tiny, P.month("2026-03", tiny.window), {"category": "Dresses"})
    ids = {r["kpi_id"] for r in report["results"]}
    skipped = {s["kpi_id"] for s in report["skipped"]}
    channel_only = {"units_per_order", "avg_selling_price", "revenue_growth", "top_products"}
    assert channel_only <= skipped and not (channel_only & ids)
    assert "aov" in ids and all(r["filters"] == {"category": "Dresses"} for r in report["results"])
    assert [r["params"]["dimension"] for r in report["results"] if r["kpi_id"] == "revenue_share"] == ["channel"]


def test_range_report_skips_growth_and_adds_series(tiny):
    report = build_report(tiny, P.make_range("2026-02-01", "2026-03-31", tiny.window), granularity="month")
    assert "revenue_growth" in {s["kpi_id"] for s in report["skipped"]}
    assert len(report["series"]) == 8 and report["series"][0]["granularity"] == "month"
    nrr = next(s for s in report["series"] if s["kpi_id"] == "net_realised_revenue")
    assert [p["value"] for p in nrr["points"]] == [1000.0, 5300.0]


def test_requested_kpis_only(capsysbinary, tiny_dir):
    code, out, _ = run(capsysbinary, "--month", "2026-03", "--kpi", "net_sales", "--kpi", "refund_ratio",
                       data_dir=tiny_dir)
    report = json.loads(out.decode("utf-8"))
    assert code == EXIT_OK and [r["kpi_id"] for r in report["results"]] == ["net_sales", "refund_ratio"]
    assert "underperforming_categories" not in report


@pytest.mark.parametrize("args, fragment", [
    (["--month", "2026-13"], "invalid month"),
    (["--month", "2026-07"], "outside the window"),
    (["--start", "2026-03-01"], "both a start and an end"),
    (["--month", "2026-03", "--week", "2026-W10"], "exactly one"),
    (["--month", "2026-03", "--category", "dresses"], "invalid value"),
    (["--month", "2026-03", "--kpi", "revenue"], "unknown KPI"),
    (["--month", "2026-03", "--kpi", "top_products", "--top-n", "99"], "invalid top_n"),
])
def test_refusals_exit_1(capsysbinary, tiny_dir, args, fragment):
    code, out, err = run(capsysbinary, *args, data_dir=tiny_dir)
    assert code == EXIT_REFUSED and out == b"" and fragment in err, err


def test_untrusted_data_exits_1(capsysbinary, tiny_dir):
    summary = tiny_dir / "quality_reports" / B / "validation" / "validation_summary.json"
    data = json.loads(summary.read_text(encoding="utf-8"))
    summary.write_text(json.dumps({**data, "gate": "FAIL"}), encoding="utf-8")
    code, out, err = run(capsysbinary, "--month", "2026-03", data_dir=tiny_dir)
    assert code == EXIT_REFUSED and "validation gate is 'FAIL'" in err


def test_usage_error_exits_2(tiny_dir):
    with pytest.raises(SystemExit) as error:
        main(["--month", "2026-03"], table_format=FMT)
    assert error.value.code == 2


def test_output_file(capsysbinary, tiny_dir, tmp_path):
    target = tmp_path / "out" / "march.json"
    code, out, _ = run(capsysbinary, "--month", "2026-03", "--output", str(target), data_dir=tiny_dir)
    assert code == EXIT_OK and b"written to" in out
    text = target.read_bytes().decode("utf-8")
    assert json.loads(text)["period"]["label"] == "2026-03" and "₹" in text and "\r\n" not in text
    code, _, err = run(capsysbinary, "--month", "2026-03", "--output", str(target), data_dir=tiny_dir)
    assert code == EXIT_REFUSED and "--overwrite" in err
    assert run(capsysbinary, "--month", "2026-04", "--output", str(target), "--overwrite", data_dir=tiny_dir)[0] == 0
    assert json.loads(target.read_text(encoding="utf-8"))["period"]["label"] == "2026-04"


@pytest.mark.parametrize("relative", ["processed/fashion_retail/report.json", "raw/x.json",
                                      "quality_reports/fashion_retail/r.json", "x.json", "other/x.json"])
def test_output_inside_the_data_folder_is_refused(capsysbinary, tiny_dir, relative):
    target = tiny_dir / relative
    code, _, err = run(capsysbinary, "--month", "2026-03", "--output", str(target), data_dir=tiny_dir)
    assert code == EXIT_REFUSED and "inside the data folder" in err and not target.exists()


def test_output_under_data_analytics_is_allowed(capsysbinary, tiny_dir):
    target = tiny_dir / "analytics" / B / "reports" / "march.json"
    assert run(capsysbinary, "--month", "2026-03", "--output", str(target), data_dir=tiny_dir)[0] == EXIT_OK
    assert target.is_file()


def test_report_on_generated_data(pipeline_ds):
    report = build_report(pipeline_ds, P.month("2026-05", pipeline_ds.window), granularity="week")
    assert len(report["results"]) >= 20 and all(r["status"] in ("ok", "not_mature") for r in report["results"])
    json.dumps(report, allow_nan=False)


def test_command_line_parquet(parquet_pipeline_data, tmp_path):
    parquet_data = parquet_pipeline_data
    target = tmp_path / "may.json"
    out = subprocess.run([sys.executable, "-m", "analytics.report", "--business", B, "--data-dir", str(parquet_data),
                          "--month", "2026-05", "--output", str(target)], cwd=PROJECT_ROOT, capture_output=True,
                         text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(target.read_text(encoding="utf-8"))["period"]["label"] == "2026-05"
    refused = subprocess.run([sys.executable, "-m", "analytics.report", "--business", B, "--data-dir",
                              str(parquet_data), "--month", "2026-07"], cwd=PROJECT_ROOT, capture_output=True,
                             text=True, timeout=600)
    assert refused.returncode == 1 and "outside the window" in refused.stderr
