"""The whole detection run: files, chunking, determinism, safety, failure recovery and the command."""

import hashlib
import json
import shutil

import pandas as pd
import pytest

import pipeline.quality.detect as detect_module
from pipeline.quality import outputs
from pipeline.quality import findings as F
from pipeline.quality.detect import detect_business, detection_dir, main
from pipeline.quality.outputs import InterruptedRunFound
from tests.quality.test_detect_table import B, TINY, pairs, run, write_dataset

FORMATS = {"pickle": F.PickleFormat, "parquet": F.ParquetFormat}


def _read(result, fmt):
    return FORMATS[fmt].read(result.findings_path)


@pytest.fixture
def generated_copy(generated_data_dir, tmp_path):
    """A private copy of the generated raw data (about 2 MB), so runs never interfere."""
    target = tmp_path / "data" / "raw" / B
    shutil.copytree(generated_data_dir / "raw" / B, target)
    return tmp_path / "data"


def _hashes(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


# ---------- Files and schemas ----------

def test_empty_datasets(tmp_path):
    findings, summary = run(tmp_path, tables={name: [] for name in TINY})
    assert findings.empty
    assert all(d["records"] == 0 for d in summary["datasets"].values())


def test_missing_and_unexpected_columns(tmp_path):
    findings, summary = run(tmp_path, drop_columns={"sales": ("net_amount", "channel")},
                            extra_columns={"sales": ("notes",)})
    assert pairs(findings) == {("sales", "DS_MISSING_COLUMN", None, "channel"),
                               ("sales", "DS_MISSING_COLUMN", None, "net_amount"),
                               ("sales", "DS_UNEXPECTED_COLUMN", None, "notes")}
    assert set(findings["finding_id"]) == {"sales:d:DS_MISSING_COLUMN:net_amount",
                                           "sales:d:DS_MISSING_COLUMN:channel",
                                           "sales:d:DS_UNEXPECTED_COLUMN:notes"}
    severities = dict(zip(findings["column"], findings["severity"]))
    assert severities == {"net_amount": "critical", "channel": "critical", "notes": "low"}
    reasons = {x["rule_id"] for x in summary["datasets"]["sales"]["not_checkable"]}
    assert "SAL_LINE_ARITHMETIC" in reasons                      # skipped, not crashed
    assert summary["datasets"]["sales"]["missing_columns"] == ["net_amount", "channel"]


def test_missing_key_column_skips_duplicate_checks(tmp_path):
    findings, summary = run(tmp_path, drop_columns={"marketing": ("spend_id",)},
                            add={"marketing": [dict(TINY["marketing"][0])]})
    assert pairs(findings) == {("marketing", "DS_MISSING_COLUMN", None, "spend_id")}
    assert summary["datasets"]["marketing"]["notes"]


def test_missing_raw_file_is_an_error_and_writes_nothing(tmp_path):
    data_dir = write_dataset(tmp_path / "data", TINY)
    (data_dir / "raw" / B / "marketing.csv").unlink()
    with pytest.raises(FileNotFoundError, match="marketing.csv"):
        detect_business(B, data_dir, part_format=F.PickleFormat())
    assert not (data_dir / "quality_reports").exists()


def test_quoted_multiline_values_keep_source_rows(tmp_path):
    findings, _ = run(tmp_path, [("products", 0, "name", "Classic Shirt\nNavy, cotton"),
                                 ("products", 1, "subcategory", "")])
    assert pairs(findings) == {("products", "GEN_MISSING_REQUIRED", 2, "subcategory")}   # record 2, not line 3


# ---------- Chunking and determinism ----------

@pytest.mark.parametrize("fmt", ["pickle", "parquet"])
def test_results_do_not_depend_on_chunk_size(generated_copy, fmt):
    results = []
    for chunk_size in (1_000_000, 3_331, 1_000):
        result = detect_business(B, generated_copy, chunk_size=chunk_size, overwrite=True,
                                 part_format=FORMATS[fmt]())
        results.append((_read(result, fmt), result.summary))
    reference_findings, reference_summary = results[0]
    assert len(reference_findings) > 100
    for findings, summary in results[1:]:
        pd.testing.assert_frame_equal(findings, reference_findings)
        assert summary == reference_summary


@pytest.mark.parametrize("chunk_size", [1, 7])
def test_tiny_chunks_give_the_same_result(tmp_path, chunk_size):
    changes = [("sales", 0, "quantity", "145"), ("returns", 0, "refund_amount", "950.00"),
               ("inventory", 1, "opening_stock", "9"), ("inventory", 1, "closing_stock", "14"),
               ("sales", 1, "order_date", "2026-03-04")]
    a, _ = run(tmp_path / "a", changes, chunk_size=chunk_size)
    b, _ = run(tmp_path / "b", changes, chunk_size=1000)
    assert len(a) == 5          # range, arithmetic (secondary), two order-date lines, carry-forward; refund postponed
    pd.testing.assert_frame_equal(a, b)


def test_repeated_runs_are_identical(generated_copy):
    first = detect_business(B, generated_copy, chunk_size=5_000, part_format=F.PickleFormat())
    first_findings = _read(first, "pickle")
    second = detect_business(B, generated_copy, chunk_size=5_000, overwrite=True, part_format=F.PickleFormat())
    pd.testing.assert_frame_equal(_read(second, "pickle"), first_findings)
    assert second.summary == first.summary


def test_output_is_sorted_and_ids_are_unique(generated_copy):
    result = detect_business(B, generated_copy, part_format=F.PickleFormat())
    findings = _read(result, "pickle")
    assert findings["finding_id"].is_unique
    order = {name: i for i, name in enumerate(["products", "customers", "sales", "returns", "inventory",
                                               "expenses", "marketing"])}
    datasets = findings["dataset"].map(order)
    assert datasets.is_monotonic_increasing
    for _, group in findings.groupby("dataset"):
        assert group["source_row"].fillna(-1).astype(int).is_monotonic_increasing


def test_root_causes_point_to_existing_primary_findings(generated_copy):
    findings = _read(detect_business(B, generated_copy, part_format=F.PickleFormat()), "pickle")
    secondary = findings[~findings["is_primary"]]
    assert len(secondary) > 0
    ids = set(findings.loc[findings["is_primary"], "finding_id"])
    assert set(secondary["root_cause_finding_id"]) <= ids


def test_summary_counts_primary_findings_only(generated_copy):
    result = detect_business(B, generated_copy, part_format=F.PickleFormat())
    findings, summary = _read(result, "pickle"), result.summary
    primary = findings[findings["is_primary"]]
    assert summary["totals"] == {"findings": len(findings), "primary": len(primary),
                                 "secondary": len(findings) - len(primary)}
    assert summary["by_rule"] == primary["rule_id"].value_counts().sort_index().to_dict()
    assert sum(summary["by_category"].values()) == len(primary)
    for name, d in summary["datasets"].items():
        rows = primary.loc[primary["dataset"] == name, "source_row"].dropna()
        assert d["affected_records"] == rows.nunique()
        assert d["records"] == d["primary_records"] + d["duplicate_copies"]


# ---------- Safety ----------

def test_raw_files_are_unchanged(generated_copy):
    before = _hashes(generated_copy / "raw" / B)
    detect_business(B, generated_copy, part_format=F.PickleFormat())
    assert _hashes(generated_copy / "raw" / B) == before


def test_only_the_detection_folder_is_written(generated_copy):
    processed = generated_copy / "processed" / B
    processed.mkdir(parents=True)
    (processed / "sales.parquet").write_bytes(b"previous processed output")
    reports = generated_copy / "quality_reports" / B
    reports.mkdir(parents=True)
    (reports / "profiling_report.json").write_text("{}", encoding="utf-8")
    result = detect_business(B, generated_copy, part_format=F.PickleFormat())
    assert (processed / "sales.parquet").read_bytes() == b"previous processed output"
    assert (reports / "profiling_report.json").read_text(encoding="utf-8") == "{}"
    assert sorted(p.name for p in reports.iterdir()) == ["detection", "profiling_report.json"]
    assert sorted(p.name for p in result.folder.iterdir()) == ["detection_summary.json", "findings.pkl"]


def test_existing_outputs_need_overwrite(tmp_path):
    data_dir = write_dataset(tmp_path / "data", TINY)
    detect_business(B, data_dir, part_format=F.PickleFormat())
    with pytest.raises(FileExistsError):
        detect_business(B, data_dir, part_format=F.PickleFormat())
    detect_business(B, data_dir, part_format=F.PickleFormat(), overwrite=True)


def test_failed_run_preserves_previous_reports(tmp_path, monkeypatch):
    data_dir = write_dataset(tmp_path / "data", TINY)
    first = detect_business(B, data_dir, part_format=F.PickleFormat())
    before = _hashes(first.folder)

    def broken_combine(self, *args, **kwargs):
        raise RuntimeError("simulated failure while combining findings")

    monkeypatch.setattr(F.FindingsWriter, "combine", broken_combine)
    with pytest.raises(RuntimeError, match="simulated failure"):
        detect_business(B, data_dir, part_format=F.PickleFormat(), overwrite=True)
    assert _hashes(first.folder) == before
    reports = data_dir / "quality_reports" / B
    assert sorted(p.name for p in reports.iterdir()) == ["detection"]      # no staging or part files left


def test_interrupted_run_blocks_the_next_one(tmp_path):
    data_dir = write_dataset(tmp_path / "data", TINY)
    leftover = data_dir / "quality_reports" / B / ".detection.backup-old"
    leftover.mkdir(parents=True)
    with pytest.raises(InterruptedRunFound):
        detect_business(B, data_dir, part_format=F.PickleFormat())


def test_text_outputs_use_unix_line_endings(tmp_path):
    data_dir = write_dataset(tmp_path / "data", TINY)
    result = detect_business(B, data_dir, write_csv=True, part_format=F.PickleFormat())
    assert b"\r\n" not in result.summary_path.read_bytes()
    assert b"\r\n" not in (result.folder / "findings.csv").read_bytes()
    assert json.loads(result.summary_path.read_text(encoding="utf-8")) == result.summary


def test_invalid_chunk_size(tmp_path):
    data_dir = write_dataset(tmp_path / "data", TINY)
    with pytest.raises(ValueError):
        detect_business(B, data_dir, chunk_size=0, part_format=F.PickleFormat())


def test_contract_rules_must_have_implementations(monkeypatch, tmp_path):
    from dataclasses import replace
    from pipeline.quality.config.fashion_retail import CONTRACT
    from pipeline.quality.contracts import IssueCategory, Level, RuleSpec, Severity, Dimension
    extra = RuleSpec("XYZ_UNKNOWN", Dimension.CONSISTENCY, "no implementation", (),
                     IssueCategory.INCONSISTENT_VALUES, Severity.LOW, Level.RECORD)
    marketing = replace(CONTRACT.table("marketing"), rules=CONTRACT.table("marketing").rules + (extra,))
    modified = replace(CONTRACT, tables={**CONTRACT.tables, "marketing": marketing})
    monkeypatch.setattr(detect_module, "get_contract", lambda business_id: modified)
    with pytest.raises(ValueError, match="XYZ_UNKNOWN"):
        detect_business(B, write_dataset(tmp_path / "data", TINY), part_format=F.PickleFormat())


# ---------- The command (Parquet, as in production) ----------

def test_command_line_run(generated_copy, capsys):
    assert main(["--business", B, "--data-dir", str(generated_copy), "--csv"]) == 0
    folder = detection_dir(B, generated_copy)
    assert sorted(p.name for p in folder.iterdir()) == ["detection_summary.json", "findings.csv",
                                                        "findings.parquet"]
    assert "Findings:" in capsys.readouterr().out
    assert main(["--business", B, "--data-dir", str(generated_copy)]) == 1          # needs --overwrite
    findings = F.ParquetFormat.read(folder / "findings.parquet")
    assert findings["finding_id"].is_unique
    assert pd.read_csv(folder / "findings.csv")["finding_id"].tolist() == findings["finding_id"].tolist()


def test_end_of_table_findings_are_produced_in_bounded_frames(tmp_path, monkeypatch):
    """The detector hands end-of-table findings to the writer in frames of at most chunk_size."""
    sizes: dict[str, list[int]] = {}
    original = F.FindingsWriter.finish_dataset

    def spy(self, dataset, end_findings):
        def watch(frames):
            for frame in frames:
                sizes.setdefault(dataset, []).append(len(frame))
                yield frame
        return original(self, dataset, watch(end_findings))

    added = {"marketing": [dict(TINY["marketing"][0]) for _ in range(3)],                 # 3 exact copies
             "customers": [dict(TINY["customers"][0], city=c) for c in ("Pune", "Goa")]}  # 2 conflicts
    monkeypatch.setattr(F.FindingsWriter, "finish_dataset", spy)
    small, _ = run(tmp_path / "small", add=added, chunk_size=1)
    assert sizes["marketing"] == [1, 1, 1] and sizes["customers"] == [1, 1]
    monkeypatch.undo()
    large, _ = run(tmp_path / "large", add=added, chunk_size=1_000)
    pd.testing.assert_frame_equal(small, large)
    assert len(small) == 5


# ---------- Malformed records and failures part-way through ----------

def _append_line(path, text):
    with path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(text)


@pytest.mark.parametrize("bad_line", ["S0000099,extra\n", "fashion_retail,S0000099\n"])
def test_records_with_wrong_field_count_stop_detection_before_anything_is_written(tmp_path, bad_line, capsys,
                                                                                  monkeypatch):
    data_dir = write_dataset(tmp_path / "data", TINY)
    sales = data_dir / "raw" / B / "sales.csv"
    _append_line(sales, bad_line)
    before = hashlib.sha256(sales.read_bytes()).hexdigest()
    with pytest.raises(detect_module.MalformedRecordsError, match=r"sales.csv: 1 record\(s\) do not have \d+ fields "
                                                                   r"\(source_row 5 has \d+\)"):
        detect_business(B, data_dir, part_format=F.PickleFormat())
    assert not (data_dir / "quality_reports").exists()
    assert hashlib.sha256(sales.read_bytes()).hexdigest() == before
    monkeypatch.setattr(detect_module, "ParquetFormat", F.PickleFormat)     # the command; pyarrow not needed here
    assert main(["--business", B, "--data-dir", str(data_dir)]) == 1
    assert "shifted, dropped or blank-filled" in capsys.readouterr().err


def test_extra_field_in_first_record_is_caught(tmp_path):
    """pandas would make the first column an index and shift every value of the file."""
    data_dir = write_dataset(tmp_path / "data", TINY)
    marketing = data_dir / "raw" / B / "marketing.csv"
    lines = marketing.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[1] = lines[1].rstrip("\n") + ",oops\n"
    marketing.write_text("".join(lines), encoding="utf-8", newline="")
    with pytest.raises(detect_module.MalformedRecordsError, match="source_row 1 has"):
        detect_business(B, data_dir, part_format=F.PickleFormat())


def test_record_numbers_of_the_shape_check_match_source_row(tmp_path):
    """Blank and unquoted whitespace-only lines are not records; a quoted blank value is.
    (The raw reader now refuses this file, so pandas is called directly to show its numbering.)"""
    from pipeline.ingestion import raw_reader
    path = tmp_path / "t.csv"
    path.write_text('a,b\n1,2\n\n   \n"x\n\ny",5\n"  "\n7,8\n', encoding="utf-8", newline="")
    count, examples, width = detect_module.malformed_records(path)
    rows = pd.read_csv(path, **raw_reader._read_kwargs())
    rows.insert(0, "source_row", range(1, len(rows) + 1))
    assert (count, examples, width) == (1, [(3, 1)], 2)
    assert rows.loc[rows["source_row"] == 3, "a"].item() == "  "          # the record pandas would blank-fill
    assert rows.loc[rows["source_row"] == 3, "b"].item() == ""            # ...silently


def test_failure_during_merge_closes_files_and_keeps_previous_reports(tmp_path, monkeypatch):
    import copy
    from tests.quality.test_findings import _Recording
    data = copy.deepcopy(TINY)
    data["customers"][0]["city"] = "Bombay"                                    # a few findings, so that
    data["customers"][1]["loyalty_tier"] = "gold "                             # merge sources are opened
    data_dir = write_dataset(tmp_path / "data", data)
    first = detect_business(B, data_dir, part_format=F.PickleFormat())
    before = _hashes(first.folder)
    real = F.FindingsWriter._combine_dataset

    def fail_after_first_batch(self, batches, *args):
        if next(iter(batches), None) is not None:      # sources are open (suspended) now
            raise OSError("simulated disk error during merge")
        return real(self, batches, *args)

    monkeypatch.setattr(F.FindingsWriter, "_combine_dataset", fail_after_first_batch)
    monkeypatch.setattr(F.FindingsWriter.__init__, "__defaults__", (2,))    # batch_rows 2: sources stay open
    fmt = _Recording()
    open_at_cleanup = []
    real_exit = outputs.StagedOutputs.__exit__

    def exit_and_record(self, *exc):
        open_at_cleanup.append(fmt.open_files)     # files still open when the staging folder is deleted
        return real_exit(self, *exc)

    monkeypatch.setattr(outputs.StagedOutputs, "__exit__", exit_and_record)
    with pytest.raises(OSError, match="simulated disk error"):
        detect_business(B, data_dir, part_format=fmt, overwrite=True)
    assert open_at_cleanup == [0]
    assert _hashes(first.folder) == before
    assert sorted(p.name for p in (data_dir / "quality_reports" / B).iterdir()) == ["detection"]
