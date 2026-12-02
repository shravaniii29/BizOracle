"""Data quality detection for one business: findings only, no cleaning.

Usage (from the project root):
    python -m pipeline.quality.detect --business fashion_retail
    python -m pipeline.quality.detect --business fashion_retail --chunk-size 20000 --csv --overwrite

Reads:   data/raw/<business_id>/*.csv  (read-only, in chunks)
Writes:  data/quality_reports/<business_id>/detection/
             findings.parquet          one row per finding, sorted
             findings.csv              only with --csv
             detection_summary.json    counts, not-checkable/postponed checks, evidence
Never:   writes anywhere else, changes raw files, or reads the evaluation answer key.

Tables are processed one at a time in the contract's load order, each read once in
chunks. Results do not depend on the chunk size.

Before anything is created, every raw file is checked for records whose number of fields
differs from the header. pandas would silently shift (extra field in the first record),
drop (extra field later) or blank-fill (missing fields) such values, so detection stops with
a clear message instead of reporting on corrupted data.
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from core.businesses import get_business
from core.paths import DATA_DIR, quality_reports_dir
from pipeline.ingestion.raw_reader import (
    MalformedRecordsError,
    file_sha256,
    find_malformed_records,
    iter_raw_chunks,
    raw_table_path,
    read_header,
)
from pipeline.ingestion.raw_reader import check_record_shapes as check_file_shapes
from pipeline.quality.config import get_contract
from pipeline.quality.contracts import validate_contract
from pipeline.quality.detect_table import IMPLEMENTED_TABLE_RULES, TableDetector
from pipeline.quality.findings import FindingsWriter, ParquetFormat
from pipeline.quality.outputs import InterruptedRunFound, OutputReplaceError, StagedOutputs, write_json

DEFAULT_CHUNK_SIZE = 50_000
DETECTION_FOLDER = "detection"


@dataclass
class DetectionResult:
    folder: Path
    findings_path: Path
    summary_path: Path
    summary: dict


def detection_dir(business_id: str, data_dir: Path = DATA_DIR) -> Path:
    return quality_reports_dir(business_id, data_dir) / DETECTION_FOLDER


# The record-shape check lives in the raw reader (every read path uses it); detection runs it for
# all files up front, so nothing is written when any file is malformed, and lists every problem.
malformed_records = find_malformed_records


class MalformedInputsError(MalformedRecordsError):
    """One or more raw files have malformed records; detection wrote nothing."""

    def __init__(self, errors: list):
        self.errors = errors
        ValueError.__init__(self, "Detection stopped before writing anything, because these records would be read "
                                  "with shifted, dropped or blank-filled values: "
                            + "; ".join(e.summary for e in errors))


def check_record_shapes(paths: dict) -> None:
    errors = []
    for path in paths.values():
        try:
            check_file_shapes(path)
        except MalformedRecordsError as error:
            errors.append(error)
    if errors:
        raise MalformedInputsError(errors)


def check_contract(contract) -> None:
    problems = validate_contract(contract)
    unimplemented = sorted({r.rule_id for t in contract.tables.values() for r in t.rules} - IMPLEMENTED_TABLE_RULES)
    if unimplemented:
        problems.append(f"rules without a detection implementation: {unimplemented}")
    if problems:
        raise ValueError("Contract problems: " + "; ".join(problems))


def detect_business(business_id: str, data_dir: Path = DATA_DIR, chunk_size: int = DEFAULT_CHUNK_SIZE,
                    overwrite: bool = False, write_csv: bool = False, part_format=None) -> DetectionResult:
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    data_dir = Path(data_dir)
    contract = get_contract(business_id)
    check_contract(contract)
    business = get_business(business_id)
    window = (pd.Timestamp(business.start_date), pd.Timestamp(business.end_date))
    part_format = part_format or ParquetFormat()
    referenced = {fk.references_table for t in contract.tables.values() for fk in t.foreign_keys}
    target = detection_dir(business_id, data_dir)

    # Check every input exists before creating anything.
    paths = {name: raw_table_path(business_id, name, data_dir) for name in contract.load_order}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Raw files not found: {missing}")
    check_record_shapes(paths)

    with StagedOutputs(business_id, data_dir, overwrite=overwrite, targets=(target,)) as staged:
        folder = staged.staged(target)
        indexes, detectors, raw_files = {}, {}, {}
        writer = FindingsWriter(folder, part_format, {})
        for name in contract.load_order:
            path = paths[name]
            sha_before = file_sha256(path)
            header = read_header(path)
            detector = TableDetector(name, contract, header, indexes, window, build_parent_index=name in referenced)
            writer.column_orders[name] = detector.column_order
            writer.start_dataset(name)
            writer.add(name, detector.dataset_findings())
            for chunk in iter_raw_chunks(path, chunk_size):
                writer.add(name, detector.process(chunk))
            writer.finish_dataset(name, detector.finish(path, chunk_size))
            if detector.parent is not None:
                indexes[name] = detector.parent
            if file_sha256(path) != sha_before:
                raise RuntimeError(f"{path.name} changed while detection was running; nothing was published")
            raw_files[name] = {"file": path.name, "sha256": sha_before, "records": detector.stats.records}
            detectors[name] = detector
        findings_path = folder / f"findings{part_format.suffix}"
        writer.combine(findings_path, folder / "findings.csv" if write_csv else None)
        summary = build_summary(contract, detectors, writer, raw_files)
        write_json(summary, folder / "detection_summary.json", business_id, data_dir)
        staged.commit()
    return DetectionResult(target, target / findings_path.name, target / "detection_summary.json", summary)


def _sorted_counter(counter) -> dict:
    return {k: int(v) for k, v in sorted(counter.items())}


def build_summary(contract, detectors: dict, writer: FindingsWriter, raw_files: dict) -> dict:
    datasets, totals = {}, {"findings": 0, "primary": 0, "secondary": 0}
    by_category, by_severity, by_rule = {}, {}, {}
    for name, detector in detectors.items():
        counts = writer.counts.get(name)
        s = detector.stats
        records = s.records
        affected = counts.affected_records if counts else 0
        primary_records = records - s.duplicate_copies
        datasets[name] = {
            "records": records,
            "primary_records": primary_records,
            "duplicate_copies": s.duplicate_copies,
            "findings": counts.findings if counts else 0,
            "primary_findings": counts.primary if counts else 0,
            "secondary_findings": counts.secondary if counts else 0,
            "affected_records": affected,
            "affected_records_percent": round(affected / records * 100, 3) if records else 0.0,
            "by_category": _sorted_counter(counts.by_category) if counts else {},
            "by_severity": _sorted_counter(counts.by_severity) if counts else {},
            "by_rule": _sorted_counter(counts.by_rule) if counts else {},
            "secondary_by_rule": _sorted_counter(counts.secondary_by_rule) if counts else {},
            "duplicates": {"exact": s.exact_duplicates, "conflicting": s.conflicting_duplicates},
            "not_checkable": [{"rule_id": r, "reason": why, "count": int(n)}
                              for (r, why), n in sorted(s.not_checkable.items()) if n],
            "postponed_to_post_cleaning_validation": _sorted_counter(s.postponed),
            "date_order_evidence_reported_only": {c: _sorted_counter(v) for c, v in
                                                  sorted(s.date_order_evidence.items()) if sum(v.values())},
            "missing_columns": detector.missing_columns,
            "unexpected_columns": detector.unexpected_columns,
            "notes": s.notes,
        }
        if counts:
            totals["findings"] += counts.findings
            totals["primary"] += counts.primary
            totals["secondary"] += counts.secondary
            for target, source in ((by_category, counts.by_category), (by_severity, counts.by_severity),
                                   (by_rule, counts.by_rule)):
                for k, v in source.items():
                    target[k] = target.get(k, 0) + int(v)
    return {
        "report_type": "detection",
        "business_id": contract.business_id,
        "contract_version": contract.contract_version,
        "notes": [
            "Detection only: nothing was cleaned, corrected or removed.",
            "Counts by category, severity and rule include primary findings only; secondary findings "
            "(caused by another finding on the same record) are listed separately.",
            "source_row is the 1-based CSV data-record number, header excluded.",
            "Ambiguous dates are reported, never resolved; day/month evidence is information only.",
        ],
        "raw_files": raw_files,
        "totals": totals,
        "by_category": dict(sorted(by_category.items())),
        "by_severity": dict(sorted(by_severity.items())),
        "by_rule": dict(sorted(by_rule.items())),
        "datasets": datasets,
    }


def _print_summary(result: DetectionResult) -> None:
    s = result.summary
    t = s["totals"]
    print(f"\nData quality detection - {s['business_id']} (contract {s['contract_version']})")
    print(f"Findings: {t['findings']:,} ({t['primary']:,} primary, {t['secondary']:,} secondary)\n")
    print(f"{'dataset':<12}{'records':>10}{'primary findings':>18}{'affected records':>18}")
    for name, d in s["datasets"].items():
        print(f"{name:<12}{d['records']:>10,}{d['primary_findings']:>18,}"
              f"{d['affected_records']:>11,} ({d['affected_records_percent']:.1f}%)")
    print("\nBy category:", ", ".join(f"{k} {v:,}" for k, v in s["by_category"].items()))
    print("By severity:", ", ".join(f"{k} {v:,}" for k, v in s["by_severity"].items()))
    print(f"\nOutputs: {result.folder}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect data quality issues (no cleaning).")
    parser.add_argument("--business", required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--csv", action="store_true", help="also write findings.csv")
    parser.add_argument("--overwrite", action="store_true", help="replace previous detection outputs")
    args = parser.parse_args(argv)
    try:
        result = detect_business(args.business, args.data_dir, args.chunk_size, args.overwrite, args.csv)
    except (FileExistsError, FileNotFoundError, ValueError, InterruptedRunFound, OutputReplaceError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    _print_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
