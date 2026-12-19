"""analytics.data: refusals (gate, contract, fingerprints), the coverage indexes, and the rule that only
analytics/data.py reads processed data."""

import ast
import json

import pandas as pd
import pytest

from analytics.data import AMBIGUOUS_DATE, DATED, UNREADABLE_DATE, AnalyticsInputError, load_dataset, scope_coverage
from analytics import periods as P
from core.paths import PROJECT_ROOT
from pipeline.quality import clean_log as L
from tests.analytics.conftest import B, tiny_tables, write_dataset

FMT = L.PickleTableFormat()


def _summary_path(data_dir):
    return data_dir / "quality_reports" / B / "validation" / "validation_summary.json"


def _edit_summary(data_dir, **changes):
    path = _summary_path(data_dir)
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary.update(changes)
    path.write_text(json.dumps(summary), encoding="utf-8")


def _refused(data_dir, *fragments):
    with pytest.raises(AnalyticsInputError) as error:
        load_dataset(B, data_dir, FMT)
    for fragment in fragments:
        assert fragment in str(error.value), str(error.value)
    return str(error.value)


# ---------- loading and refusals ----------

def test_loads_a_validated_dataset(tiny):
    assert tiny.business_id == B and tiny.gate == "PASS_WITH_WARNINGS" and tiny.contract_version == "1.2.0"
    assert len(tiny.table("sales")) == 5 and len(tiny.table("returns")) == 3
    assert set(tiny.fingerprint["inputs_sha256"]) == {f"{k}/{n}" for k in ("processed", "quarantine")
                                                      for n in ("products", "customers", "sales", "returns",
                                                                "inventory", "expenses", "marketing")} | {"cleaning_log"}
    assert len(tiny.fingerprint["digest"]) == 64
    with pytest.raises(TypeError):
        tiny.tables["sales"] = None                      # read-only mapping


def test_refuses_fail_gate(tiny_dir):
    _edit_summary(tiny_dir, gate="FAIL")
    _refused(tiny_dir, "validation gate is 'FAIL'")


def test_refuses_unknown_gate(tiny_dir):
    _edit_summary(tiny_dir, gate="MAYBE")
    _refused(tiny_dir, "validation gate")


def test_refuses_wrong_contract_version(tiny_dir):
    _edit_summary(tiny_dir, contract_version="1.1.0")
    _refused(tiny_dir, "contract versions differ", "validation summary 1.1.0")


def test_refuses_when_analytics_does_not_support_the_live_contract(tiny_dir, monkeypatch):
    import analytics.data as data
    monkeypatch.setattr(data, "SUPPORTED_CONTRACT_VERSION", "9.9.9")
    _refused(tiny_dir, "contract versions differ", "analytics 9.9.9")


def test_refuses_other_business_or_report(tiny_dir):
    _edit_summary(tiny_dir, business_id="cafe", report_type="cleaning")
    message = _refused(tiny_dir, "not a validation report", "for 'cafe'")
    assert message.count(";") >= 1                         # every problem is listed


def test_refuses_without_summary(tiny_dir):
    _summary_path(tiny_dir).unlink()
    _refused(tiny_dir, "no validation summary")


def test_refuses_missing_table(tiny_dir):
    (tiny_dir / "processed" / B / "returns.pkl").unlink()
    _refused(tiny_dir, "missing input processed/returns")


@pytest.mark.parametrize("relative, key", [
    ("processed/fashion_retail/sales.pkl", "processed/sales"),
    ("processed/fashion_retail/quarantine/returns.pkl", "quarantine/returns"),
    ("quality_reports/fashion_retail/cleaning/cleaning_log.pkl", "cleaning_log"),
])
def test_refuses_a_file_changed_since_validation(tiny_dir, relative, key):
    with open(tiny_dir / relative, "ab") as handle:
        handle.write(b"\0")
    _refused(tiny_dir, f"{key} changed since validation")


def test_refuses_a_missing_fingerprint(tiny_dir):
    summary = json.loads(_summary_path(tiny_dir).read_text(encoding="utf-8"))
    del summary["inputs_sha256"]["processed/sales"]
    _summary_path(tiny_dir).write_text(json.dumps(summary), encoding="utf-8")
    _refused(tiny_dir, "no fingerprint for processed/sales")


def test_lists_every_problem_and_loads_nothing(tiny_dir):
    _edit_summary(tiny_dir, gate="FAIL", contract_version="1.0.0")
    (tiny_dir / "processed" / B / "sales.pkl").write_bytes(b"changed")
    message = _refused(tiny_dir, "gate", "contract versions differ", "processed/sales changed")
    assert message.startswith("Analytics refused to load the data")


def test_refuses_a_file_changed_during_the_load(tiny_dir, monkeypatch):
    original = L.PickleTableFormat.read
    target = tiny_dir / "processed" / B / "marketing.pkl"

    def read_then_change(self, path, columns):
        frame = original(self, path, columns)
        if path == target:
            with open(target, "ab") as handle:
                handle.write(b"\0")
        return frame

    monkeypatch.setattr(L.PickleTableFormat, "read", read_then_change)
    _refused(tiny_dir, "inputs changed while loading", "processed/marketing")


def test_never_writes(tiny_dir):
    before = sorted((p, p.stat().st_mtime_ns) for p in tiny_dir.rglob("*") if p.is_file())
    load_dataset(B, tiny_dir, FMT)
    assert sorted((p, p.stat().st_mtime_ns) for p in tiny_dir.rglob("*") if p.is_file()) == before


# ---------- coverage indexes ----------

QUARANTINE = {
    "sales": [
        {"source_row": 101, "sale_id": "S0000099", "order_id": "O0000099", "order_date": "2026-03-12",
         "customer_id": "C000001", "product_id": "P0001", "quantity": "2", "unit_price": "1,000.00",
         "discount_amount": "0", "net_amount": "1,000.00", "channel": "Online", "payment_method": ""},
        {"source_row": 102, "sale_id": "S0000098", "order_id": "O0000098", "order_date": "05/03/2026",
         "customer_id": "C000001", "product_id": "P0002", "quantity": "1", "unit_price": "500",
         "discount_amount": "0", "net_amount": "500", "channel": "store", "payment_method": "upi"},
        {"source_row": 103, "sale_id": "S0000097", "order_id": "O0000097", "order_date": "not a date",
         "customer_id": "C000001", "product_id": "P9999", "quantity": "1", "unit_price": "x",
         "discount_amount": "0", "net_amount": "abc", "channel": "store", "payment_method": "upi"},
    ],
    "returns": [
        {"source_row": 201, "return_id": "R000099", "sale_id": "S0000004", "return_date": "2026-03-25",
         "quantity": "1", "refund_amount": "300", "reason": "defective"},
        {"source_row": 202, "return_id": "R000098", "sale_id": "S0000099", "return_date": "2026-03-28",
         "quantity": "1", "refund_amount": "450", "reason": "size_issue"},
        {"source_row": 203, "return_id": "R000097", "sale_id": "S0000777", "return_date": "2026-03-29",
         "quantity": "1", "refund_amount": "100", "reason": "size_issue"},
    ],
}


def _log(source_row, record_key, evidence, dataset="sales"):
    return {"log_id": f"{dataset}:r{source_row}", "dataset": dataset, "business_id": B, "source_row": source_row,
            "record_key": record_key, "column": None, "action": "removed_duplicate", "cleaning_rule": "CLN_DUP_EXACT",
            "detection_rule": "GEN_DUPLICATE_EXACT", "finding_ids": "F1", "original_value": None,
            "corrected_value": None, "reason": "exact duplicate", "evidence": evidence}


LOG = [
    _log(301, "S0000001", "identical to source_row 1"),             # copy of processed S0000001 (March, Dresses)
    _log(302, "S0000002", "identical to source_row 1"),             # key differs from the named record: not placed
    _log(303, "S0000003", "same as row 3"),                         # evidence not understood: not placed
    _log(304, "S0000099", "identical to source_row 101"),           # copy of a dated quarantined sale (March)
    _log(305, "R000002", "identical to source_row 2", "returns"),   # copy of processed R000002 (May)
    {**_log(306, "S0000001", "identical to source_row 1"), "action": "corrected"},   # not a removal: ignored
]


@pytest.fixture
def covered(tmp_path):
    data_dir = write_dataset(tmp_path / "data", tiny_tables(), QUARANTINE, LOG)
    return load_dataset(B, data_dir, FMT)


def test_quarantine_index_reads_dates_amounts_and_attributes(covered):
    q = covered.quarantine["sales"].set_index("source_row")
    assert list(q["date_status"]) == [DATED, AMBIGUOUS_DATE, UNREADABLE_DATE]
    assert q.loc[101, "net_amount"] == 1000.0 and q.loc[101, "gross"] == 2000.0
    assert q.loc[101, "channel"] == "online" and q.loc[101, "payment_method"] == "unknown"
    assert q.loc[101, "category"] == "Dresses" and q.loc[101, "subcategory"] == "Midi Dress"
    assert q.loc[102, "category"] == "Tops" and q.loc[102, "subcategory"] == "unknown"
    assert pd.isna(q.loc[103, "category"]) and pd.isna(q.loc[103, "net_amount"])       # unknown product, unreadable


def test_quarantined_returns_take_the_attributes_of_their_sale(covered):
    q = covered.quarantine["returns"].set_index("source_row")
    assert (q.loc[201, "category"], q.loc[201, "channel"], q.loc[201, "sale_date_status"]) == ("Dresses", "online", DATED)
    assert str(q.loc[201, "sale_date"].date()) == "2026-03-15"                  # processed S0000004
    assert (q.loc[202, "category"], str(q.loc[202, "sale_date"].date())) == ("Dresses", "2026-03-12")  # quarantined sale
    assert pd.isna(q.loc[203, "category"]) and pd.isna(q.loc[203, "sale_date"])                       # unknown sale


def test_coverage_of_an_unfiltered_scope(covered):
    march = P.month("2026-03", covered.window)
    c = scope_coverage(covered, ("sales", "returns"), march, {})
    assert c["quarantined_excluded"]["sales"]["records"] == 1
    assert c["quarantined_excluded"]["sales"]["amounts"]["net_amount"]["readable_total"] == 1000.0
    assert c["quarantined_excluded"]["returns"]["records"] == 3
    assert c["quarantined_excluded"]["returns"]["amounts"]["refund_amount"]["readable_total"] == 850.0
    undated = c["undated_quarantined"]["sales"]
    assert (undated["records"], undated["ambiguous_date"], undated["unreadable_date"]) == (2, 1, 1)
    assert undated["amounts"]["net_amount"] == {"readable_total": 500.0, "unreadable_records": 1}
    assert any("cannot be placed in a period" in note for note in c["notes"])
    assert "unattributable_quarantined" not in c


def test_coverage_of_a_filtered_scope(covered):
    march = P.month("2026-03", covered.window)
    c = scope_coverage(covered, ("sales", "returns"), march, {"category": "Dresses"})
    assert c["quarantined_excluded"]["sales"]["records"] == 1
    assert c["quarantined_excluded"]["returns"]["records"] == 2                  # 201 and 202
    assert c["unattributable_quarantined"]["returns"]["records"] == 1            # 203: its sale is unknown
    assert c["undated_quarantined"]["sales"]["records"] == 1                     # 103: no date, category unknown
    assert c["undated_quarantined"]["sales"]["attribute_undetermined"] == 1
    tops = scope_coverage(covered, ("sales",), march, {"category": "Tops"})
    assert tops["quarantined_excluded"]["sales"]["records"] == 0
    assert tops["undated_quarantined"]["sales"]["records"] == 2                  # 102 (Tops) and 103 (unknown)


def test_cohort_coverage_places_returns_by_their_sale_date(covered):
    feb = P.month("2026-02", covered.window)
    march = P.month("2026-03", covered.window)
    assert scope_coverage(covered, ("returns",), feb, {}, "cohort")["quarantined_excluded"]["returns"]["records"] == 0
    assert scope_coverage(covered, ("returns",), march, {}, "cohort")["quarantined_excluded"]["returns"]["records"] == 2


def test_removed_duplicates_are_placed_only_when_certain(covered):
    r = covered.removed.set_index("source_row")
    assert len(r) == 5                                                          # the 'corrected' entry is ignored
    assert bool(r.loc[301, "placed"]) and r.loc[301, "category"] == "Dresses"
    assert not r.loc[302, "placed"] and not r.loc[303, "placed"]
    assert bool(r.loc[304, "placed"]) and str(r.loc[304, "date"].date()) == "2026-03-12"
    assert bool(r.loc[305, "placed"]) and str(r.loc[305, "date"].date()) == "2026-05-02"
    march = P.month("2026-03", covered.window)
    c = scope_coverage(covered, ("sales", "returns"), march, {})
    assert c["removed_exact_duplicates"]["sales"] == {"in_scope": 2, "not_placed_window_wide": 2}
    assert c["removed_exact_duplicates"]["returns"] == {"in_scope": 0, "not_placed_window_wide": 0}
    tops = scope_coverage(covered, ("sales",), march, {"category": "Tops"})
    assert tops["removed_exact_duplicates"]["sales"]["in_scope"] == 0


def test_removed_duplicate_placement_is_deterministic(tmp_path):
    first = load_dataset(B, write_dataset(tmp_path / "a", tiny_tables(), QUARANTINE, LOG), FMT).removed
    second = load_dataset(B, write_dataset(tmp_path / "b", tiny_tables(), QUARANTINE, list(reversed(LOG))), FMT).removed
    key = ["dataset", "source_row"]
    assert first.sort_values(key).reset_index(drop=True).equals(second.sort_values(key).reset_index(drop=True))


def test_approved_empty_values_and_flags_in_scope(tmp_path):
    tables = tiny_tables()
    tables["sales"][3]["dq_flags"] = "SAL_PAYMENT_METHOD_EMPTY"
    ds = load_dataset(B, write_dataset(tmp_path / "data", tables), FMT)
    march = P.month("2026-03", ds.window)
    c = scope_coverage(ds, ("sales",), march, {})
    assert c["approved_empty_values"]["sales.payment_method"]["records_in_scope"] == 1      # S0000004
    assert c["approved_empty_values"]["sales.payment_method"]["treatment"] == "reported as unknown"
    assert c["approved_empty_values"]["products.subcategory"]["sales_lines_in_scope"] == 1  # S0000002 (P0002)
    assert c["approved_empty_values"]["sales.customer_id"]["records_in_scope"] == 0
    assert c["flags_in_scope"]["sales"] == {"SAL_PAYMENT_METHOD_EMPTY": 1}


# ---------- only analytics/data.py reads processed data ----------

PROCESSED_READERS = {"read_parquet", "ParquetTableFormat", "PickleTableFormat", "processed_dir", "read_table",
                     "ParquetFile", "ParquetDataset"}
NOT_PROJECT_CODE = {".venv", "venv", "env", "node_modules", ".git", "__pycache__", "data", ".pytest_cache"}
ALLOWED = ("analytics/data.py", "core/paths.py")                 # the reader, and where the path is defined
ALLOWED_FOLDERS = ("pipeline/quality/", "tests/", "Claude outputs/")   # Stage 2 producers/validator; tests; local helpers
# ml/data.py may call read_parquet only for the verified daily marts (manifest, data fingerprint and
# SHA-256 checked first); its processed tables come through analytics.data.load_dataset.
ALLOWED_READS = {"ml/data.py": {"read_parquet"}}


def _uses_processed_reader(source: str) -> list:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id in PROCESSED_READERS:
            found.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in PROCESSED_READERS:
            found.append(node.attr)
        elif isinstance(node, ast.alias) and (node.name.split(".")[-1] in PROCESSED_READERS
                                              or node.name in ("pyarrow.parquet", "pyarrow.dataset")):
            found.append(node.name)
        elif isinstance(node, ast.ImportFrom) and node.module in ("pyarrow.parquet", "pyarrow.dataset", "pyarrow"):
            found.append(node.module)
    return found


def test_checker_finds_processed_readers():
    assert _uses_processed_reader("import pandas as pd\npd.read_parquet('x')") == ["read_parquet"]
    assert _uses_processed_reader("from core.paths import processed_dir")
    assert _uses_processed_reader("import pyarrow.parquet as pq")
    assert not _uses_processed_reader("import pandas as pd\npd.read_csv('x')")


def test_only_analytics_data_reads_processed_data():
    offenders = {}
    for path in PROJECT_ROOT.rglob("*.py"):
        relative = path.relative_to(PROJECT_ROOT)
        posix = relative.as_posix()
        if NOT_PROJECT_CODE.intersection(relative.parts) or posix in ALLOWED or posix.startswith(ALLOWED_FOLDERS):
            continue
        found = [n for n in _uses_processed_reader(path.read_text(encoding="utf-8"))
                 if n not in ALLOWED_READS.get(posix, ())]
        if found:
            offenders[posix] = found
    assert not offenders, offenders
    assert _uses_processed_reader((PROJECT_ROOT / "analytics" / "data.py").read_text(encoding="utf-8"))


# ---------- CP 3.3 additions: validation view, table format, re-verification ----------

def test_dataset_keeps_the_validation_check_summary_and_its_table_format(tiny_dir, pipeline_ds):
    from analytics.data import load_dataset as load
    fmt = L.PickleTableFormat()
    ds = load(B, tiny_dir, fmt)
    assert ds.table_format is fmt
    assert dict(ds.validation) == {"failed_by_severity": {"blocking": 0, "warning": 0}, "checks": {}}
    checks = pipeline_ds.validation["checks"]
    assert checks and all({"severity", "checked", "failed"} <= set(c) for c in checks.values())
    assert sum(c["failed"] for c in checks.values() if c["severity"] == "warning") >= 0
    assert pipeline_ds.validation["failed_by_severity"]["warning"] == pipeline_ds.warnings


def test_verify_inputs_unchanged(tiny_dir):
    from analytics.data import verify_inputs_unchanged
    ds = load_dataset(B, tiny_dir, L.PickleTableFormat())
    verify_inputs_unchanged(ds, tiny_dir)                                 # unchanged: no error
    path = tiny_dir / "processed" / B / "quarantine" / "returns.pkl"
    original = path.read_bytes()
    path.write_bytes(original + b"\0")
    with pytest.raises(AnalyticsInputError, match="quarantine/returns changed since it was loaded"):
        verify_inputs_unchanged(ds, tiny_dir)
    path.write_bytes(original)
    summary_path = tiny_dir / "quality_reports" / B / "validation" / "validation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_path.write_text(json.dumps({**summary, "gate": "FAIL"}), encoding="utf-8")
    with pytest.raises(AnalyticsInputError, match="FAIL"):
        verify_inputs_unchanged(ds, tiny_dir)
    summary["inputs_sha256"]["cleaning_log"] = "0" * 64
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(AnalyticsInputError, match="no longer records the loaded fingerprint for cleaning_log"):
        verify_inputs_unchanged(ds, tiny_dir)


def test_dataset_field_defaults_are_valid_on_python_3_11():
    """Regression (CP 3.3): Python 3.11's dataclasses refuse a default whose type is unhashable (mappingproxy became
    hashable only in 3.12), so a MappingProxyType default broke importing analytics.data there. Defaults must be
    hashable values or default factories; the validation default is a fresh, read-only empty mapping."""
    import dataclasses
    from types import MappingProxyType

    from analytics.data import AnalyticsDataset
    for f in dataclasses.fields(AnalyticsDataset):
        if f.default is not dataclasses.MISSING:
            assert type(f.default).__hash__ is not None, f.name            # the check Python 3.11 applies
            hash(f.default)
    validation = next(f for f in dataclasses.fields(AnalyticsDataset) if f.name == "validation")
    assert validation.default is dataclasses.MISSING
    made = validation.default_factory()
    assert isinstance(made, MappingProxyType) and dict(made) == {}
    with pytest.raises(TypeError):
        made["checks"] = {}                                                 # still read-only
