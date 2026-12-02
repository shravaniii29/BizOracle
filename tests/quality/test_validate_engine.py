"""Post-cleaning validation end to end (Stage 2.4).

Each test writes a small dataset, runs detection and cleaning (Stage 2.2 / 2.3, test formats) and then
validation. Violations are planted either in the raw data (where cleaning keeps them) or directly in a
processed output (where cleaning would never produce them), and each must be reported exactly once.
"""

import copy
import json
import pickle

import pandas as pd
import pytest

import pipeline.quality.validate as validate_module
from pipeline.ingestion.raw_reader import read_header
from pipeline.quality import clean_log as L
from pipeline.quality import validate_rules as V
from pipeline.quality.config.fashion_retail import CONTRACT
from pipeline.quality.detect import detect_business
from pipeline.quality.findings import PickleFormat
from pipeline.quality.validate import RESULT_COLUMNS, ValidationInputError, main, validate_business
from tests.quality.test_clean_engine import clean, detect, make_data, raw_hashes
from tests.quality.test_detect_table import TINY

B = "fashion_retail"

# TINY with an inventory that agrees with its sales and returns (V6: both returns are restockable).
VALID = copy.deepcopy(TINY)


def _inv(date, product, opening, received, returned, sold, closing, reorder="3"):
    return dict(snapshot_date=date, product_id=product, opening_stock=str(opening), units_received=str(received),
                units_returned=str(returned), units_sold=str(sold), closing_stock=str(closing), reorder_point=reorder,
                is_stockout=str(closing == 0))


VALID["inventory"] = [
    _inv("2026-03-05", "P0001", 10, 0, 1, 2, 9),        # R000001 returned the same day; S0000001 sold 2
    _inv("2026-03-06", "P0001", 9, 5, 0, 1, 13),        # S0000003
    _inv("2026-03-07", "P0001", 13, 0, 0, 0, 13),
    _inv("2026-03-08", "P0001", 13, 0, 1, 0, 14),       # R000002
    _inv("2026-03-05", "P0002", 1, 0, 0, 1, 0, "2"),    # S0000002, stockout
    _inv("2026-06-30", "P0002", 12, 0, 0, 10, 2, "2"),  # S0000004
]


class Run:
    def __init__(self, data_dir, result=None):
        self.data_dir, self.result = data_dir, result

    @property
    def summary(self):
        return self.result.summary

    @property
    def results(self):
        return L.PickleTableFormat().read(self.data_dir / "quality_reports" / B / "validation" /
                                          "validation_results.pkl", RESULT_COLUMNS)

    def of(self, check_id, severity=None):
        r = self.results
        r = r[r.check_id == check_id]
        return r if severity is None else r[r.severity == severity]

    def failed(self, check_id):
        return self.summary["checks"][check_id]["failed"]


def prepare(tmp_path, changes=(), add=None, tables=None):
    data_dir = make_data(tmp_path, changes, add, tables=tables or VALID)
    detect(data_dir)
    clean(data_dir)
    return data_dir


def run(data_dir, overwrite=True, csv=False):
    return Run(data_dir, validate_business(B, data_dir, overwrite=overwrite, write_csv=csv,
                                           table_format=L.PickleTableFormat()))


def _path(data_dir, kind, table):
    base = data_dir / "processed" / B
    return base / f"{table}.pkl" if kind == "processed" else base / "quarantine" / f"{table}.pkl"


def rewrite(data_dir, table, change, kind="processed"):
    """Plant a violation directly in a processed output (cleaning would never produce it)."""
    columns = (L.processed_columns(CONTRACT.table(table)) if kind == "processed"
               else L.quarantine_columns(read_header(data_dir / "raw" / B / f"{table}.csv")))
    frame = L.PickleTableFormat().read(_path(data_dir, kind, table), columns)
    frame = change(frame) if callable(change) else frame
    writer = L.TableWriter(_path(data_dir, kind, table), L.PickleTableFormat(), columns)
    writer.append(frame)
    writer.close()


def setcell(source_row, column, value):
    def change(frame):
        frame.loc[frame.source_row == source_row, column] = value
        return frame
    return change


# ---------- clean data, gate ----------

def test_consistent_data_passes_with_no_results(tmp_path):
    data_dir = prepare(tmp_path)
    out = run(data_dir)
    assert out.summary["gate"] == V.PASS and out.results.empty
    assert out.summary["failed_by_severity"] == {"blocking": 0, "warning": 0}
    for row in out.summary["totals_reconciliation"]:
        assert row["holds"] and row["difference"] == 0.0
    assert out.summary["unit_reconciliation"]["sales"]["holds"] and out.summary["unit_reconciliation"]["returns"]["holds"]
    # Boundaries in VALID: same-day return (R000001), returned quantity equal to the quantity sold (S0000001)
    assert out.summary["checks"]["VAL_RETURN_AFTER_SALE"]["checked"] == 2
    assert out.summary["checks"]["VAL_RETURN_QTY_NOT_ABOVE_SALE"]["checked"] == 1


def test_gate_pass_with_warnings_and_fail(tmp_path):
    warn = run(prepare(tmp_path / "w", [("sales", 0, "customer_id", "")]))
    assert warn.summary["gate"] == V.PASS_WITH_WARNINGS
    assert warn.of("VAL_APPROVED_EMPTY").result_id.tolist() == ["VAL_APPROVED_EMPTY:sales:r0000000001:customer_id"]
    data_dir = prepare(tmp_path / "f")
    rewrite(data_dir, "inventory", setcell(6, "units_sold", 11))
    fail = run(data_dir)
    assert fail.summary["gate"] == V.FAIL and fail.failed("VAL_TOTAL_SALES_UNITS") == 1


# ---------- totals reconciliation with D1 / D2 / D3 ----------

def test_totals_identity_with_separate_correction_effects(tmp_path):
    data_dir = prepare(tmp_path, [("sales", 0, "quantity", "-2"),            # D1: -2 -> 2, effect +4
                                  ("sales", 2, "unit_price", "114900.00"),   # D2: 114900 -> 1149, effect -113751
                                  ("returns", 0, "refund_amount", "-999.00")])   # D3: -999 -> 999, effect +1998
    out = run(data_dir)
    assert out.summary["gate"] == V.PASS
    totals = {(r["dataset"], r["metric"]): r for r in out.summary["totals_reconciliation"]}
    q = totals[("sales", "quantity")]
    assert (q["raw"], q["processed"], q["correction_effect_by_decision"]) == (10.0, 14.0, {"D1": 4.0})
    p = totals[("sales", "unit_price")]
    assert p["correction_effect_by_decision"] == {"D2": -113751.0} and p["processed"] == p["raw"] - 113751.0
    r = totals[("returns", "refund_amount")]
    assert (r["raw"], r["processed"], r["correction_effect_by_decision"]) == (0.0, 1998.0, {"D3": 1998.0})
    assert all(t["holds"] for t in totals.values())


def test_totals_count_quarantined_and_removed_once(tmp_path):
    add = {"sales": [dict(TINY["sales"][3])], "marketing": [dict(TINY["marketing"][0])]}   # two exact copies
    data_dir = prepare(tmp_path, [("sales", 2, "order_date", "06/03/2026")], add)       # S0000003 quarantined
    out = run(data_dir)
    totals = {(r["dataset"], r["metric"]): r for r in out.summary["totals_reconciliation"]}
    net = totals[("sales", "net_amount")]
    assert (net["raw"], net["processed"], net["quarantined"], net["removed"]) == (44926.1, 23787.1, 1149.0, 19990.0)
    assert totals[("marketing", "spend")]["removed"] == 40000.0 and all(t["holds"] for t in totals.values())
    assert out.failed("VAL_TOTALS") == 0 and out.failed("VAL_COUNTS") == 0


def test_totals_mismatch_is_blocking(tmp_path):
    data_dir = prepare(tmp_path)
    rewrite(data_dir, "expenses", setcell(1, "amount", 21001.0))
    out = run(data_dir)
    r = out.of("VAL_TOTALS")
    assert r.result_id.tolist() == ["VAL_TOTALS:expenses:amount"] and r.source_row.isna().all()
    assert "difference 1.000000" in r.detail.iloc[0] and out.summary["gate"] == V.FAIL


# ---------- each planted violation reported exactly once ----------

BLOCKING_CASES = {
    "VAL_KEY_UNIQUE": ("marketing", setcell(2, "spend_id", "M00001"), "VAL_KEY_UNIQUE:marketing:r0000000002"),
    "VAL_FK": ("returns", setcell(1, "sale_id", "S0000099"), "VAL_FK:returns:r0000000001:sale_id"),
    "VAL_TOTAL_SALES_UNITS": ("inventory", setcell(6, "units_sold", 11), "VAL_TOTAL_SALES_UNITS:inventory:units_sold"),
    "VAL_TOTAL_RETURN_UNITS": ("returns", setcell(2, "reason", "defective"),
                               "VAL_TOTAL_RETURN_UNITS:inventory:units_returned"),
    "VAL_COUNTS": ("customers", setcell(2, "source_row", 1), "VAL_COUNTS:customers:records"),
}


@pytest.mark.parametrize("check_id", list(BLOCKING_CASES))
def test_blocking_violation_reported_once(tmp_path, check_id):
    table, change, result_id = BLOCKING_CASES[check_id]
    data_dir = prepare(tmp_path)
    rewrite(data_dir, table, change)
    out = run(data_dir)
    assert out.of(check_id).result_id.tolist() == [result_id]
    assert out.failed(check_id) == 1 and out.summary["gate"] == V.FAIL


def test_schema_mismatch_is_blocking(tmp_path):
    data_dir = prepare(tmp_path)
    path = _path(data_dir, "processed", "marketing")
    frame = L.PickleTableFormat().read(path, L.processed_columns(CONTRACT.table("marketing")))
    frame["clicks"] = frame["clicks"].astype("float64")
    with open(path, "wb") as handle:                         # written without the writer's type fixing
        pickle.dump(frame.drop(columns=["campaign"]), handle)
    out = run(data_dir)
    r = out.of("VAL_SCHEMA")
    assert r.result_id.tolist() == ["VAL_SCHEMA:marketing:processed"]
    assert "missing ['campaign']" in r.detail.iloc[0] and "clicks: float (expected integer)" in r.detail.iloc[0]


WARNING_CASES = {
    "VAL_LINE_ARITHMETIC": ("sales", setcell(1, "net_amount", 1990.0)),
    "VAL_PRICE_VS_LIST": ("sales", lambda f: setcell(3, "net_amount", 2500.0)(setcell(3, "unit_price", 2500.0)(f))),
    "VAL_ORDER_SAME_DATE": ("sales", setcell(2, "order_date", pd.Timestamp("2026-03-07"))),
    "VAL_REFUND_MATCHES_SALE": ("returns", setcell(1, "refund_amount", 500.0)),
    "VAL_RETURN_QTY_NOT_ABOVE_SALE": ("returns", lambda f: setcell(2, "refund_amount", 1998.0)(setcell(2, "quantity", 2)(f))),
    "VAL_RETURN_AFTER_SALE": ("returns", setcell(1, "return_date", pd.Timestamp("2026-03-04"))),
    "VAL_INVENTORY_BALANCE": ("inventory", setcell(3, "closing_stock", 12)),
    "VAL_INVENTORY_CARRY_FORWARD": ("inventory", lambda f: setcell(4, "closing_stock", 13)(setcell(4, "opening_stock", 12)(f))),
    "VAL_STOCKOUT_FLAG": ("inventory", setcell(5, "is_stockout", False)),
    "VAL_COST_BELOW_PRICE": ("products", setcell(2, "unit_cost", 2500.0)),
    "VAL_SUBCATEGORY_IN_CATEGORY": ("products", setcell(1, "subcategory", "Midi Dress")),
    "VAL_CLICKS_LE_IMPRESSIONS": ("marketing", setcell(1, "clicks", 300000)),
    "VAL_CHANNEL_MATCHES_CAMPAIGN": ("marketing", setcell(1, "campaign", "email_mar_launch")),
    "VAL_DATE_WINDOW": ("expenses", setcell(1, "expense_date", pd.Timestamp("2027-01-05"))),
}


@pytest.mark.parametrize("check_id", list(WARNING_CASES))
def test_warning_violation_reported_once(tmp_path, check_id):
    table, change = WARNING_CASES[check_id]
    data_dir = prepare(tmp_path)
    rewrite(data_dir, table, change)
    out = run(data_dir)
    assert len(out.of(check_id)) == 1 and out.failed(check_id) == 1, out.of(check_id)
    assert out.of(check_id).severity.tolist() == [V.WARNING]


def test_expense_outlier_kept_by_cleaning_is_a_warning(tmp_path):
    out = run(prepare(tmp_path, [("expenses", 5, "amount", "500000.00")]))
    assert out.of("VAL_EXPENSE_TYPICAL").result_id.tolist() == ["VAL_EXPENSE_TYPICAL:expenses:r0000000006"]
    assert out.summary["gate"] == V.PASS_WITH_WARNINGS


def test_refund_tolerance_boundary(tmp_path):
    data_dir = prepare(tmp_path)
    rewrite(data_dir, "returns", setcell(1, "refund_amount", 999.01))
    assert run(data_dir).failed("VAL_REFUND_MATCHES_SALE") == 0
    rewrite(data_dir, "returns", setcell(1, "refund_amount", 999.02))
    assert run(data_dir).failed("VAL_REFUND_MATCHES_SALE") == 1


# ---------- inventory reconciliation ----------

def test_inventory_gap_explained_by_a_quarantined_sale_is_info_only(tmp_path):
    out = run(prepare(tmp_path, [("sales", 2, "order_date", "06/03/2026")]))     # S0000003 quarantined
    r = out.of("VAL_INVENTORY_VS_SALES_DAY")
    assert r.result_id.tolist() == ["VAL_INVENTORY_VS_SALES_DAY:inventory:r0000000002"]
    assert r.severity.tolist() == [V.INFO]
    assert r.detail.iloc[0] == "explained: gap 1 (quarantined quantity 1 accounts for it)"
    gaps = out.summary["inventory_gaps"]["VAL_INVENTORY_VS_SALES_DAY"]
    assert gaps["classes"] == {"explained": 1, "unexplained": 0, "inventory lower": 0}
    assert out.summary["unit_reconciliation"]["sales"]["quarantined_sales_quantity"] == 1.0
    assert out.summary["gate"] == V.PASS                                 # explained gaps do not affect the gate
    assert out.summary["checks"]["VAL_INVENTORY_VS_SALES_DAY"]["failed"] == 0


def test_quarantined_quantity_smaller_than_the_gap_is_unexplained(tmp_path):
    data_dir = prepare(tmp_path, [("sales", 2, "order_date", "06/03/2026")])         # 1 unit quarantined
    rewrite(data_dir, "inventory", lambda f: setcell(2, "closing_stock", 12)(setcell(2, "units_sold", 2)(f)))
    out = run(data_dir)
    r = out.of("VAL_INVENTORY_VS_SALES_DAY")
    assert r.severity.tolist() == [V.WARNING]
    assert r.detail.iloc[0] == "unexplained: gap 2 (quarantined quantity that can account for it: 1)"


def test_several_quarantined_records_explain_one_gap(tmp_path):
    tables = copy.deepcopy(VALID)
    tables["sales"] += [dict(TINY["sales"][2], sale_id="S0000005", order_id="O0000005", order_date="06/03/2026",
                             unit_price="999.00", net_amount="999.00"),
                        dict(TINY["sales"][2], sale_id="S0000006", order_id="O0000006", order_date="06/03/2026",
                             unit_price="999.00", net_amount="999.00")]
    tables["inventory"][1:4] = [_inv("2026-03-06", "P0001", 9, 5, 0, 3, 11), _inv("2026-03-07", "P0001", 11, 0, 0, 0, 11),
                                _inv("2026-03-08", "P0001", 11, 0, 1, 0, 12)]
    out = run(prepare(tmp_path, tables=tables))
    r = out.of("VAL_INVENTORY_VS_SALES_DAY")
    assert r.detail.tolist() == ["explained: gap 2 (quarantined quantity 2 accounts for it)"]
    assert out.summary["gate"] == V.PASS


def test_ambiguous_quarantined_record_is_not_counted_twice(tmp_path):
    """S0000003 (1 unit, 06/03/2026) could be 6 March or 3 June; inventory has a 1-unit gap on both days.
    The record accounts for one of them only (the earlier day); its date is not recovered."""
    tables = copy.deepcopy(VALID)
    tables["sales"][2]["order_date"] = "06/03/2026"
    tables["inventory"].append(_inv("2026-06-03", "P0001", 5, 0, 0, 1, 4))
    data_dir = prepare(tmp_path, tables=tables)
    out = run(data_dir)
    r = out.of("VAL_INVENTORY_VS_SALES_DAY").set_index("source_row")
    assert r.loc[2, "detail"].startswith("explained") and r.loc[2, "severity"] == V.INFO
    assert r.loc[7, "detail"] == "unexplained: gap 1 (quarantined quantity that can account for it: 0)"
    assert out.summary["inventory_gaps"]["VAL_INVENTORY_VS_SALES_DAY"]["classes"] == \
        {"explained": 1, "unexplained": 1, "inventory lower": 0}
    q = L.PickleTableFormat().read(_path(data_dir, "quarantine", "sales"),
                                   L.quarantine_columns(read_header(data_dir / "raw" / B / "sales.csv")))
    assert q.order_date.tolist() == ["06/03/2026"]                     # quarantine untouched


@pytest.mark.parametrize("sold,closing,gap_class", [(11, 1, "unexplained"), (9, 3, "inventory lower")])
def test_inventory_gaps_unexplained_and_lower_are_warnings(tmp_path, sold, closing, gap_class):
    data_dir = prepare(tmp_path)
    rewrite(data_dir, "inventory", lambda f: setcell(6, "closing_stock", closing)(setcell(6, "units_sold", sold)(f)))
    out = run(data_dir)
    r = out.of("VAL_INVENTORY_VS_SALES_DAY")
    assert r.severity.tolist() == [V.WARNING] and r.detail.iloc[0].startswith(gap_class)
    assert out.summary["inventory_gaps"]["VAL_INVENTORY_VS_SALES_DAY"]["classes"][gap_class] == 1
    assert out.failed("VAL_TOTAL_SALES_UNITS") == 1                     # the aggregate is blocking


def test_sales_without_an_inventory_row_count_as_inventory_lower(tmp_path):
    tables = copy.deepcopy(VALID)
    tables["inventory"] = tables["inventory"][:5]                        # no row for P0002 on 2026-06-30
    out = run(prepare(tmp_path, tables=tables))
    r = out.of("VAL_INVENTORY_VS_SALES_DAY")
    assert r.result_id.tolist() == ["VAL_INVENTORY_VS_SALES_DAY:inventory:P0002:2026-06-30"]
    assert r.source_row.isna().all()


def test_defective_returns_are_never_restocked(tmp_path):
    """V6: a defective return is not in inventory units_returned, and validation agrees."""
    tables = copy.deepcopy(VALID)
    tables["returns"][1]["reason"] = "defective"
    tables["inventory"][3] = _inv("2026-03-08", "P0001", 13, 0, 0, 0, 13)
    out = run(prepare(tmp_path, tables=tables))
    assert out.summary["gate"] == V.PASS
    units = out.summary["unit_reconciliation"]["returns"]
    assert (units["processed_restockable_quantity"], units["processed_non_restockable_quantity"]) == (1.0, 1.0)
    # counting the defective return as restocked would be wrong
    out2 = run(prepare(tmp_path / "wrong", [("returns", 1, "reason", "defective")]))
    assert out2.failed("VAL_TOTAL_RETURN_UNITS") == 1
    assert out2.of("VAL_INVENTORY_VS_RETURNS_DAY").detail.iloc[0].startswith("unexplained")


# ---------- duplicate parent keys ----------

@pytest.mark.parametrize("table,row,column,value,referenced_by", [
    ("sales", 2, "sale_id", "S0000001", "returns"),           # both returns reference S0000001
    ("products", 2, "product_id", "P0001", "sales"),          # sales reference P0001
])
def test_duplicate_parent_keys_are_reported_not_crashing(tmp_path, table, row, column, value, referenced_by):
    data_dir = prepare(tmp_path)
    rewrite(data_dir, table, setcell(row, column, value))
    out = run(data_dir)                                        # completes
    assert out.of("VAL_KEY_UNIQUE").result_id.tolist() == [f"VAL_KEY_UNIQUE:{table}:r{row:010d}"]
    assert out.summary["gate"] == V.FAIL
    downstream = ("VAL_REFUND_MATCHES_SALE", "VAL_RETURN_QTY_NOT_ABOVE_SALE", "VAL_RETURN_AFTER_SALE") \
        if table == "sales" else ("VAL_PRICE_VS_LIST",)
    for check_id in downstream:                                # still checked, against the first record
        assert out.summary["checks"][check_id]["checked"] > 0 and out.failed(check_id) == 0


# ---------- inputs: refusals and read-only ----------

def _edit_summary(data_dir, edit):
    path = data_dir / "quality_reports" / B / "cleaning" / "cleaning_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    edit(summary)
    path.write_text(json.dumps(summary), encoding="utf-8")


def test_refuses_without_cleaning_outputs(tmp_path):
    data_dir = make_data(tmp_path, tables=VALID)
    detect(data_dir)
    with pytest.raises(ValidationInputError, match="Run cleaning first"):
        run(data_dir)
    assert not (data_dir / "quality_reports" / B / "validation").exists()


@pytest.mark.parametrize("tamper,message", [
    (lambda d: _edit_summary(d, lambda s: s.update(contract_version="1.1.0")), "cleaning used contract 1.1.0"),
    (lambda d: open(d / "raw" / B / "marketing.csv", "a", encoding="utf-8").write("\n"), "marketing.csv changed since cleaning"),
    (lambda d: open(d / "quality_reports" / B / "detection" / "findings.pkl", "ab").write(b"x"), "findings.pkl changed since cleaning"),
    (lambda d: rewrite(d, "sales", lambda f: f.iloc[1:]), "row counts differ from the cleaning summary"),
], ids=["contract-version", "raw-changed", "findings-changed", "row-counts"])
def test_refusals_write_nothing(tmp_path, tamper, message):
    data_dir = prepare(tmp_path)
    tamper(data_dir)
    with pytest.raises(ValidationInputError, match=message):
        run(data_dir)
    assert not (data_dir / "quality_reports" / B / "validation").exists()


def _snapshot(data_dir, skip="validation"):
    return {p.relative_to(data_dir).as_posix(): p.read_bytes() for p in sorted(data_dir.rglob("*"))
            if p.is_file() and skip not in p.parts}


def test_validation_is_read_only(tmp_path):
    data_dir = prepare(tmp_path, [("sales", 2, "order_date", "06/03/2026"), ("sales", 0, "customer_id", "")])
    before, hashes = _snapshot(data_dir), raw_hashes(data_dir)
    run(data_dir, csv=True)
    assert _snapshot(data_dir) == before and raw_hashes(data_dir) == hashes
    files = sorted(p.name for p in (data_dir / "quality_reports" / B / "validation").iterdir())
    assert files == ["validation_results.csv", "validation_results.pkl", "validation_summary.json"]
    summary = json.loads((data_dir / "quality_reports" / B / "validation" / "validation_summary.json").read_text("utf-8"))
    assert {"cleaning_summary", "cleaning_log", "findings", "raw/sales", "processed/sales",
            "quarantine/sales"} <= set(summary["inputs_sha256"])


# ---------- publishing ----------

def test_existing_outputs_need_overwrite_and_failure_keeps_them(tmp_path, monkeypatch):
    data_dir = prepare(tmp_path)
    run(data_dir, overwrite=False)
    with pytest.raises(FileExistsError, match="--overwrite"):
        run(data_dir, overwrite=False)
    before = _snapshot(data_dir, skip="nothing")
    monkeypatch.setattr(validate_module, "write_json", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        run(data_dir)
    assert _snapshot(data_dir, skip="nothing") == before
    assert all(".staging-" not in p.name and ".backup-" not in p.name
               for p in (data_dir / "quality_reports" / B).iterdir())


def test_first_run_failure_creates_nothing(tmp_path, monkeypatch):
    data_dir = prepare(tmp_path)
    monkeypatch.setattr(validate_module, "build_summary", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bug")))
    with pytest.raises(RuntimeError):
        run(data_dir)
    assert sorted(p.name for p in (data_dir / "quality_reports" / B).iterdir()) == ["cleaning", "detection"]


# ---------- command line ----------

def test_command_line_exit_codes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(L, "ParquetTableFormat", L.PickleTableFormat)
    ok = prepare(tmp_path / "ok", [("sales", 0, "customer_id", "")])
    assert main(["--business", B, "--data-dir", str(ok)]) == 0
    assert "Gate: PASS_WITH_WARNINGS" in capsys.readouterr().out
    assert main(["--business", B, "--data-dir", str(ok)]) == 1                 # exists, no --overwrite
    failing = prepare(tmp_path / "fail")
    rewrite(failing, "inventory", setcell(6, "units_sold", 11))
    assert main(["--business", B, "--data-dir", str(failing)]) == 3
    missing = make_data(tmp_path / "missing", tables=VALID)
    assert main(["--business", B, "--data-dir", str(missing)]) == 1
    assert "Run cleaning first" in capsys.readouterr().err


def test_command_line_parquet(tmp_path):
    """Requires pyarrow (installed in the project environment): the production formats end to end."""
    from pipeline.quality.clean import main as clean_main
    data_dir = make_data(tmp_path, [("sales", 2, "order_date", "06/03/2026")], tables=VALID)
    detect_business(B, data_dir)
    assert clean_main(["--business", B, "--data-dir", str(data_dir)]) == 0
    assert main(["--business", B, "--data-dir", str(data_dir), "--csv"]) == 0
    folder = data_dir / "quality_reports" / B / "validation"
    summary = json.loads((folder / "validation_summary.json").read_text(encoding="utf-8"))
    assert summary["gate"] == V.PASS and summary["checks"]["VAL_SCHEMA"]["checked"] == 14
    results = L.ParquetTableFormat().read(folder / "validation_results.parquet", RESULT_COLUMNS)
    assert results.result_id.tolist() == ["VAL_INVENTORY_VS_SALES_DAY:inventory:r0000000002"]


# ---------- full size (pytest -m slow) ----------

FULL_SIZE_FAILED = {"VAL_APPROVED_EMPTY": 3851, "VAL_INVENTORY_VS_RETURNS_DAY": 57, "VAL_EXPENSE_TYPICAL": 4}


@pytest.mark.slow
def test_full_size_validation(tmp_path):
    """Full-size Fashion Retail data (default seed), generated, detected and cleaned here: gate, exact
    counts per check, inventory gap classes, unit and money reconciliation, and a peak-memory bound."""
    import tracemalloc

    from pipeline.generate.run import generate

    generate(B, data_dir=tmp_path / "generated", write_samples=False, counterfactual=False)
    data_dir = tmp_path / "data"
    (data_dir / "raw").mkdir(parents=True)
    (tmp_path / "generated" / "raw" / B).rename(data_dir / "raw" / B)
    detect_business(B, data_dir, part_format=PickleFormat())
    clean(data_dir, 50_000)
    tracemalloc.start()
    try:
        out = run(data_dir, overwrite=False)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    s = out.summary
    assert s["gate"] == V.PASS_WITH_WARNINGS and s["failed_by_severity"] == {"blocking": 0, "warning": 3912}
    assert {c: v["failed"] for c, v in s["checks"].items() if v["failed"]} == FULL_SIZE_FAILED
    assert s["inventory_gaps"]["VAL_INVENTORY_VS_SALES_DAY"]["classes"] == \
        {"explained": 302, "unexplained": 0, "inventory lower": 0}
    assert s["inventory_gaps"]["VAL_INVENTORY_VS_RETURNS_DAY"]["classes"] == \
        {"explained": 105, "unexplained": 57, "inventory lower": 0}
    assert s["unit_reconciliation"]["sales"] | {} == {
        "inventory_units_sold": 191675.0, "processed_sales_quantity": 191299.0, "quarantined_sales_quantity": 376.0,
        "quarantined_unreadable": 0, "holds": True}
    returns = s["unit_reconciliation"]["returns"]
    assert (returns["inventory_units_returned"], returns["processed_restockable_quantity"],
            returns["quarantined_restockable_quantity"]) == (13509.0, 13300.0, 209.0)
    effects = {(r["dataset"], r["metric"]): r["correction_effect_by_decision"] for r in s["totals_reconciliation"]}
    assert effects[("sales", "quantity")] == {"D1": -42698.0}
    assert effects[("sales", "unit_price")]["D2"] == -17139177.0
    assert effects[("returns", "refund_amount")] == {"D3": 150816.2}
    assert all(r["holds"] for r in s["totals_reconciliation"])
    assert {k: (v["postponed_by_detection"], v["failures_now"]) for k, v in s["postponed_checks"].items()} == \
        {"RET_REFUND_MATCHES_SALE": (37, 0), "RET_TOTAL_QTY_NOT_ABOVE_SALE": (37, 0)}
    assert len(out.results) == 3912 + 302 + 105
    assert peak < 300 * 2**20, peak                                     # measured about 154 MB
