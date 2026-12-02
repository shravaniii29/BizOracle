"""Cleaning output schemas and batch writers (Stage 2.3)."""

import math

import pandas as pd

from pipeline.quality import clean_log as L
from pipeline.quality.config.fashion_retail import CONTRACT


def test_processed_schema_follows_the_contract():
    columns = L.processed_columns(CONTRACT.table("sales"))
    assert list(columns)[:2] == ["source_row", "business_id"] and list(columns)[-2:] == [L.DQ_STATUS, L.DQ_FLAGS]
    assert columns["order_date"] == L.DATE and columns["quantity"] == L.NULLABLE_INT
    assert columns["unit_price"] == L.FLOAT and columns["channel"] == L.STRING and columns["sale_id"] == L.STRING
    assert L.processed_columns(CONTRACT.table("inventory"))["is_stockout"] == L.BOOLEAN


def test_quarantine_schema_keeps_every_raw_column_as_text():
    assert L.quarantine_columns(["business_id", "sale_id", "note"]) == {
        "source_row": L.INT, "business_id": L.STRING, "sale_id": L.STRING, "note": L.STRING,
        L.QUARANTINE_REASONS: L.STRING, L.FINDING_IDS: L.STRING}


def test_conform_fixes_types_and_never_uses_nan_for_text():
    columns = {"a": L.STRING, "n": L.NULLABLE_INT, "x": L.FLOAT, "d": L.DATE, "b": L.BOOLEAN}
    frame = pd.DataFrame({"a": ["x", None, float("nan"), ""], "n": [1, None, 3, float("nan")],
                          "x": [1.5, None, 2, 3], "d": [pd.Timestamp("2026-03-05"), None, "2026-01-02", pd.NaT],
                          "b": [True, None, False, pd.NA]})
    out = L.conform(frame, columns)
    assert out["a"].tolist() == ["x", None, None, ""]
    assert str(out["n"].dtype) == "Int64" and out["n"].isna().tolist() == [False, True, False, True]
    assert math.isnan(out["x"][1]) and str(out["d"].dtype) == "datetime64[ns]" and out["d"][2] == pd.Timestamp("2026-01-02")
    assert str(out["b"].dtype) == "boolean" and out["b"].isna().tolist() == [False, True, False, True]
    empty = L.conform(pd.DataFrame(), columns)
    assert list(empty.columns) == list(columns) and len(empty) == 0


def test_log_columns():
    assert list(L.LOG_COLUMNS)[:2] == ["log_id", "dataset"]
    assert {"source_row", "business_id", "record_key", "column", "action", "cleaning_rule", "detection_rule",
            "finding_ids", "original_value", "corrected_value", "reason", "evidence"} <= set(L.LOG_COLUMNS)


def test_writer_appends_batches_counts_rows_and_writes_csv(tmp_path):
    columns = {"source_row": L.INT, "v": L.STRING, "d": L.DATE}
    w = L.TableWriter(tmp_path / "t.pkl", L.PickleTableFormat(), columns, tmp_path / "t.csv")
    w.append(pd.DataFrame({"source_row": [1, 2], "v": ["a", None], "d": [pd.Timestamp("2026-03-05"), None]}))
    w.append(pd.DataFrame(columns=list(columns)))                                     # empty batch ignored
    w.append(None)
    w.append(pd.DataFrame({"source_row": [3], "v": ["c"], "d": [pd.Timestamp("2026-03-06")]}))
    w.close()
    back = L.PickleTableFormat().read(tmp_path / "t.pkl", columns)
    assert back.source_row.tolist() == [1, 2, 3] and back.v.tolist() == ["a", None, "c"] and w.rows == 3
    assert (tmp_path / "t.csv").read_text(encoding="utf-8") == "source_row,v,d\n1,a,2026-03-05\n2,,\n3,c,2026-03-06\n"


def test_each_batch_is_stored_separately(tmp_path):
    """Bounded memory: a writer never holds earlier batches; each append is one stored frame."""
    import pickle
    columns = {"source_row": L.INT}
    w = L.TableWriter(tmp_path / "b.pkl", L.PickleTableFormat(), columns)
    for start in range(0, 30, 10):
        w.append(pd.DataFrame({"source_row": range(start, start + 10)}))
    w.close()
    sizes = []
    with open(tmp_path / "b.pkl", "rb") as handle:
        while True:
            try:
                sizes.append(len(pickle.load(handle)))
            except EOFError:
                break
    assert sizes == [10, 10, 10]


def test_empty_outputs_still_have_their_columns(tmp_path):
    columns = {"source_row": L.INT, "v": L.STRING}
    w = L.TableWriter(tmp_path / "e.pkl", L.PickleTableFormat(), columns, tmp_path / "e.csv")
    w.close()
    assert list(L.PickleTableFormat().read(tmp_path / "e.pkl", columns).columns) == ["source_row", "v"]
    assert (tmp_path / "e.csv").read_text(encoding="utf-8") == "source_row,v\n"


def test_parquet_round_trip_keeps_types(tmp_path):
    """Requires pyarrow (installed in the project environment)."""
    columns = L.processed_columns(CONTRACT.table("inventory"))
    row = {"source_row": 1, "business_id": "fashion_retail", "snapshot_date": pd.Timestamp("2026-03-05"),
           "product_id": "P0001", "opening_stock": 10, "units_received": None, "units_returned": 0, "units_sold": 2,
           "closing_stock": 8, "reorder_point": 3, "is_stockout": False, L.DQ_STATUS: "clean", L.DQ_FLAGS: ""}
    w = L.TableWriter(tmp_path / "i.parquet", L.ParquetTableFormat(), columns)
    w.append(pd.DataFrame([row]))
    w.append(pd.DataFrame([dict(row, source_row=2, is_stockout=None, units_received=4)]))
    w.close()
    back = L.ParquetTableFormat().read(tmp_path / "i.parquet", columns)
    assert back.source_row.tolist() == [1, 2]
    assert str(back.units_received.dtype) == "Int64" and back.units_received.isna().tolist() == [True, False]
    assert back.snapshot_date[0] == pd.Timestamp("2026-03-05") and back.is_stockout.isna().tolist() == [False, True]
    assert back.dq_flags.tolist() == ["", ""]
    empty = L.TableWriter(tmp_path / "e.parquet", L.ParquetTableFormat(), columns)
    empty.close()
    assert list(L.ParquetTableFormat().read(tmp_path / "e.parquet", columns).columns) == list(columns)
