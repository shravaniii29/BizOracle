"""Cleaning outputs (Stage 2.3): schemas of the processed tables, quarantine tables and cleaning
log, and the writers that store them in bounded batches.

Every output has a fixed schema, so each batch (one per raw chunk) is written as it is produced
and nothing grows with the data. ParquetTableFormat is the production format (pyarrow, one row
group per batch); PickleTableFormat is used only by the test suite where pyarrow is unavailable.
A CSV copy can be written next to each file (dates as YYYY-MM-DD).
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.ingestion.raw_reader import SOURCE_ROW
from pipeline.quality.contracts import Kind, TableContract

# Column types of the cleaning outputs
STRING, INT, NULLABLE_INT, FLOAT, BOOLEAN, DATE = "string", "int64", "Int64", "float64", "boolean", "datetime64[ns]"

DQ_STATUS, DQ_FLAGS = "dq_status", "dq_flags"
CLEAN, CORRECTED, FLAGGED, CORRECTED_FLAGGED = "clean", "corrected", "flagged", "corrected_flagged"
QUARANTINE_REASONS, FINDING_IDS = "quarantine_reasons", "finding_ids"
HIDDEN = "<hidden>"

LOG_COLUMNS = {
    "log_id": STRING,             # {dataset}:r{source_row:010d}:{cleaning_rule}:{detection_rule|-}:{column|-}
    "dataset": STRING,
    "business_id": STRING,
    SOURCE_ROW: NULLABLE_INT,     # empty for dataset-level entries
    "record_key": STRING,
    "column": STRING,
    "action": STRING,             # corrected | flagged | quarantined | removed_duplicate
    "cleaning_rule": STRING,
    "detection_rule": STRING,     # ";"-separated when one entry handles several findings
    FINDING_IDS: STRING,          # ";"-separated detection finding_ids handled by this entry
    "original_value": STRING,
    "corrected_value": STRING,
    "reason": STRING,
    "evidence": STRING,
}

_KIND_TYPES = {Kind.DATE: DATE, Kind.MONEY: FLOAT, Kind.DECIMAL: FLOAT, Kind.INTEGER: NULLABLE_INT,
               Kind.BOOLEAN: BOOLEAN}


def processed_columns(table: TableContract) -> dict[str, str]:
    """source_row, every contract column (typed by its kind), dq_status and dq_flags."""
    columns = {SOURCE_ROW: INT}
    for spec in table.all_columns:
        columns[spec.name] = _KIND_TYPES.get(spec.kind, STRING)
    columns[DQ_STATUS] = STRING
    columns[DQ_FLAGS] = STRING
    return columns


def quarantine_columns(header: list[str]) -> dict[str, str]:
    """source_row, every raw column exactly as read (text), the reasons and the finding_ids."""
    return {SOURCE_ROW: INT, **{name: STRING for name in header}, QUARANTINE_REASONS: STRING, FINDING_IDS: STRING}


def _text_column(values: pd.Series) -> pd.Series:
    array = values.to_numpy(dtype=object, copy=True)
    array[pd.isna(array)] = None                     # None, never NaN, for missing text
    if pd.api.types.infer_dtype(array, skipna=True) not in ("string", "empty"):
        array = np.array([None if v is None else str(v) for v in array], dtype=object)
    return pd.Series(array, dtype=object)


def conform(frame: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Exactly ``columns``, in order, with fixed types (text: str or None, never NaN)."""
    n = len(frame)
    out = {}
    for name, kind in columns.items():
        values = (frame[name].reset_index(drop=True) if name in frame.columns
                  else pd.Series([None] * n, dtype=object))
        if kind == STRING:
            out[name] = _text_column(values)
        elif kind == INT:
            out[name] = values.astype("int64")
        elif kind == NULLABLE_INT:
            out[name] = pd.to_numeric(values.astype(object).where(values.notna(), None)).astype("Int64")
        elif kind == FLOAT:
            out[name] = pd.to_numeric(values.astype(object).where(values.notna(), None)).astype("float64")
        elif kind == BOOLEAN:
            out[name] = values.astype(object).where(values.notna(), None).astype("boolean")
        elif kind == DATE:
            out[name] = pd.to_datetime(values.astype(object).where(values.notna(), None)).astype(DATE)
        else:
            raise ValueError(f"unknown column type {kind}")
    return pd.DataFrame(out, index=pd.RangeIndex(n))


def _arrow_schema(columns: dict[str, str]):
    import pyarrow as pa
    types = {STRING: pa.string(), INT: pa.int64(), NULLABLE_INT: pa.int64(), FLOAT: pa.float64(),
             BOOLEAN: pa.bool_(), DATE: pa.timestamp("ns")}
    return pa.schema([(name, types[kind]) for name, kind in columns.items()])


class ParquetTableFormat:
    """Production format (requires pyarrow): fixed schema, one row group per batch."""

    suffix = ".parquet"

    def __init__(self):
        import pyarrow  # noqa: F401  (fail early with a clear ImportError if missing)

    def open_writer(self, path: Path, columns: dict[str, str]):
        import pyarrow as pa
        import pyarrow.parquet as pq
        schema = _arrow_schema(columns)
        writer = pq.ParquetWriter(path, schema)

        class _Writer:
            def append(self, frame):          # frames arrive conformed (TableWriter)
                if len(frame):
                    writer.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False))

            def close(self):
                writer.close()                # an empty file still has the schema

        return _Writer()

    def read(self, path: Path, columns: dict[str, str]) -> pd.DataFrame:
        return conform(pd.read_parquet(path, engine="pyarrow"), columns)


class PickleTableFormat:
    """Test-only format (no pyarrow needed): a sequence of pickled frames. Not used in production."""

    suffix = ".pkl"

    def open_writer(self, path: Path, columns: dict[str, str]):
        handle = open(path, "wb")

        class _Writer:
            def append(self, frame):          # frames arrive conformed (TableWriter)
                if len(frame):
                    pickle.dump(frame, handle, protocol=pickle.HIGHEST_PROTOCOL)

            def close(self):
                handle.close()

        return _Writer()

    def read(self, path: Path, columns: dict[str, str]) -> pd.DataFrame:
        frames = []
        with open(path, "rb") as handle:
            while True:
                try:
                    frames.append(pickle.load(handle))
                except EOFError:
                    break
        return conform(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), columns)


class TableWriter:
    """Writes one output in batches (one per raw chunk), with an optional CSV copy."""

    def __init__(self, path: Path, table_format, columns: dict[str, str], csv_path: Path | None = None):
        self.path, self.columns, self.csv_path = Path(path), columns, csv_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = 0
        self._csv_started = False
        self._writer = table_format.open_writer(self.path, columns)

    def append(self, frame: pd.DataFrame) -> None:
        if frame is None or len(frame) == 0:
            return
        frame = conform(frame, self.columns)
        self._writer.append(frame)
        self.rows += len(frame)
        if self.csv_path is not None:
            frame.to_csv(self.csv_path, mode="a" if self._csv_started else "w", header=not self._csv_started,
                         index=False, lineterminator="\n", encoding="utf-8", date_format="%Y-%m-%d")
            self._csv_started = True

    def close(self) -> None:
        try:
            self._writer.close()
        finally:
            if self.csv_path is not None and not self._csv_started:
                conform(pd.DataFrame(), self.columns).to_csv(self.csv_path, index=False, lineterminator="\n",
                                                             encoding="utf-8")
