"""Findings: their columns, IDs, ordering, incremental storage and summary counts.

Finding IDs
    {dataset}:{scope}:{rule_id}:{column or -}
    scope = "r" + source_row padded to 10 digits for record/cell/cross-dataset findings,
            "d" for dataset-level findings (keyed by column name).
    Each rule produces at most one finding per (record, column), dataset-level findings are
    keyed by unique column names, and source_row is a fixed position in the raw file, so IDs
    are unique and do not depend on chunk size. combine() verifies uniqueness and stops if a
    duplicate ever appears.

Ordering
    Within a dataset: (source_row, column position in the contract, rule_id), with
    dataset-level findings first and, within a record, record-level findings (no column)
    before cell findings. Datasets follow the contract's load order.

Incremental storage (bounded memory)
    batch_rows (FindingsWriter) is a hard limit: no frame larger than batch_rows is ever
    buffered, written to, read from or appended to a storage file during storage and merging.
    1. Each chunk's findings are sorted and written to a part file in a staging folder, as
       frames (Parquet row groups) of at most batch_rows. Chunks arrive in source_row order,
       so the parts are in order end to end.
    2. End-of-table findings arrive as a stream of frames of any size. They are cut into
       slices of at most batch_rows, buffered up to exactly batch_rows, sorted and written as
       sorted "runs" (level 0). Whenever MAX_END_RUNS runs of one level exist, they are
       merged (streamed) into one run of the next level, as in an external merge sort: each
       finding is rewritten about log8(runs) times, and fewer than MAX_END_RUNS runs per
       level stay on disk.
    3. combine() performs a streaming k-way merge: the row-phase parts form one sorted
       source and each end run another. Every source is read in frames of
       batch_rows // number_of_sources rows, so the buffers together hold at most batch_rows
       findings; merged output is re-cut into frames of at most batch_rows.
    4. Every file opened for reading is closed when a merge ends, also when it fails (on
       Windows an open file would block the cleanup). After a successful combine the part
       files are deleted. Everything happens inside the staging folder of
       outputs.StagedOutputs, which is removed if the run fails, so a failed run never
       touches previous reports.

    Memory that is NOT bounded by batch_rows: one chunk's findings while they are created
    and sorted (bounded by chunk_size, like the chunk itself), and the per-dataset counters
    (a few counters per rule, category and severity).
"""

import pickle
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from pipeline.quality.contracts import Level, RuleSpec

FINDING_COLUMNS = [
    "finding_id", "rule_id", "dataset", "business_id", "source_row", "record_key", "column",
    "issue_category", "issue_subtype", "severity", "level", "dimension", "observed_value",
    "expected_value", "description", "detection_method", "related_dataset", "related_source_row",
    "root_cause_finding_id", "is_primary",
]
INTEGER_COLUMNS = ("source_row", "related_source_row")
BOOLEAN_COLUMNS = ("is_primary",)
TEXT_COLUMNS = tuple(c for c in FINDING_COLUMNS if c not in INTEGER_COLUMNS + BOOLEAN_COLUMNS)
HIDDEN = "<hidden>"
_SORT = ("_sort_row", "_sort_col", "rule_id")
MAX_END_RUNS = 8          # runs of one level that are merged into one run of the next level


class DuplicateFindingError(RuntimeError):
    """Two findings received the same ID. This indicates a bug and stops the run."""


def finding_id(dataset: str, source_row, rule_id: str, column) -> str:
    scope = "d" if source_row is None or pd.isna(source_row) else f"r{int(source_row):010d}"
    return f"{dataset}:{scope}:{rule_id}:{column if isinstance(column, str) and column else '-'}"


def _missing(value) -> bool:
    return value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value))


_EMPTY: pd.DataFrame | None = None


def empty_findings() -> pd.DataFrame:
    global _EMPTY
    if _EMPTY is None:
        _EMPTY = conform(pd.DataFrame({c: [] for c in FINDING_COLUMNS}))
    return _EMPTY.copy()


def conform(df: pd.DataFrame) -> pd.DataFrame:
    """Fixed column order and types, so every part and the final file share one schema."""
    out = df.reindex(columns=FINDING_COLUMNS)
    for c in TEXT_COLUMNS:
        values = out[c].to_numpy(dtype=object, copy=True)
        missing = pd.isna(values)
        values[missing] = None                      # None, never NaN (Series.map would give NaN in pandas 3)
        if pd.api.types.infer_dtype(values, skipna=True) not in ("string", "empty"):
            values = np.array([None if _missing(v) else str(v) for v in values], dtype=object)
        out[c] = pd.Series(values, index=out.index, dtype=object)
    for c in INTEGER_COLUMNS:
        out[c] = pd.array(out[c], dtype="Int64")
    out["is_primary"] = out["is_primary"].fillna(True).astype(bool)
    return out.reset_index(drop=True)


def build(dataset: str, rule: RuleSpec, rows: pd.DataFrame, *, column=None, observed=None, expected=None,
          description: str | pd.Series = "", severity=None, related_dataset=None, related_source_row=None,
          root_cause=None) -> pd.DataFrame:
    """Findings for every row of ``rows`` (which must have source_row, business_id, record_key).

    Arguments may be scalars or Series aligned with ``rows``.
    """
    if rows is None or len(rows) == 0:
        return empty_findings()
    n = len(rows)
    source_row = rows["source_row"] if rule.level is not Level.DATASET else pd.Series([None] * n, index=rows.index)
    columns = column if isinstance(column, pd.Series) else pd.Series([column] * n, index=rows.index)
    frame = pd.DataFrame({
        "rule_id": rule.rule_id,
        "dataset": dataset,
        "business_id": rows["business_id"].to_numpy() if "business_id" in rows else None,
        "source_row": source_row.to_numpy(),
        "record_key": rows["record_key"].to_numpy() if "record_key" in rows else None,
        "column": columns.to_numpy(),
        "issue_category": rule.issue_category.value,
        "issue_subtype": rule.issue_subtype,
        "severity": (severity.value if hasattr(severity, "value") else severity) or rule.severity.value,
        "level": rule.level.value,
        "dimension": rule.dimension.value,
        "observed_value": _values(observed, rows.index),
        "expected_value": _values(expected, rows.index),
        "description": _values(description, rows.index),
        "detection_method": rule.method.value,
        "related_dataset": related_dataset,
        "related_source_row": _values(related_source_row, rows.index),
        "root_cause_finding_id": _values(root_cause, rows.index),
    }, index=rows.index)
    frame["finding_id"] = [finding_id(dataset, r, rule.rule_id, c)
                           for r, c in zip(frame["source_row"], frame["column"])]
    frame["is_primary"] = frame["root_cause_finding_id"].isna()
    return conform(frame)


def text(values, fmt="{:.2f}") -> pd.Series:
    """Format values as text; always returns text, even for an empty Series."""
    return pd.Series([None if pd.isna(v) else fmt.format(v) for v in values], index=values.index, dtype=object)


def whole(values) -> pd.Series:
    return pd.Series([None if pd.isna(v) else str(int(v)) for v in values], index=values.index, dtype=object)


def _values(value, index):
    if isinstance(value, pd.Series):
        return value.reindex(index).to_numpy()
    return [value] * len(index)


def add_sort_keys(df: pd.DataFrame, column_order: dict[str, int]) -> pd.DataFrame:
    df = df.copy()
    df["_sort_row"] = df["source_row"].fillna(-1).astype("int64")
    column = df["column"]
    position = column.map(column_order).fillna(100_000).to_numpy(dtype="int64")
    df["_sort_col"] = np.where(column.isna().to_numpy(), -1, position)
    return df


def sort_findings(df: pd.DataFrame, column_order: dict[str, int]) -> pd.DataFrame:
    if df.empty:
        return df
    keyed = add_sort_keys(df, column_order)
    return keyed.sort_values(list(_SORT), kind="stable").drop(columns=["_sort_row", "_sort_col"]).reset_index(drop=True)


def _key_tuple(row) -> tuple:
    return (int(row["_sort_row"]), int(row["_sort_col"]), str(row["rule_id"]))


def _prefix_up_to(keyed: pd.DataFrame, cutoff: tuple) -> int:
    """Number of leading rows of a sorted, keyed frame whose sort key is <= cutoff."""
    r, c, rule = cutoff
    row, col, rid = keyed["_sort_row"], keyed["_sort_col"], keyed["rule_id"].astype(str)
    mask = (row < r) | ((row == r) & (col < c)) | ((row == r) & (col == c) & (rid <= rule))
    n = int(mask.sum())
    if n and not bool(mask.iloc[:n].all()):
        raise RuntimeError("merge source is not sorted")
    return n


def merge_sorted(sources: list, column_order: dict[str, int]) -> Iterator[pd.DataFrame]:
    """Streaming k-way merge of sorted finding streams (each an iterator of sorted frames).

    Holds at most one buffered frame per source. Each round takes, from every buffer, the rows
    whose key is <= the smallest "last key" among the buffers; that empties at least one buffer,
    so the merge always progresses. Equal keys from different sources land in the same output
    frame, where the duplicate-ID check sees them.
    """
    iters = [iter(s) for s in sources]
    buffers: list = [None] * len(iters)

    def refill(i) -> bool:
        while buffers[i] is None or buffers[i].empty:
            nxt = next(iters[i], None)
            if nxt is None:
                buffers[i] = None
                return False
            if len(nxt):
                buffers[i] = add_sort_keys(nxt, column_order).reset_index(drop=True)
        return True

    try:
        active = [i for i in range(len(iters)) if refill(i)]
        while active:
            cutoff = min(_key_tuple(buffers[i].iloc[-1]) for i in active)
            taken = []
            for i in active:
                n = _prefix_up_to(buffers[i], cutoff)
                if n:
                    taken.append(buffers[i].iloc[:n])
                    buffers[i] = buffers[i].iloc[n:]
            merged = taken[0] if len(taken) == 1 else pd.concat(taken, ignore_index=True)
            yield merged.sort_values(list(_SORT), kind="stable").drop(columns=["_sort_row", "_sort_col"])
            active = [i for i in active if refill(i)]
    finally:
        close_all(iters)


def close_all(iterators) -> None:
    """Close generator sources so their files are closed now, not whenever they are collected."""
    for it in iterators:
        close = getattr(it, "close", None)
        if close is not None:
            close()


def rebatch(frames, limit: int) -> Iterator[pd.DataFrame]:
    """Re-cut a stream of frames into frames of at most ``limit`` rows (small frames are joined)."""
    pending, held = [], 0
    try:
        for frame in frames:
            start = 0
            while start < len(frame):
                take = min(limit - held, len(frame) - start)
                pending.append(frame.iloc[start:start + take])
                held += take
                start += take
                if held == limit:
                    yield pending[0] if len(pending) == 1 else pd.concat(pending, ignore_index=True)
                    pending, held = [], 0
        if pending:
            yield pending[0] if len(pending) == 1 else pd.concat(pending, ignore_index=True)
    finally:
        close_all([frames])


# ---------- Storage formats ----------

class ParquetFormat:
    """Production format (requires pyarrow)."""

    suffix = ".parquet"

    def __init__(self):
        import pyarrow  # noqa: F401  (fail early with a clear ImportError if missing)

    @staticmethod
    def _schema():
        import pyarrow as pa
        fields = []
        for c in FINDING_COLUMNS:
            if c in INTEGER_COLUMNS:
                fields.append(pa.field(c, pa.int64()))
            elif c in BOOLEAN_COLUMNS:
                fields.append(pa.field(c, pa.bool_()))
            else:
                fields.append(pa.field(c, pa.string()))
        return pa.schema(fields)

    def _table(self, df: pd.DataFrame):
        import pyarrow as pa
        return pa.Table.from_pandas(conform(df), schema=self._schema(), preserve_index=False)

    def write_part(self, df: pd.DataFrame, path: Path) -> None:
        import pyarrow.parquet as pq
        pq.write_table(self._table(df), path)

    def iter_part(self, path: Path, batch_rows: int) -> Iterator[pd.DataFrame]:
        import pyarrow.parquet as pq
        source = pq.ParquetFile(path)
        try:
            for batch in source.iter_batches(batch_size=batch_rows):
                yield conform(batch.to_pandas())
        finally:
            source.close()

    def open_output(self, path: Path):
        import pyarrow.parquet as pq
        fmt = self

        class _Writer:
            def __init__(self):
                self._writer = pq.ParquetWriter(path, fmt._schema())

            def append(self, df):
                if len(df):
                    self._writer.write_table(fmt._table(df))

            def close(self):
                self._writer.close()

        return _Writer()

    @staticmethod
    def read(path: Path) -> pd.DataFrame:
        return conform(pd.read_parquet(path))


class PickleFormat:
    """Format used by the test suite where pyarrow is unavailable. Not used in production.

    A file is a sequence of pickled frames, so reading and writing stream frame by frame,
    like Parquet row groups. This keeps the memory behaviour of the tests representative.
    """

    suffix = ".pkl"

    def write_part(self, df: pd.DataFrame, path: Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(conform(df), fh, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def _frames(path: Path) -> Iterator[pd.DataFrame]:
        with open(path, "rb") as fh:
            while True:
                try:
                    yield pickle.load(fh)
                except EOFError:
                    return

    def iter_part(self, path: Path, batch_rows: int) -> Iterator[pd.DataFrame]:
        for df in self._frames(path):                  # written by this format, already conformed
            for start in range(0, len(df), batch_rows):
                yield df.iloc[start:start + batch_rows]

    def open_output(self, path: Path):
        class _Writer:
            def __init__(self):
                self._fh = open(path, "wb")
                self._written = False

            def append(self, df):
                if len(df):
                    pickle.dump(conform(df), self._fh, protocol=pickle.HIGHEST_PROTOCOL)
                    self._written = True

            def close(self):
                if not self._written:
                    pickle.dump(empty_findings(), self._fh, protocol=pickle.HIGHEST_PROTOCOL)
                self._fh.close()

        return _Writer()

    @classmethod
    def read(cls, path: Path) -> pd.DataFrame:
        frames = list(cls._frames(path))
        return conform(pd.concat(frames, ignore_index=True) if frames else empty_findings())


# ---------- Writer ----------

@dataclass
class DatasetCounts:
    findings: int = 0
    primary: int = 0
    secondary: int = 0
    by_category: Counter = field(default_factory=Counter)
    by_severity: Counter = field(default_factory=Counter)
    by_rule: Counter = field(default_factory=Counter)
    secondary_by_rule: Counter = field(default_factory=Counter)
    affected_records: int = 0          # distinct records with a primary finding
    _last_record: int | None = None


class FindingsWriter:
    """Collects findings in part files and combines them into one sorted output file.

    batch_rows is a hard limit on every frame buffered, written, read or appended during storage
    and merging (see the module docstring). See docs/data-quality-rules.md ("Memory") for
    measurements.
    """

    def __init__(self, folder: Path, part_format, column_orders: dict[str, dict[str, int]], batch_rows: int = 10_000):
        if batch_rows < 1:
            raise ValueError("batch_rows must be at least 1")
        self.folder = Path(folder)
        self.parts_root = self.folder / "_parts"
        self.format = part_format
        self.column_orders = column_orders
        self.batch_rows = batch_rows
        self.datasets: list[str] = []
        self._parts: dict[str, list[Path]] = {}
        self._end: dict[str, list[Path]] = {}
        self._end_serial = 0
        self._last_key: dict[str, tuple] = {}
        self.counts: dict[str, DatasetCounts] = {}

    def start_dataset(self, dataset: str) -> None:
        self.datasets.append(dataset)
        self._parts[dataset] = []
        self._end[dataset] = []
        (self.parts_root / dataset).mkdir(parents=True, exist_ok=True)

    def add(self, dataset: str, findings: pd.DataFrame) -> None:
        """Row-phase findings (any order within the call; calls must follow source_row order)."""
        if findings is None or findings.empty:
            return
        keyed = add_sort_keys(conform(findings), self.column_orders[dataset]).sort_values(list(_SORT), kind="stable")
        first, last = _key_tuple(keyed.iloc[0]), _key_tuple(keyed.iloc[-1])
        previous = self._last_key.get(dataset)
        if previous is not None and first < previous:
            raise RuntimeError(f"{dataset}: findings were added out of source_row order")
        self._last_key[dataset] = last
        path = self.parts_root / dataset / f"part-{len(self._parts[dataset]):06d}{self.format.suffix}"
        self._write_frames(path, rebatch([keyed.drop(columns=["_sort_row", "_sort_col"])], self.batch_rows))
        self._parts[dataset].append(path)

    def _write_frames(self, path: Path, frames) -> None:
        """Write frames (each already at most batch_rows) to one file, one frame/row group each."""
        out = self.format.open_output(path)
        try:
            for frame in frames:
                if len(frame) > self.batch_rows:
                    raise RuntimeError("internal error: frame larger than batch_rows")
                out.append(frame)
        finally:
            close_all([frames])                 # close the sources now, also when writing failed
            out.close()

    def finish_dataset(self, dataset: str, end_findings) -> None:
        """End-of-table findings for a dataset: one frame, or an iterable of frames of any size.

        Incoming frames are cut into slices of at most batch_rows; slices are buffered up to
        exactly batch_rows, sorted and written as sorted runs, so no run is larger than
        batch_rows. Runs are merged level by level (see the module docstring).
        """
        if end_findings is None:
            return
        frames = [end_findings] if isinstance(end_findings, pd.DataFrame) else end_findings
        usable = (conform(f) for f in frames if f is not None and not f.empty)
        for run in rebatch(usable, self.batch_rows):
            self._write_end_run(dataset, run)

    def _end_path(self, dataset: str) -> Path:
        self._end_serial += 1
        return self.parts_root / dataset / f"end-{self._end_serial:06d}{self.format.suffix}"

    def _write_end_run(self, dataset: str, run: pd.DataFrame) -> None:
        path = self._end_path(dataset)
        self._write_frames(path, [sort_findings(run, self.column_orders[dataset])])
        self._end[dataset].append((0, path))
        while True:
            levels = Counter(level for level, _ in self._end[dataset])
            full = sorted(level for level, n in levels.items() if n >= MAX_END_RUNS)
            if not full:
                return
            self._compact_end_runs(dataset, full[0])

    def _sources(self, paths: list[Path], batch_rows: int) -> list:
        return [self.format.iter_part(p, batch_rows) for p in paths]

    def _read_size(self, sources: int) -> int:
        return max(1, self.batch_rows // max(1, sources))

    def _compact_end_runs(self, dataset: str, level: int) -> None:
        """Merge the end runs of one level into one run of the next level (streamed, bounded memory)."""
        runs = [p for lv, p in self._end[dataset] if lv == level]
        path = self._end_path(dataset)
        merged = merge_sorted(self._sources(runs, self._read_size(len(runs))), self.column_orders[dataset])
        self._write_frames(path, rebatch(merged, self.batch_rows))
        for run in runs:
            run.unlink()
        self._end[dataset] = [(lv, p) for lv, p in self._end[dataset] if lv != level] + [(level + 1, path)]

    def _row_phase(self, dataset: str, batch_rows: int) -> Iterator[pd.DataFrame]:
        for part in self._parts[dataset]:
            yield from self.format.iter_part(part, batch_rows)

    def _merged_batches(self, dataset: str) -> Iterator[pd.DataFrame]:
        ends = [p for _, p in self._end[dataset]]
        size = self._read_size(1 + len(ends))
        sources = [self._row_phase(dataset, size)] + self._sources(ends, size)
        return rebatch(merge_sorted(sources, self.column_orders[dataset]), self.batch_rows)

    def combine(self, output_path: Path, csv_path: Path | None = None) -> None:
        writer = self.format.open_output(output_path)
        self._csv_started = False
        try:
            for dataset in self.datasets:
                counts = self.counts.setdefault(dataset, DatasetCounts())
                batches = self._merged_batches(dataset)
                try:
                    self._combine_dataset(batches, counts, writer, csv_path)
                finally:
                    batches.close()                 # closes every source file, also on failure
        finally:
            writer.close()
        if csv_path is not None and not self._csv_started:
            empty_findings().to_csv(csv_path, index=False, lineterminator="\n", encoding="utf-8")
        shutil.rmtree(self.parts_root, ignore_errors=False)

    def _combine_dataset(self, batches, counts: "DatasetCounts", writer, csv_path) -> None:
        last_id = None
        for batch in batches:
            batch = conform(batch)
            ids = batch["finding_id"]
            if ids.duplicated().any() or (last_id is not None and len(ids) and ids.iloc[0] == last_id):
                duplicate = ids[ids.duplicated()].iloc[0] if ids.duplicated().any() else last_id
                raise DuplicateFindingError(f"Duplicate finding id: {duplicate}")
            if len(ids):
                last_id = ids.iloc[-1]
            self._count(counts, batch)
            writer.append(batch)
            if csv_path is not None:
                batch.to_csv(csv_path, mode="a" if self._csv_started else "w", header=not self._csv_started,
                             index=False, lineterminator="\n", encoding="utf-8")
                self._csv_started = True

    @staticmethod
    def _count(counts: DatasetCounts, batch: pd.DataFrame) -> None:
        primary = batch[batch["is_primary"]]
        counts.findings += len(batch)
        counts.primary += len(primary)
        counts.secondary += len(batch) - len(primary)
        counts.by_category.update(primary["issue_category"])
        counts.by_severity.update(primary["severity"])
        counts.by_rule.update(primary["rule_id"])
        counts.secondary_by_rule.update(batch.loc[~batch["is_primary"], "rule_id"])
        # Findings arrive sorted by source_row, so distinct records are counted without keeping a set.
        rows = primary["source_row"].dropna().to_numpy(dtype="int64")
        if len(rows):
            if (rows[1:] < rows[:-1]).any() or (counts._last_record is not None and rows[0] < counts._last_record):
                raise RuntimeError("findings reached the counter out of source_row order")
            distinct = 1 + int((rows[1:] != rows[:-1]).sum())
            if rows[0] == counts._last_record:
                distinct -= 1
            counts.affected_records += distinct
            counts._last_record = int(rows[-1])
