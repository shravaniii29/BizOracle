"""Read raw CSV files exactly as they are, without changing them.

- Every column is read as text. Nothing is converted, trimmed or interpreted:
  "  store ", "NA", "null" and "₹1,299.00" arrive exactly as written, and an
  empty cell arrives as "" (not as a missing-value marker).
- Each record gets ``source_row``: its 1-based position among the CSV's data
  records, header excluded. It is assigned once here and never changes, so
  profiling, cleaning, the cleaning log and quarantine can always point back to
  the original record. It counts records, not text lines, so a quoted value
  containing a line break does not shift later numbers.
- Together with the file's SHA-256 (``RawTable.sha256``, recorded in reports),
  (dataset, source_row) identifies a raw record unambiguously.
- Files are only opened for reading, and the checksum is compared before and
  after reading to detect a file changing underneath us.
- Every record must have exactly as many fields as the header. pandas would
  otherwise silently shift values (an extra field in the first record makes it
  use the first column as an index), drop them (an extra field later) or fill
  them with "" (missing fields). Before any record is returned, the whole file is
  checked with Python's csv module, numbering records exactly like source_row
  (blank lines and unquoted whitespace-only lines are not records, as in pandas;
  a quoted value may span several lines). Any mismatch raises
  MalformedRecordsError naming the file and the source_row numbers, so chunked
  and whole-file reading behave identically and nothing is returned at all from
  a malformed file. A file's content is checked once per process (remembered by
  its SHA-256), so repeated reads only cost a checksum.
"""

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd

from core.paths import DATA_DIR, raw_dir

SOURCE_ROW = "source_row"
ENCODING = "utf-8-sig"          # also accepts files saved with a byte-order mark (e.g. by Excel)
EXAMPLE_LIMIT = 10              # source_row numbers listed in a MalformedRecordsError
_VALIDATED: dict[str, None] = {}   # SHA-256 of contents already checked (insertion-ordered, capped)
_VALIDATED_LIMIT = 256


class MalformedRecordsError(ValueError):
    """Records whose number of fields differs from the header. Nothing was read from the file."""

    def __init__(self, path: Path, count: int, examples: list[tuple[int, int]], expected: int):
        self.path = Path(path)
        self.dataset = self.path.stem
        self.count = count
        self.examples = examples              # [(source_row, fields found)], first EXAMPLE_LIMIT
        self.expected = expected
        shown = ", ".join(f"source_row {row} has {fields}" for row, fields in examples)
        more = f", and {count - len(examples)} more" if count > len(examples) else ""
        self.summary = f"{self.path.name}: {count} record(s) do not have {expected} fields ({shown}{more})"
        super().__init__(self.summary + ". These records would be read with shifted, dropped or blank-filled "
                                        "values, so the file was not read. Fix the file and try again.")


class UnreadableCsvError(ValueError):
    """The file is not valid CSV (for example a quote that is never closed)."""


@dataclass
class RawTable:
    name: str
    path: Path
    header: list[str]
    data: pd.DataFrame          # all columns as text, plus SOURCE_ROW (int64) as the first column
    sha256: str

    @property
    def records(self) -> int:
        return len(self.data)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_table_path(business_id: str, table: str, data_dir: Path = DATA_DIR) -> Path:
    return raw_dir(business_id, Path(data_dir)) / f"{table}.csv"     # data_dir may be given as text


def _read_kwargs() -> dict:
    # index_col=False: never use the first column as an index (defence in depth; shapes are checked first)
    return {"dtype": str, "keep_default_na": False, "na_filter": False, "encoding": ENCODING, "index_col": False}


def find_malformed_records(path: Path, limit: int = EXAMPLE_LIMIT) -> tuple[int, list[tuple[int, int]], int]:
    """(count, first ``limit`` (source_row, fields found), header fields) for records whose number of
    fields differs from the header. Records are numbered exactly like source_row: blank lines and
    unquoted whitespace-only lines are not records (pandas skips them); a quoted value may contain
    line breaks. Raises UnreadableCsvError if the file is not valid CSV."""
    lines: list[str] = []

    def feed(handle):
        for line in handle:
            lines.append(line)
            yield line

    path = Path(path)
    previous = csv.field_size_limit()
    csv.field_size_limit(2**31 - 1)               # pandas has no field size limit; do not fail on long text
    try:
        with path.open("r", encoding=ENCODING, newline="") as handle:
            reader = csv.reader(feed(handle), strict=True)
            header, record, count, examples = None, 0, 0, []
            try:
                header = next(reader, [])
                lines.clear()
                for fields in reader:
                    physical = "".join(lines)
                    lines.clear()
                    if not fields or (len(fields) == 1 and not fields[0].strip()
                                      and not physical.strip().startswith('"')):
                        continue
                    record += 1
                    if len(fields) != len(header):
                        count += 1
                        if len(examples) < limit:
                            examples.append((record, len(fields)))
            except csv.Error as error:
                where = "in the header" if header is None else f"in or after data record {record + 1}"
                raise UnreadableCsvError(f"{path.name}: not valid CSV {where} ({error}); "
                                         "the file was not read") from None
    finally:
        csv.field_size_limit(previous)
    return count, examples, len(header)


def check_record_shapes(path: Path) -> str:
    """Raise MalformedRecordsError if any record's field count differs from the header.

    Returns the file's SHA-256. Content already checked in this process is not checked again.
    """
    path = Path(path)
    before = file_sha256(path)
    if before in _VALIDATED:
        return before
    count, examples, width = find_malformed_records(path)
    if count:
        raise MalformedRecordsError(path, count, examples, width)
    if file_sha256(path) != before:
        raise RuntimeError(f"{path.name} changed while it was being checked; try again")
    _VALIDATED[before] = None
    while len(_VALIDATED) > _VALIDATED_LIMIT:
        _VALIDATED.pop(next(iter(_VALIDATED)))
    return before


def read_header(path: Path) -> list[str]:
    """The header exactly as written. (pandas would silently rename duplicates to "a.1".)"""
    with Path(path).open("r", encoding=ENCODING, newline="") as handle:
        return next(csv.reader(handle), [])


def _check_header(path: Path, header: list[str]) -> None:
    if not header:
        raise ValueError(f"{path.name}: file has no header")
    if len(set(header)) != len(header):
        raise ValueError(f"{path.name}: duplicate column names in header")
    if SOURCE_ROW in header:
        raise ValueError(f"{path.name}: raw file already has a '{SOURCE_ROW}' column")


def iter_raw_chunks(path: Path, chunk_size: int) -> Iterator[pd.DataFrame]:
    """Yield the file in chunks, each with correct, continuing source_row numbers.

    The record shapes are checked before the first chunk is yielded (MalformedRecordsError). If the
    file is read to the end, its checksum is compared with the one taken before reading.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw file not found: {path}")
    _check_header(path, read_header(path))
    checked = check_record_shapes(path)
    next_row = 1
    with pd.read_csv(path, chunksize=chunk_size, **_read_kwargs()) as reader:
        for chunk in reader:
            chunk.insert(0, SOURCE_ROW, pd.RangeIndex(next_row, next_row + len(chunk)).to_numpy(dtype="int64"))
            next_row += len(chunk)
            yield chunk.reset_index(drop=True)
    if file_sha256(path) != checked:
        raise RuntimeError(f"{path.name} changed while it was being read; try again")


def read_raw_file(path: Path, name: str | None = None, chunk_size: int | None = None) -> RawTable:
    if chunk_size is not None and chunk_size < 1:
        raise ValueError("chunk_size must be at least 1 (or None to read the whole file)")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw file not found: {path}")
    before = file_sha256(path)
    header = read_header(path)
    _check_header(path, header)
    if check_record_shapes(path) != before:
        raise RuntimeError(f"{path.name} changed while it was being read; try again")
    if chunk_size is not None:
        chunks = list(iter_raw_chunks(path, chunk_size))
        data = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=[SOURCE_ROW, *header])
    else:
        data = pd.read_csv(path, **_read_kwargs())
        data.insert(0, SOURCE_ROW, pd.RangeIndex(1, len(data) + 1).to_numpy(dtype="int64"))
    data[SOURCE_ROW] = data[SOURCE_ROW].astype("int64")
    after = file_sha256(path)
    if before != after:
        raise RuntimeError(f"{path.name} changed while it was being read; try again")
    return RawTable(name=name or path.stem, path=path, header=header, data=data, sha256=before)


def read_raw_table(business_id: str, table: str, data_dir: Path = DATA_DIR,
                   chunk_size: int | None = None) -> RawTable:
    return read_raw_file(raw_table_path(business_id, table, data_dir), table, chunk_size)


def read_raw_tables(business_id: str, tables, data_dir: Path = DATA_DIR,
                    chunk_size: int | None = None) -> dict[str, RawTable]:
    return {t: read_raw_table(business_id, t, data_dir, chunk_size) for t in tables}
