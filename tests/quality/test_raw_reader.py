"""The raw reader returns text exactly as stored, numbers records correctly and never changes files."""

import os

import pandas as pd
import pytest

from pipeline.ingestion.raw_reader import (
    SOURCE_ROW,
    file_sha256,
    iter_raw_chunks,
    read_raw_file,
    read_raw_table,
)

def _write(path, text: str):
    path.write_bytes(text.encode("utf-8"))
    return path


@pytest.fixture
def sample(tmp_path):
    text = (
        'business_id,sale_id,channel,unit_price,note\n'
        'fashion_retail,S1, store ,"₹1,299.00",NA\n'
        'fashion_retail,S2,online,,null\n'
        'fashion_retail,S3,ONLINE ,499.00,"line one\nline two"\n'
        'fashion_retail,S4,store,0,\n'
    )
    return _write(tmp_path / "sales.csv", text)


def test_values_are_kept_exactly_as_text(sample):
    table = read_raw_file(sample)
    data = table.data
    assert list(data.columns) == [SOURCE_ROW, "business_id", "sale_id", "channel", "unit_price", "note"]
    assert data.loc[0, "channel"] == " store "            # spaces kept
    assert data.loc[0, "unit_price"] == "₹1,299.00"       # currency text kept, not parsed
    assert data.loc[0, "note"] == "NA"                    # not turned into a missing value
    assert data.loc[1, "note"] == "null"
    assert data.loc[1, "unit_price"] == ""                # empty cell stays an empty string
    assert data.loc[3, "unit_price"] == "0"               # "0" is not confused with empty
    assert data.loc[2, "note"] == "line one\nline two"
    assert all(data[c].map(type).eq(str).all() for c in table.header)


def test_source_row_counts_data_records_not_lines(sample):
    data = read_raw_file(sample).data
    # Record 3 contains a line break; record 4 must still be source_row 4.
    assert data[SOURCE_ROW].tolist() == [1, 2, 3, 4]
    assert str(data[SOURCE_ROW].dtype) == "int64"
    assert data.loc[data["sale_id"] == "S4", SOURCE_ROW].item() == 4


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 10])
def test_chunked_reading_gives_identical_result(sample, chunk_size):
    whole = read_raw_file(sample).data
    chunked = read_raw_file(sample, chunk_size=chunk_size).data
    pd.testing.assert_frame_equal(whole, chunked)
    pieces = list(iter_raw_chunks(sample, chunk_size))
    assert [r for p in pieces for r in p[SOURCE_ROW]] == [1, 2, 3, 4]


def test_byte_order_mark_is_accepted(tmp_path):
    path = tmp_path / "bom.csv"
    path.write_bytes("﻿business_id,x\nfashion_retail,1\n".encode("utf-8"))
    assert read_raw_file(path).header == ["business_id", "x"]


def test_checksum_and_file_untouched(sample):
    before_bytes, before_mtime = sample.read_bytes(), os.stat(sample).st_mtime_ns
    table = read_raw_file(sample)
    assert table.sha256 == file_sha256(sample)
    assert sample.read_bytes() == before_bytes
    assert os.stat(sample).st_mtime_ns == before_mtime


def test_header_only_file(tmp_path):
    path = _write(tmp_path / "empty.csv", "business_id,a,b\n")
    table = read_raw_file(path)
    assert table.records == 0 and table.header == ["business_id", "a", "b"]
    assert read_raw_file(path, chunk_size=5).header == ["business_id", "a", "b"]


def test_clear_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_raw_file(tmp_path / "missing.csv")
    with pytest.raises(ValueError, match="duplicate column"):
        read_raw_file(_write(tmp_path / "dup.csv", "a,a\n1,2\n"))
    with pytest.raises(ValueError, match="source_row"):
        read_raw_file(_write(tmp_path / "sr.csv", "source_row,a\n1,2\n"))
    with pytest.raises(ValueError):
        list(iter_raw_chunks(_write(tmp_path / "ok.csv", "a\n1\n"), 0))


@pytest.mark.parametrize("chunk_size", [0, -1, -100])
def test_invalid_chunk_size_is_rejected_not_ignored(sample, chunk_size):
    with pytest.raises(ValueError, match="chunk_size"):
        read_raw_file(sample, chunk_size=chunk_size)


def test_generated_tables_read_with_full_numbering(generated_data_dir, contract):
    for name in contract.tables:
        path = generated_data_dir / "raw" / "fashion_retail" / f"{name}.csv"
        before = file_sha256(path)
        table = read_raw_table("fashion_retail", name, generated_data_dir)
        lines = path.read_text(encoding="utf-8").count("\n") - 1        # no embedded line breaks here
        assert table.records == lines, name
        assert table.data[SOURCE_ROW].tolist() == list(range(1, lines + 1))
        assert table.sha256 == before == file_sha256(path)


# ---------- Records with the wrong number of fields are refused, never shifted or filled ----------

from pipeline.ingestion import raw_reader as R  # noqa: E402

HEADER = "business_id,sale_id,channel,unit_price,note\n"
GOOD = ['fashion_retail,S1,store,10,a\n', 'fashion_retail,S2,online,20,"multi\nline\n\nnote"\n',
        'fashion_retail,S3,store,30,\n', '\n', '   \n', 'fashion_retail,S4,online,40,"x,y"\n',
        'fashion_retail,S5,store,50,b\n', 'fashion_retail,S6,store,60,c\n']     # 6 records


def _every_way(path):
    """Read the file each way the pipeline can: whole file, chunked (several sizes), chunk iterator."""
    outcomes = []
    for reader in ([lambda: read_raw_file(path)] +
                   [lambda n=n: read_raw_file(path, chunk_size=n) for n in (1, 2, 3, 4, 1000)] +
                   [lambda n=n: pd.concat(list(iter_raw_chunks(path, n))) for n in (1, 3)]):
        try:
            reader()
            outcomes.append("read")
        except R.MalformedRecordsError as error:
            outcomes.append((error.dataset, error.count, error.examples, error.expected))
    return outcomes


@pytest.mark.parametrize("bad_line,fields", [("fashion_retail,S9,store,99\n", 4),                 # too few
                                             ("fashion_retail,S9,store,99,n,EXTRA\n", 6),         # too many
                                             ('fashion_retail,S9,"store\nmore",99\n', 4)])        # multiline, too few
@pytest.mark.parametrize("position", [0, 1, 2, 3, 5, 8])                  # first, after multiline, chunk boundaries, last
def test_wrong_field_count_is_refused_the_same_way_by_every_read_path(tmp_path, bad_line, fields, position):
    lines = GOOD[:position] + [bad_line] + GOOD[position:]
    path = _write(tmp_path / "sales.csv", HEADER + "".join(lines))
    records_before = sum(1 for line in GOOD[:position] if line.strip())   # blank/whitespace lines are not records
    expected = ("sales", 1, [(records_before + 1, fields)], 5)
    assert _every_way(path) == [expected] * 8


def test_several_malformed_records_are_all_counted_and_listed(tmp_path):
    lines = HEADER + "".join(f"fashion_retail,S{i},store,{i}\n" for i in range(1, 14))   # 13 records, 4 fields
    with pytest.raises(R.MalformedRecordsError) as caught:
        read_raw_file(_write(tmp_path / "sales.csv", lines))
    error = caught.value
    assert (error.count, error.expected, len(error.examples)) == (13, 5, R.EXAMPLE_LIMIT)
    assert error.examples[0] == (1, 4) and "and 3 more" in str(error) and "sales.csv" in str(error)


def test_extra_field_in_first_record_never_shifts_columns(tmp_path):
    path = _write(tmp_path / "sales.csv", HEADER + "fashion_retail,S1,store,10,a,EXTRA\n" + "".join(GOOD))
    assert _every_way(path) == [("sales", 1, [(1, 6)], 5)] * 8


def test_valid_file_with_multiline_and_blank_lines_reads_identically_every_way(tmp_path):
    path = _write(tmp_path / "sales.csv", HEADER + "".join(GOOD))
    whole = read_raw_file(path).data
    assert whole[SOURCE_ROW].tolist() == [1, 2, 3, 4, 5, 6]
    assert whole.loc[1, "note"] == "multi\nline\n\nnote" and whole.loc[3, "note"] == "x,y"
    for n in (1, 2, 3, 4, 1000):
        pd.testing.assert_frame_equal(read_raw_file(path, chunk_size=n).data, whole)
        pd.testing.assert_frame_equal(pd.concat(list(iter_raw_chunks(path, n)), ignore_index=True), whole)


def test_quoted_blank_value_is_a_record_not_a_blank_line(tmp_path):
    path = _write(tmp_path / "t.csv", 'a,b\n1,2\n"   "\n3,4\n')
    with pytest.raises(R.MalformedRecordsError) as caught:
        read_raw_file(path)
    assert caught.value.examples == [(2, 1)]


def test_unclosed_quote_is_refused(tmp_path):
    path = _write(tmp_path / "t.csv", 'a,b\n1,2\n3,"open\n')
    with pytest.raises(R.UnreadableCsvError, match="in or after data record 2"):
        read_raw_file(path)
    with pytest.raises(R.UnreadableCsvError):
        list(iter_raw_chunks(path, 1))


def test_nothing_is_yielded_from_a_malformed_file(tmp_path):
    path = _write(tmp_path / "sales.csv", HEADER + "".join(GOOD) + "fashion_retail,S7\n")
    chunks = iter_raw_chunks(path, 1)
    with pytest.raises(R.MalformedRecordsError):
        next(chunks)                                  # refused before the first (valid) chunk


def test_shape_check_is_remembered_by_content_not_by_file_name(tmp_path, monkeypatch):
    path = _write(tmp_path / "sales.csv", HEADER + "".join(GOOD))
    calls = []
    real = R.find_malformed_records
    monkeypatch.setattr(R, "find_malformed_records", lambda p, *a: calls.append(p) or real(p, *a))
    monkeypatch.setattr(R, "_VALIDATED", {})
    read_raw_file(path)
    list(iter_raw_chunks(path, 2))
    assert len(calls) == 1                            # same content: checked once
    _write(path, HEADER + "".join(GOOD) + "fashion_retail,S7\n")       # same name, new content
    with pytest.raises(R.MalformedRecordsError):
        read_raw_file(path)
    assert len(calls) == 2


def test_file_changing_during_chunked_reading_is_detected(tmp_path):
    path = _write(tmp_path / "sales.csv", HEADER + "".join(GOOD))
    chunks = iter_raw_chunks(path, 2)
    next(chunks)
    _write(path, HEADER + "".join(GOOD).replace("S6", "S7"))
    with pytest.raises(RuntimeError, match="changed while it was being read"):
        list(chunks)


def test_data_folder_may_be_given_as_text(tmp_path):
    folder = tmp_path / "raw" / "fashion_retail"
    folder.mkdir(parents=True)
    _write(folder / "sales.csv", HEADER + "".join(GOOD))
    assert read_raw_table("fashion_retail", "sales", str(tmp_path)).records == 6
