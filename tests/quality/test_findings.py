"""Findings: IDs, schema, ordering, incremental storage, streamed merge, cleanup and counts."""

import pandas as pd
import pytest

from pipeline.quality import findings as F
from pipeline.quality.config.fashion_retail import CONTRACT

ORDER = {c: i for i, c in enumerate(CONTRACT.table("sales").column_names)}


def rows(*source_rows):
    return pd.DataFrame({"source_row": list(source_rows), "business_id": "fashion_retail",
                         "record_key": [f"S{r:07d}" for r in source_rows]})


def range_findings(*source_rows, column="quantity"):
    return F.build("sales", CONTRACT.rule("GEN_RANGE"), rows(*source_rows), column=column, observed="999")


# ---------- IDs ----------

def test_finding_id_format():
    assert F.finding_id("sales", 1234, "GEN_RANGE", "quantity") == "sales:r0000001234:GEN_RANGE:quantity"
    assert F.finding_id("returns", 88, "GEN_ORPHAN", "sale_id") == "returns:r0000000088:GEN_ORPHAN:sale_id"
    assert F.finding_id("sales", 5, "SAL_LINE_ARITHMETIC", None) == "sales:r0000000005:SAL_LINE_ARITHMETIC:-"
    assert F.finding_id("sales", None, "DS_MISSING_COLUMN", "net_amount") == "sales:d:DS_MISSING_COLUMN:net_amount"


def test_dataset_level_findings_get_distinct_ids():
    rule = CONTRACT.rule("DS_MISSING_COLUMN")
    frame = pd.DataFrame({"source_row": [None, None], "business_id": "fashion_retail", "record_key": [None, None]})
    f = F.build("sales", rule, frame, column=pd.Series(["net_amount", "channel"]))
    assert f["finding_id"].tolist() == ["sales:d:DS_MISSING_COLUMN:net_amount", "sales:d:DS_MISSING_COLUMN:channel"]
    assert f["source_row"].isna().all() and f["level"].eq("dataset").all()


def test_padding_makes_text_order_match_number_order():
    ids = [F.finding_id("sales", r, "GEN_RANGE", "quantity") for r in (9, 10, 100, 2)]
    assert sorted(ids) == [F.finding_id("sales", r, "GEN_RANGE", "quantity") for r in (2, 9, 10, 100)]


# ---------- Building ----------

def test_build_fills_rule_metadata_and_schema():
    f = range_findings(3)
    assert list(f.columns) == F.FINDING_COLUMNS
    row = f.iloc[0]
    assert (row["rule_id"], row["issue_category"], row["issue_subtype"], row["severity"], row["level"],
            row["dimension"], row["detection_method"]) == (
        "GEN_RANGE", "outlier", "business_rule", "high", "cell", "validity", "deterministic_rule")
    assert row["is_primary"] and row["root_cause_finding_id"] is None
    assert str(f["source_row"].dtype) == "Int64"


def test_root_cause_makes_a_finding_secondary():
    cause = pd.Series(["sales:r0000000003:GEN_RANGE:quantity"], index=[0])
    f = F.build("sales", CONTRACT.rule("SAL_LINE_ARITHMETIC"), rows(3), root_cause=cause)
    assert not f["is_primary"].iloc[0] and f["root_cause_finding_id"].iloc[0] == cause.iloc[0]


def test_severity_override_and_empty_input():
    f = F.build("sales", CONTRACT.rule("GEN_MISSING_REQUIRED"), rows(1), column="customer_id",
                severity=CONTRACT.rule("GEN_RANGE").severity)
    assert f["severity"].iloc[0] == "high"
    assert F.build("sales", CONTRACT.rule("GEN_RANGE"), rows().iloc[:0]).empty


def test_text_helpers_always_return_text():
    assert F.text(pd.Series([], dtype=float)).dtype == object
    assert ("x " + F.text(pd.Series([], dtype=float))).empty
    assert F.text(pd.Series([1.234])).iloc[0] == "1.23" and F.whole(pd.Series([3.0])).iloc[0] == "3"


# ---------- Writer: ordering, merge, uniqueness, cleanup ----------

def _writer(tmp_path, batch_rows=2):
    w = F.FindingsWriter(tmp_path / "out", F.PickleFormat(), {"sales": ORDER}, batch_rows=batch_rows)
    w.start_dataset("sales")
    return w


def test_streamed_merge_interleaves_end_findings_in_order(tmp_path):
    w = _writer(tmp_path)
    w.add("sales", range_findings(2, 5, 9))
    w.add("sales", range_findings(12, 20))
    end = F.build("sales", CONTRACT.rule("SAL_ORDER_SAME_DATE"), rows(1, 6, 12, 25), column="order_date")
    w.finish_dataset("sales", end)
    out = tmp_path / "out" / "findings.pkl"
    w.combine(out)
    result = F.PickleFormat.read(out)
    assert result["source_row"].tolist() == [1, 2, 5, 6, 9, 12, 12, 20, 25]
    # Same record: contract column order decides (order_date comes before quantity in sales).
    same = result[result["source_row"] == 12]
    assert same["column"].tolist() == ["order_date", "quantity"]
    assert result["finding_id"].is_unique


def test_dataset_level_findings_come_first(tmp_path):
    w = _writer(tmp_path)
    frame = pd.DataFrame({"source_row": [None], "business_id": "fashion_retail", "record_key": [None]})
    w.add("sales", F.build("sales", CONTRACT.rule("DS_UNEXPECTED_COLUMN"), frame, column=pd.Series(["notes"])))
    w.add("sales", range_findings(1))
    w.combine(tmp_path / "out" / "f.pkl")
    assert F.PickleFormat.read(tmp_path / "out" / "f.pkl")["rule_id"].tolist() == ["DS_UNEXPECTED_COLUMN", "GEN_RANGE"]


def test_out_of_order_parts_are_refused(tmp_path):
    w = _writer(tmp_path)
    w.add("sales", range_findings(10))
    with pytest.raises(RuntimeError, match="out of source_row order"):
        w.add("sales", range_findings(3))


def test_duplicate_ids_stop_the_combine(tmp_path):
    w = _writer(tmp_path)
    w.add("sales", range_findings(4))
    w.finish_dataset("sales", range_findings(4))           # same rule, row and column again
    with pytest.raises(F.DuplicateFindingError):
        w.combine(tmp_path / "out" / "f.pkl")


def test_parts_are_removed_after_combine(tmp_path):
    w = _writer(tmp_path)
    w.add("sales", range_findings(1, 2, 3))
    assert any((tmp_path / "out" / "_parts").rglob("*.pkl"))
    w.combine(tmp_path / "out" / "f.pkl")
    assert not (tmp_path / "out" / "_parts").exists()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["f.pkl"]


def test_csv_matches_and_uses_unix_line_endings(tmp_path):
    w = _writer(tmp_path)
    w.add("sales", range_findings(1, 2))
    w.combine(tmp_path / "out" / "f.pkl", tmp_path / "out" / "f.csv")
    data = (tmp_path / "out" / "f.csv").read_bytes()
    assert b"\r\n" not in data
    csv = pd.read_csv(tmp_path / "out" / "f.csv")
    assert list(csv.columns) == F.FINDING_COLUMNS and csv["finding_id"].tolist() == \
        F.PickleFormat.read(tmp_path / "out" / "f.pkl")["finding_id"].tolist()


def test_counts_exclude_secondary_findings(tmp_path):
    w = _writer(tmp_path)
    primary = range_findings(1)
    secondary = F.build("sales", CONTRACT.rule("SAL_LINE_ARITHMETIC"), rows(1),
                        root_cause=pd.Series([primary["finding_id"].iloc[0]], index=[0]))
    w.add("sales", pd.concat([primary, secondary]))
    w.combine(tmp_path / "out" / "f.pkl")
    c = w.counts["sales"]
    assert (c.findings, c.primary, c.secondary) == (2, 1, 1)
    assert dict(c.by_rule) == {"GEN_RANGE": 1} and dict(c.secondary_by_rule) == {"SAL_LINE_ARITHMETIC": 1}
    assert c.affected_records == 1


def test_parquet_format_round_trip(tmp_path):
    """Requires pyarrow (installed in the project environment)."""
    fmt = F.ParquetFormat()
    w = F.FindingsWriter(tmp_path / "out", fmt, {"sales": ORDER}, batch_rows=2)
    w.start_dataset("sales")
    w.add("sales", range_findings(1, 2, 3))
    w.finish_dataset("sales", F.build("sales", CONTRACT.rule("SAL_ORDER_SAME_DATE"), rows(2), column="order_date"))
    w.combine(tmp_path / "out" / "findings.parquet")
    back = fmt.read(tmp_path / "out" / "findings.parquet")
    assert back["source_row"].tolist() == [1, 2, 2, 3]
    assert str(back["source_row"].dtype) == "Int64" and back["is_primary"].dtype == bool
    assert back["root_cause_finding_id"].isna().all()
    assert not (tmp_path / "out" / "_parts").exists()


def test_parquet_row_groups_respect_batch_rows(tmp_path):
    """Requires pyarrow (installed in the project environment). Production format: every part,
    run and the final file are written in row groups of at most batch_rows."""
    import pyarrow.parquet as pq
    fmt = F.ParquetFormat()
    w = F.FindingsWriter(tmp_path / "out", fmt, {"sales": ORDER}, batch_rows=4)
    w.start_dataset("sales")
    w.add("sales", range_findings(*range(1, 22, 2)))                     # 11 findings in one call
    w.finish_dataset("sales", range_findings(*range(20, 1, -2), column="order_date"))   # 10, one frame
    def row_groups(path):
        with pq.ParquetFile(path) as source:              # closed at once (Windows deletes these files)
            meta = source.metadata
            return [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]

    stored = sorted((tmp_path / "out" / "_parts").rglob("*.parquet"))
    sizes = [n for f in stored for n in row_groups(f)]
    assert stored and max(sizes) <= 4 and sum(sizes) == 21
    w.combine(tmp_path / "out" / "findings.parquet")
    assert max(row_groups(tmp_path / "out" / "findings.parquet")) <= 4
    assert fmt.read(tmp_path / "out" / "findings.parquet")["source_row"].tolist() == list(range(1, 22))
    assert not (tmp_path / "out" / "_parts").exists()


# ---------- Large end-of-table findings: bounded memory ----------

class _Recording(F.PickleFormat):
    """PickleFormat that records every frame size written, read and appended, the number of
    end-run files alive at once, and how many files are open (to check they are all closed)."""

    def __init__(self):
        self.max_read = self.max_appended = self.max_written = self.max_end_runs = 0
        self.open_files = 0

    def iter_part(self, path, batch_rows):
        self.open_files += 1
        try:
            for df in super().iter_part(path, batch_rows):
                self.max_read = max(self.max_read, len(df))
                yield df
        finally:
            self.open_files -= 1

    def write_part(self, df, path):
        self.max_written = max(self.max_written, len(df))
        super().write_part(df, path)

    def open_output(self, path):
        if path.name.startswith("end-"):
            self.max_end_runs = max(self.max_end_runs, len(list(path.parent.glob("end-*"))) + 1)
        inner, fmt = super().open_output(path), self

        class _Spy:
            def append(self, df):
                fmt.max_appended = max(fmt.max_appended, len(df))
                inner.append(df)

            def close(self):
                inner.close()

        return _Spy()

    def largest(self):
        return max(self.max_read, self.max_appended, self.max_written)


def _scattered_end_findings(total, frame_rows, seed=7):
    """End-of-table findings arriving as many unsorted frames whose rows interleave with each other."""
    import numpy as np
    order = np.random.default_rng(seed).permutation(np.arange(1, total + 1) * 2)   # even source_rows
    for start in range(0, total, frame_rows):
        yield range_findings(*[int(r) for r in order[start:start + frame_rows]], column="order_date")


def test_large_end_of_table_findings_are_merged_in_bounded_batches(tmp_path, monkeypatch):
    import tracemalloc
    monkeypatch.setattr(F, "MAX_END_RUNS", 3)                 # small fan-in: exercise several merge levels
    total, batch = 16_000, 500
    fmt = _Recording()
    w = F.FindingsWriter(tmp_path / "out", fmt, {"sales": ORDER}, batch_rows=batch)
    w.start_dataset("sales")
    for start in range(1, 2 * total, 2 * batch):              # row-phase findings on odd source_rows
        w.add("sales", range_findings(*range(start, min(start + 2 * batch, 2 * total), 2)))
    w.finish_dataset("sales", _scattered_end_findings(total, frame_rows=300))
    # 32 runs of exactly 500 findings were written. 32 is 1012 in base 3, so tiered compaction
    # leaves one level-3 run, one level-1 run and two level-0 runs. Files alive at once never
    # exceed 2 per level over 4 levels, plus the run that triggers a merge and the merge's output.
    assert sorted(level for level, _ in w._end["sales"]) == [0, 0, 1, 3]
    assert fmt.max_end_runs <= (3 - 1) * 4 + 2

    tracemalloc.start()
    w.combine(tmp_path / "out" / "f.pkl")
    _, combine_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Structural bound: no frame larger than batch_rows is ever read, written or appended,
    # and every file opened for reading was closed again.
    assert fmt.largest() <= batch and fmt.open_files == 0
    # Measured bound: combining used far less memory than holding the end-of-table findings at once.
    tracemalloc.start()
    everything = pd.concat(list(_scattered_end_findings(total, frame_rows=300)), ignore_index=True)
    _, all_at_once = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del everything
    # Measured ratio about 4.0 at this small size (fixed pandas overhead dominates); a third leaves a
    # safe margin. test_memory_stays_flat_as_end_of_table_findings_grow checks growth at scale.
    assert combine_peak < all_at_once / 3, (combine_peak, all_at_once)

    result = F.PickleFormat.read(tmp_path / "out" / "f.pkl")
    assert result["source_row"].tolist() == list(range(1, 2 * total + 1))
    assert result["finding_id"].is_unique and w.counts["sales"].findings == 2 * total
    assert not (tmp_path / "out" / "_parts").exists()


def test_end_findings_may_arrive_as_a_stream_or_a_frame(tmp_path):
    expected = None
    for name, end in (("frame", range_findings(6, 2, 4, column="order_date")),
                      ("stream", iter([range_findings(6, column="order_date"),
                                       range_findings(2, 4, column="order_date")]))):
        w = F.FindingsWriter(tmp_path / name, F.PickleFormat(), {"sales": ORDER}, batch_rows=1)
        w.start_dataset("sales")
        w.add("sales", range_findings(1, 3, 5))
        w.finish_dataset("sales", end)
        w.combine(tmp_path / name / "f.pkl")
        result = F.PickleFormat.read(tmp_path / name / "f.pkl")
        assert result["source_row"].tolist() == [1, 2, 3, 4, 5, 6]
        expected = result if expected is None else expected
        pd.testing.assert_frame_equal(result, expected)


def test_merge_refuses_an_unsorted_source():
    late, early = range_findings(9), range_findings(3)
    with pytest.raises(RuntimeError, match="not sorted"):
        list(F.merge_sorted([iter([pd.concat([late, early], ignore_index=True)]), iter([range_findings(5)])], ORDER))


# ---------- Strict batch limit (oversized incoming frames) ----------

def _bounded_writer(tmp_path, batch, name="out", fmt=None):
    fmt = fmt or _Recording()
    w = F.FindingsWriter(tmp_path / name, fmt, {"sales": ORDER}, batch_rows=batch)
    w.start_dataset("sales")
    return w, fmt


def _watch_buffers(monkeypatch):
    """Record the largest frame given sort keys: every merge buffer and every run being sorted."""
    seen = {"max": 0}
    original = F.add_sort_keys

    def spy(df, order):
        seen["max"] = max(seen["max"], len(df))
        return original(df, order)

    monkeypatch.setattr(F, "add_sort_keys", spy)
    return seen


def _end_rows(*source_rows):
    return range_findings(*source_rows, column="order_date")


def test_single_frame_larger_than_batch_rows_is_split(tmp_path, monkeypatch):
    buffers = _watch_buffers(monkeypatch)
    w, fmt = _bounded_writer(tmp_path, batch=7)
    w.finish_dataset("sales", _end_rows(*range(100, 0, -1)))          # one unsorted frame of 100
    # 15 runs (14 of 7 and one of 2); the first 8 were merged into one level-1 run.
    assert sorted(level for level, _ in w._end["sales"]) == [0] * 7 + [1]
    w.combine(tmp_path / "out" / "f.pkl")
    assert fmt.largest() <= 7 and buffers["max"] <= 7 and fmt.open_files == 0
    assert F.PickleFormat.read(tmp_path / "out" / "f.pkl")["source_row"].tolist() == list(range(1, 101))


def test_stream_of_several_oversized_frames_is_split(tmp_path, monkeypatch):
    buffers = _watch_buffers(monkeypatch)
    w, fmt = _bounded_writer(tmp_path, batch=10)
    w.add("sales", range_findings(*range(1, 200, 2)))                  # 100 row-phase findings, one call
    w.finish_dataset("sales", iter([_end_rows(*range(198, 100, -2)), _end_rows(*range(100, 0, -2)),
                                    _end_rows(), None, _end_rows(*range(2, 3))[:0]]))
    w.combine(tmp_path / "out" / "f.pkl")
    assert fmt.largest() <= 10 and fmt.open_files == 0
    assert F.PickleFormat.read(tmp_path / "out" / "f.pkl")["source_row"].tolist() == list(range(1, 200))
    assert buffers["max"] == 100            # only the row-phase call itself is sorted whole (one chunk)


def test_production_mismatch_chunk_50000_batch_10000(tmp_path, monkeypatch):
    """The detector yields end-of-table frames of up to chunk_size (50,000); the writer's
    batch_rows is 10,000. Nothing larger than 10,000 may be buffered, written, read or appended."""
    w, fmt = _bounded_writer(tmp_path, batch=10_000)
    big = list(_scattered_end_findings(50_000, frame_rows=50_000))
    assert len(big) == 1 and len(big[0]) == 50_000
    buffers = _watch_buffers(monkeypatch)
    w.finish_dataset("sales", iter(big))
    assert [level for level, _ in w._end["sales"]] == [0] * 5
    w.combine(tmp_path / "out" / "f.pkl")
    assert fmt.largest() <= 10_000 and buffers["max"] <= 10_000 and fmt.open_files == 0
    result = F.PickleFormat.read(tmp_path / "out" / "f.pkl")
    assert result["source_row"].tolist() == list(range(2, 100_001, 2)) and w.counts["sales"].findings == 50_000


def test_results_do_not_depend_on_frame_or_batch_size(tmp_path):
    rows = list(range(1, 400, 2))                                          # 200 row-phase findings
    ends = [r + 1 for r in range(1, 400, 2)][::-1]                         # 200 end findings, reversed
    outputs, counts = [], []
    for i, (batch, frame) in enumerate([(1, 200), (3, 1), (10, 7), (64, 200), (10_000, 50)]):
        w = F.FindingsWriter(tmp_path / f"o{i}", F.PickleFormat(), {"sales": ORDER}, batch_rows=batch)
        w.start_dataset("sales")
        for start in range(0, len(rows), 25):
            w.add("sales", range_findings(*rows[start:start + 25]))
        w.finish_dataset("sales", (_end_rows(*ends[s:s + frame]) for s in range(0, len(ends), frame)))
        w.combine(tmp_path / f"o{i}" / "f.pkl", tmp_path / f"o{i}" / "f.csv")
        outputs.append(F.PickleFormat.read(tmp_path / f"o{i}" / "f.pkl"))
        c = w.counts["sales"]
        counts.append((c.findings, c.primary, c.secondary, dict(c.by_rule), c.affected_records))
        assert (tmp_path / f"o{i}" / "f.csv").read_bytes() == (tmp_path / "o0" / "f.csv").read_bytes()
    for other in outputs[1:]:
        pd.testing.assert_frame_equal(other, outputs[0])
    assert outputs[0]["source_row"].tolist() == list(range(1, 401))
    assert all(c == counts[0] for c in counts)
    assert counts[0][4] == 400


def test_batch_rows_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="batch_rows"):
        F.FindingsWriter(tmp_path, F.PickleFormat(), {"sales": ORDER}, batch_rows=0)


def test_rebatch_never_exceeds_the_limit_and_keeps_order():
    frames = [_end_rows(*range(a, b)) for a, b in ((1, 2), (2, 30), (30, 31), (31, 31), (31, 64))]
    out = list(F.rebatch(iter(frames), 8))
    assert [len(f) for f in out] == [8, 8, 8, 8, 8, 8, 8, 7]
    assert pd.concat(out)["source_row"].tolist() == list(range(1, 64))


# ---------- Files are closed when a merge fails ----------

def test_failed_combine_closes_every_source_file(tmp_path):
    w, fmt = _bounded_writer(tmp_path, batch=4)
    w.add("sales", range_findings(*range(1, 30)))
    w.finish_dataset("sales", _end_rows(*range(40, 60)))
    w.finish_dataset("sales", range_findings(15))                         # duplicate of a row-phase finding
    with pytest.raises(F.DuplicateFindingError) as failure:
        w.combine(tmp_path / "out" / "f.pkl")
    # Checked while the exception (and its traceback) is still alive, as when StagedOutputs cleans
    # up during a failing run: an unclosed source would still hold its file open here.
    assert fmt.open_files == 0 and failure.traceback is not None


def test_failed_compaction_closes_every_source_file(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "MAX_END_RUNS", 3)
    w, fmt = _bounded_writer(tmp_path, batch=2)
    real_open = fmt.open_output

    def failing_output(path):
        out = real_open(path)
        if path.name.startswith("end-") and len(list(path.parent.glob("end-*"))) >= 4:   # the merge output
            class _Broken:
                def append(self, df):
                    raise OSError("disk full")

                def close(self):
                    out.close()
            return _Broken()
        return out

    fmt.open_output = failing_output
    with pytest.raises(OSError, match="disk full") as failure:
        w.finish_dataset("sales", _end_rows(*range(1, 20)))
    assert fmt.open_files == 0 and failure.traceback is not None          # checked while the traceback lives


# ---------- Realistic size ----------

@pytest.mark.slow
def test_memory_stays_flat_as_end_of_table_findings_grow(tmp_path):
    """Measured with tracemalloc at production settings (batch_rows 10,000, incoming frames of
    50,000 like chunk_size): peak memory while storing and merging 400,000 end-of-table
    findings is no larger than for 100,000. Both sizes involve run compaction."""
    import tracemalloc
    peaks = {}
    for total in (100_000, 400_000):
        w = F.FindingsWriter(tmp_path / str(total), _Recording(), {"sales": ORDER}, batch_rows=10_000)
        w.start_dataset("sales")
        tracemalloc.start()
        w.finish_dataset("sales", _scattered_end_findings(total, frame_rows=50_000))
        w.combine(tmp_path / str(total) / "f.pkl")
        peaks[total] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert w.counts["sales"].findings == total
        assert w.format.largest() <= 10_000 and w.format.open_files == 0
    # The 50,000-row input frame is part of both peaks; nothing may grow with the total.
    assert peaks[400_000] < peaks[100_000] * 1.25, peaks
