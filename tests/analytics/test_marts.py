"""Persisted daily marts (CP 3.3; decisions M-1 to M-4): every column equals the direct KPI call, the marts reconcile,
rebuilds are byte-identical, and publishing is all-or-nothing (refusals, interrupted runs, rollback, --check).

The marts are built once per module on the hand-made dataset in pytest's temporary folders, and each test works on a
copy. Tests of the publishing mechanics replace the (unchanged) build with the frames already built, so that only
what they test runs; three tests do real builds (another folder, Parquet, and the reconciliation refusal). The Parquet test converts that
dataset to Parquet (needs pyarrow). The full-size test (slow) builds business- and category-day on the real data in
memory and never writes into data/ (decision M-3: product-day is verified by one full CLI run, recorded in the
CP 3.3 report).
"""

import hashlib
import json
import shutil
from decimal import Decimal

import pandas as pd
import pytest

from analytics import marts as M
from analytics import periods as P
from analytics.catalogue import compute
from analytics.data import load_dataset
from analytics.kpis import CORE_KPIS
from pipeline.ingestion.raw_reader import file_sha256
from pipeline.quality import clean_log as L
from pipeline.quality import outputs as O
from tests.analytics.conftest import B, CONTRACT, rich_tables, sale, tiny_tables, write_dataset

FMT = L.PickleTableFormat()


def _build(data_dir, *extra, table_format=FMT):
    return M.main(["--business", B, "--data-dir", str(data_dir), *extra], table_format=table_format)


def _hashes(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def _read(folder, name):
    return FMT.read(folder / f"{name}{FMT.suffix}", M.SCHEMAS[name])


ACTIVE_DAYS = ("2026-02-20", "2026-03-02", "2026-03-10", "2026-03-15", "2026-03-20", "2026-05-02", "2026-05-05")
QUIET_DAYS = ("2026-01-01", "2026-04-15", "2026-06-30")


@pytest.fixture(scope="module")
def prebuilt(tmp_path_factory):
    data_dir = write_dataset(tmp_path_factory.mktemp("marts") / "data", tiny_tables())
    captured, real = {}, M.build_marts

    def capture(ds, *args):
        captured.update(real(ds, *args))
        return captured
    M.build_marts = capture                      # module-scoped: restored below, before any test runs
    try:
        assert _build(data_dir) == 0
    finally:
        M.build_marts = real
    return data_dir, {name: frame.copy() for name, frame in captured.items()}


@pytest.fixture
def built(prebuilt, tmp_path):
    data_dir = tmp_path / "data"
    shutil.copytree(prebuilt[0], data_dir)
    return data_dir, M.marts_dir(B, data_dir)


@pytest.fixture
def quick(prebuilt, monkeypatch):
    """The build replaced by the frames already built: for tests of publishing, not of contents."""
    frames = prebuilt[1]
    monkeypatch.setattr(M, "build_marts", lambda ds, *a: {k: v.copy() for k, v in frames.items()})
    monkeypatch.setattr(M, "reconcile", lambda ds, marts, *a: {"stub": True})
    return frames


# ---------- contents ----------

def test_files_manifest_and_schemas(built):
    data_dir, folder = built
    assert sorted(p.name for p in folder.iterdir()) == ["business_day.pkl", "category_day.pkl", "manifest.json",
                                                        "product_day.pkl"]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    ds = load_dataset(B, data_dir, FMT)
    assert manifest["mart_version"] == M.MART_VERSION and manifest["data_fingerprint"] == ds.fingerprint
    assert {n: e["rows"] for n, e in manifest["files"].items()} == {"business_day": 181, "category_day": 7 * 181,
                                                                   "product_day": 3 * 181}
    for name, entry in manifest["files"].items():
        assert entry["sha256"] == file_sha256(folder / entry["file"])
        assert entry["columns"] == M.SCHEMAS[name]
    assert manifest["reconciliation"]["product_day_sample_equals_direct_kpi_calls"] == M.SAMPLE_SIZE
    assert "timestamp" not in json.dumps(manifest).lower()


def test_business_day_columns_equal_direct_kpi_calls(built):
    data_dir, folder = built
    ds = load_dataset(B, data_dir, FMT)
    frame = _read(folder, "business_day")
    assert list(frame["date"].dt.date) == [d.start for d in M._window_days(ds)]
    for row in frame[frame["date"].isin(pd.to_datetime(ACTIVE_DAYS + QUIET_DAYS))].itertuples(index=False):
        day = P.day(row.date.date(), ds.window)
        for column in CORE_KPIS + M.BUSINESS_EXTRA:
            expected = compute(ds, column, day).value
            got = getattr(row, column)
            assert (pd.isna(got) and expected is None) or got == expected, (row.date, column, got, expected)


def test_category_day_columns_equal_direct_kpi_calls(built):
    data_dir, folder = built
    ds = load_dataset(B, data_dir, FMT)
    frame = _read(folder, "category_day")
    assert list(frame.columns) == list(M.SCHEMAS["category_day"])
    for day_text in ACTIVE_DAYS + QUIET_DAYS[:1]:
        day = P.day(day_text, ds.window)
        rows = frame[frame["date"].dt.date == day.start]
        for row in rows.itertuples(index=False):
            for column in CORE_KPIS + M.CATEGORY_EXTRA:
                expected = compute(ds, column, day, {"category": row.category}).value
                got = getattr(row, column)
                assert (pd.isna(got) and expected is None) or got == expected, (day_text, row.category, column)


def test_product_day_columns_equal_direct_kpi_calls(built):
    data_dir, folder = built
    ds = load_dataset(B, data_dir, FMT)
    frame = _read(folder, "product_day")
    for row in frame[frame["date"].isin(pd.to_datetime(ACTIVE_DAYS + QUIET_DAYS))].itertuples(index=False):
        day = P.day(row.date.date(), ds.window)
        for column in M.PRODUCT_CORE + ("returned_units",):
            expected = compute(ds, column, day, {"product_id": row.product_id}).value
            assert getattr(row, column) == expected, (row.date, row.product_id, column)
    march10 = frame[(frame["date"] == "2026-03-10") & (frame["product_id"] == "P0001")].iloc[0]
    assert (march10["net_sales"], march10["units"], march10["orders"]) == (1800.0, 2, 1)
    refund = frame[(frame["date"] == "2026-03-02") & (frame["product_id"] == "P0001")].iloc[0]
    assert (refund["refunds"], refund["net_sales"], refund["returned_units"]) == (1000.0, 0.0, 1)
    assert frame.loc[frame["product_id"] == "P0002", "subcategory"].unique().tolist() == ["unknown"]
    assert frame["opening_stock"].isna().all() and frame["below_reorder"].isna().all()   # no inventory rows


def test_inventory_fields_are_copied_and_below_reorder_follows_the_rule(tmp_path):
    from analytics.data import load_dataset as load
    tables = tiny_tables()
    tables["inventory"] = [
        {"snapshot_date": "2026-03-10", "product_id": "P0001", "opening_stock": 10, "units_received": 0,
         "units_returned": 0, "units_sold": 2, "closing_stock": 8, "reorder_point": 8, "is_stockout": False},
        {"snapshot_date": "2026-03-10", "product_id": "P0002", "opening_stock": 5, "units_received": 0,
         "units_returned": 0, "units_sold": 1, "closing_stock": 4, "reorder_point": 3, "is_stockout": False}]
    data_dir = write_dataset(tmp_path / "data", tables)
    frame = L.conform(M.build_product_day(load(B, data_dir, FMT)), M.SCHEMAS["product_day"])
    day = frame[frame["date"] == "2026-03-10"].set_index("product_id")
    assert day.loc["P0001", "closing_stock"] == 8 and bool(day.loc["P0001", "below_reorder"]) is True
    assert bool(day.loc["P0002", "below_reorder"]) is False and pd.isna(day.loc["P0003", "closing_stock"])


# ---------- the one-pass count columns (performance revision) ----------

@pytest.fixture(scope="module")
def rich_marts(tmp_path_factory):
    ds = load_dataset(B, write_dataset(tmp_path_factory.mktemp("rich") / "data", rich_tables()), FMT)
    counts = M.count_columns(ds)
    return ds, {"business_day": L.conform(M.build_business_day(ds, counts), M.SCHEMAS["business_day"]),
                "category_day": L.conform(M.build_category_day(ds, counts), M.SCHEMAS["category_day"])}


def test_count_columns_equal_direct_kpi_calls_for_every_day_and_category(rich_marts):
    ds, marts = rich_marts
    business, category = marts["business_day"], marts["category_day"]
    assert business["stockout_days"].sum() == 5 and business["returned_units"].sum() == 4
    for row in business.itertuples(index=False):
        day = P.day(row.date.date(), ds.window)
        for column in M.COUNT_COLUMNS:
            assert getattr(row, column) == compute(ds, column, day).value, (row.date, column)
    active = category[(category["returned_units"] > 0) | (category["stockout_days"] > 0)]
    assert len(active) >= 6
    for row in pd.concat([active, category.iloc[::97]]).itertuples(index=False):
        day = P.day(row.date.date(), ds.window)
        for column in M.COUNT_COLUMNS:
            assert getattr(row, column) == compute(ds, column, day, {"category": row.category}).value


@pytest.mark.parametrize("name, column", [("business_day", "stockout_days"), ("category_day", "returned_units")])
def test_wrong_count_columns_are_caught_against_direct_kpi_calls(rich_marts, name, column):
    ds, built_marts = rich_marts
    assert M.verify_count_columns(ds, built_marts) == 181 * 3 + M.COUNT_SAMPLE_SIZE * 3
    marts = {k: v.copy() for k, v in built_marts.items()}
    frame = marts[name]
    target = frame.index[(frame["date"] == "2026-03-20") & ((frame["category"] == "Dresses")
                                                             if name == "category_day" else True)][0]
    frame.loc[target, column] += 1
    with pytest.raises(M.MartReconciliationError, match=f"{name} 2026-03-20"):
        M.verify_count_columns(ds, marts)


# ---------- resources ----------

def test_the_command_line_limits_native_threads():
    import os
    import subprocess
    import sys
    from core.paths import PROJECT_ROOT
    code = ("import os, analytics.marts; print(','.join(os.environ[v] for v in ('OPENBLAS_NUM_THREADS', "
            "'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')))")
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    out = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, env=env, capture_output=True, text=True,
                         timeout=120)
    assert out.stdout.strip() == "1,1,1,1", out.stderr[-500:]
    env["OMP_NUM_THREADS"] = "2"                                      # an explicit setting is kept
    out = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, env=env, capture_output=True, text=True,
                         timeout=120)
    assert out.stdout.strip() == "1,2,1,1", out.stderr[-500:]


def test_pyarrow_pools_are_limited_to_one_thread():
    pyarrow = pytest.importorskip("pyarrow")
    before = (pyarrow.cpu_count(), pyarrow.io_thread_count())
    try:
        M.limit_native_threads()
        assert (pyarrow.cpu_count(), pyarrow.io_thread_count()) == (1, 1)
    finally:
        pyarrow.set_cpu_count(before[0])
        pyarrow.set_io_thread_count(before[1])


def test_release_memory_works_with_and_without_pyarrow(monkeypatch):
    import sys
    M.release_memory()                                   # pyarrow loaded or not: no error
    released = []

    class Pool:
        def release_unused(self):
            released.append(True)

    class FakeArrow:
        @staticmethod
        def default_memory_pool():
            return Pool()
    monkeypatch.setitem(sys.modules, "pyarrow", FakeArrow)
    M.release_memory()
    assert released == [True]


def test_progress_is_reported_on_stderr(built, quick, capsys):
    data_dir, _ = built
    assert _build(data_dir, "--overwrite") == 0
    err = capsys.readouterr().err
    assert "[marts] data loaded and verified" in err and "[marts] reconciled" in err


# ---------- reconciliation ----------

def test_reconciliation_identities_hold(built):
    data_dir, folder = built
    business, category, product = (_read(folder, n) for n in M.MART_NAMES)
    for column in M.ADDITIVE_CATEGORY:
        summed = category.groupby("date")[column].sum().round(2)
        assert (summed.to_numpy() == business.set_index("date")[column].round(2).to_numpy()).all(), column
    for column in M.ADDITIVE_PRODUCT:
        summed = product.groupby(["date", "category"])[column].sum().round(2)
        expected = category.set_index(["date", "category"])[column].round(2)
        assert (summed.reindex(expected.index).fillna(0) == expected).all(), column


@pytest.mark.parametrize("name, row, column, message", [
    ("category_day", 70, "units", "category_day vs business_day"),
    ("product_day", 100, "net_sales", "product_day vs category_day"),
])
def test_each_reconciliation_catches_a_wrong_value(prebuilt, name, row, column, message):
    ds = load_dataset(B, prebuilt[0], FMT)
    marts = {k: v.copy() for k, v in prebuilt[1].items()}
    marts[name].loc[marts[name].index[row], column] += 1
    with pytest.raises(M.MartReconciliationError, match=message.split()[0]):
        M.reconcile(ds, marts)


def test_the_comparison_rules_for_money_and_counts():
    assert M._compare(100.0, [33.33, 33.33, 33.33], "net_sales", "x") == Decimal("0.01")   # core's rounding
    with pytest.raises(M.MartReconciliationError, match="window total"):
        M._compare(100.0, [33.33, 33.33, 33.30], "net_sales", "window total")
    with pytest.raises(M.MartReconciliationError):
        M._compare(10, [5, 4], "units", "x")


def test_a_product_day_sample_mismatch_is_caught(prebuilt):
    ds = load_dataset(B, prebuilt[0], FMT)
    marts = {k: v.copy() for k, v in prebuilt[1].items()}
    product = marts["product_day"]
    day_text, product_id = M._sample_keys(product, M.SAMPLE_SIZE)[0]
    mask = (product["date"] == day_text) & (product["product_id"] == product_id)
    product.loc[mask, "orders"] += 1                        # orders are not summed, so only the sample can see it
    with pytest.raises(M.MartReconciliationError, match="direct KPI call"):
        M.reconcile(ds, marts)


def test_a_mart_that_does_not_reconcile_is_not_published(tiny_dir, prebuilt, monkeypatch, capsys):
    frames = {k: v.copy() for k, v in prebuilt[1].items()}
    frames["product_day"].loc[frames["product_day"].index[100], "net_sales"] += 1.0
    monkeypatch.setattr(M, "build_marts", lambda ds, *a: frames)
    assert _build(tiny_dir) == 1
    assert "product_day" in capsys.readouterr().err
    assert not M.marts_dir(B, tiny_dir).exists()
    assert list(M.analytics_root(B, tiny_dir).iterdir()) == []            # the staging folder was removed


# ---------- determinism ----------

def test_a_full_rebuild_from_the_same_inputs_is_byte_identical(built, tmp_path):
    data_dir, folder = built
    first = _hashes(folder)
    other = write_dataset(tmp_path / "other" / "data", tiny_tables())
    assert _build(other) == 0                                 # a complete, independent build
    assert _hashes(M.marts_dir(B, other)) == first


def test_overwrite_writes_identical_bytes(built, quick):
    data_dir, folder = built
    first = {k: v for k, v in _hashes(folder).items() if k != "manifest.json"}
    assert _build(data_dir, "--overwrite") == 0
    assert {k: v for k, v in _hashes(folder).items() if k != "manifest.json"} == first


# ---------- refusals ----------

def test_existing_marts_need_overwrite(built, quick, capsys):
    data_dir, folder = built
    before = _hashes(folder)
    assert _build(data_dir) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert _hashes(folder) == before


@pytest.mark.parametrize("change", [{"gate": "FAIL"}, {"contract_version": "1.1.0"}])
def test_untrusted_data_is_refused(tmp_path, change):
    data_dir = write_dataset(tmp_path / "data", tiny_tables(), **change)
    assert _build(data_dir) == 1
    assert not M.analytics_root(B, data_dir).exists()


def test_inputs_changed_during_the_build_publish_nothing(built, quick, monkeypatch, capsys):
    data_dir, folder = built
    before = _hashes(folder)

    def tamper(ds, marts, *args):
        path = data_dir / "processed" / B / f"sales{FMT.suffix}"
        path.write_bytes(path.read_bytes() + b"\0")
        return {"stub": True}
    monkeypatch.setattr(M, "reconcile", tamper)
    assert _build(data_dir, "--overwrite") == 1
    assert "changed since it was loaded" in capsys.readouterr().err
    assert _hashes(folder) == before
    assert [p.name for p in M.analytics_root(B, data_dir).iterdir()] == ["marts"]


def test_an_interrupted_run_is_found_and_nothing_is_changed(built, quick, capsys):
    data_dir, folder = built
    leftover = M.analytics_root(B, data_dir) / ".marts.staging-abc123"
    leftover.mkdir()
    before = _hashes(folder)
    assert _build(data_dir, "--overwrite") == 1
    assert "interrupted" in capsys.readouterr().err
    assert _hashes(folder) == before and leftover.is_dir()


def test_a_failed_replace_restores_the_previous_marts(built, quick, monkeypatch):
    data_dir, folder = built
    before = _hashes(folder)
    real_move = O._move
    moves = []

    def failing(source, target):
        moves.append((source, target))
        if len(moves) == 2:                                   # after the old marts were moved to the backup
            raise OSError("disk full (simulated)")
        return real_move(source, target)
    monkeypatch.setattr(O, "_move", failing)
    assert _build(data_dir, "--overwrite") == 1
    assert _hashes(folder) == before
    assert [p.name for p in M.analytics_root(B, data_dir).iterdir()] == ["marts"]


def test_marts_are_written_only_to_their_folder(tiny_dir, tmp_path):
    with pytest.raises(O.UnsafeOutputPath):
        M.MartStagedOutputs(B, tiny_dir, targets=(tmp_path / "elsewhere",))
    with pytest.raises(O.UnsafeOutputPath):
        M.MartStagedOutputs(B, tiny_dir, targets=(tiny_dir / "processed" / B,))
    staged = M.MartStagedOutputs(B, tiny_dir)
    assert staged.targets == (M.marts_dir(B, tiny_dir).resolve(),)
    with pytest.raises(AttributeError):
        staged.processed


def test_no_output_path_option(tiny_dir):
    with pytest.raises(SystemExit) as exit_info:
        _build(tiny_dir, "--output", "x")
    assert exit_info.value.code == 2
    with pytest.raises(SystemExit):
        _build(tiny_dir, "--overwrite", "--check")


# ---------- --check ----------

def test_check_reports_current_stale_and_missing(built, tmp_path, capsysbinary):
    empty = write_dataset(tmp_path / "empty" / "data", tiny_tables())
    assert _build(empty, "--check") == 1
    assert json.loads(capsysbinary.readouterr().out)["status"] == "missing"
    tiny_dir = built[0]
    assert _build(tiny_dir, "--check") == 0
    assert json.loads(capsysbinary.readouterr().out)["status"] == "current"
    folder = M.marts_dir(B, tiny_dir)
    path = folder / f"category_day{FMT.suffix}"
    original = path.read_bytes()
    path.write_bytes(original + b"\0")
    assert _build(tiny_dir, "--check") == 1
    assert "category_day" in json.loads(capsysbinary.readouterr().out)["reasons"][0]
    path.write_bytes(original)
    tables = tiny_tables()
    tables["sales"].append(sale("S0000006", "O0000005", "2026-06-01", "P0003", 1, 2000.0))
    shutil.rmtree(tiny_dir / "processed")
    write_dataset(tiny_dir, tables)                            # re-validated data with new content
    assert _build(tiny_dir, "--check") == 1
    report = json.loads(capsysbinary.readouterr().out)
    assert report["status"] == "stale" and "fingerprint" in report["reasons"][0]


# ---------- Parquet ----------

def _to_parquet(source, target):
    """The hand-made dataset in Parquet: same tables, matching validation fingerprints (test helper)."""
    pytest.importorskip("pyarrow")
    pq = L.ParquetTableFormat()
    summary_path = source / "quality_reports" / B / "validation" / "validation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    hashes = {}
    for key in summary["inputs_sha256"]:
        if key == "cleaning_log":
            old = source / "quality_reports" / B / "cleaning" / f"cleaning_log{FMT.suffix}"
            columns = L.LOG_COLUMNS
        else:
            kind, name = key.split("/")
            folder = source / "processed" / B / ("quarantine" if kind == "quarantine" else "")
            old = folder / f"{name}{FMT.suffix}"
            columns = (L.processed_columns(CONTRACT.table(name)) if kind == "processed"
                       else L.quarantine_columns([s.name for s in CONTRACT.table(name).all_columns]))
        new = target / old.relative_to(source).with_suffix(".parquet")
        writer = L.TableWriter(new, pq, columns)
        writer.append(FMT.read(old, columns))
        writer.close()
        hashes[key] = file_sha256(new)
    summary["inputs_sha256"] = hashes
    new_summary = target / summary_path.relative_to(source)
    new_summary.parent.mkdir(parents=True, exist_ok=True)
    new_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return target


def test_parquet_marts_are_byte_identical_and_readable(tiny_dir, prebuilt, tmp_path, monkeypatch):
    data_dir = _to_parquet(tiny_dir, tmp_path / "parquet" / "data")
    assert _build(data_dir, table_format=None) == 0             # a complete build in Parquet
    folder = M.marts_dir(B, data_dir)
    first = _hashes(folder)
    assert sorted(first) == ["business_day.parquet", "category_day.parquet", "manifest.json",
                             "product_day.parquet"]
    real_reconcile = M.reconcile
    monkeypatch.setattr(M, "build_marts", lambda ds, *a: {k: v.copy() for k, v in prebuilt[1].items()})
    assert _build(data_dir, "--overwrite", table_format=None) == 0          # same frames: same bytes
    assert _hashes(folder) == first
    monkeypatch.setattr(M, "reconcile", real_reconcile)
    frame = pd.read_parquet(folder / "business_day.parquet")              # tests may read the marts
    assert list(frame.columns) == list(M.SCHEMAS["business_day"]) and len(frame) == 181
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["environment"]["table_format"] == ".parquet" and "pyarrow" in manifest["environment"]
    assert _build(data_dir, "--check", table_format=None) == 0


# ---------- full size (slow) ----------

@pytest.mark.slow
def test_full_size_business_and_category_day():
    """Real validated data, in memory only: business- and category-day reconcile with each other, with the window
    totals, and with direct KPI calls; their build stays inside a memory budget. Nothing is written."""
    import tracemalloc

    from tests.analytics.test_revenue import _real_dataset
    ds = _real_dataset()
    tracemalloc.start()
    try:
        counts = M.count_columns(ds)
        business = L.conform(M.build_business_day(ds, counts), M.SCHEMAS["business_day"])
        category = L.conform(M.build_category_day(ds, counts), M.SCHEMAS["category_day"])
        checks = M.verify_count_columns(ds, {"business_day": business, "category_day": category})
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(f"\nbusiness and category marts: {checks} count checks, peak traced memory {peak / 2**20:.0f} MiB")
    assert peak < 300 * 2**20, peak                    # memory budget for the build on top of the loaded data
    assert len(business) == 181 and len(category) == 181 * len(ds.vocabularies["category"])
    indexed = business.set_index(business["date"].dt.date)
    for day, group in category.groupby(category["date"].dt.date):
        for column in M.ADDITIVE_CATEGORY:
            M._compare(indexed.loc[day, column], group[column].tolist(), column, f"category vs business {day}")
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    for column in ("net_sales", "refunds", "net_realised_revenue", "units", "returned_units"):
        M._compare(compute(ds, column, window).value, business[column].tolist(), column, "window total")
    for day_text in ("2026-01-01", "2026-03-15", "2026-06-30"):
        day = P.day(day_text, ds.window)
        row = indexed.loc[day.start]
        for column in CORE_KPIS + M.BUSINESS_EXTRA:
            expected = compute(ds, column, day).value
            assert (pd.isna(row[column]) and expected is None) or row[column] == expected, (day_text, column)
