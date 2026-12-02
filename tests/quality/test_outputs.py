"""Output safety: permitted paths only, Parquet types preserved, staged replacement with rollback."""

import json
from pathlib import Path

import pandas as pd
import pytest

from pipeline.quality import outputs
from pipeline.quality.outputs import (
    InterruptedRunFound,
    OutputReplaceError,
    StagedOutputs,
    UnsafeOutputPath,
    validate_output_path,
    write_csv,
    write_json,
    write_parquet,
)

B = "fashion_retail"


@pytest.fixture
def data_dir(tmp_path):
    for folder in ("raw/fashion_retail", "ground_truth/fashion_retail", "processed", "samples/fashion_retail"):
        (tmp_path / "data" / folder).mkdir(parents=True)
    return tmp_path / "data"


# ---------- Path validation ----------

@pytest.mark.parametrize("relative", [
    "raw/fashion_retail/sales.csv",
    "ground_truth/fashion_retail/ground_truth.json",
    "ground_truth/x.json",
    "samples/fashion_retail/sales_sample.csv",
    "sales.parquet",                                            # data/ itself
    "processed/sales.parquet",                                  # processed/ but not the business folder
    "processed/cafe/sales.parquet",                             # another business
    "processed/fashion_retail/../../raw/fashion_retail/x.csv",  # escape with ..
    "quality_reports/fashion_retail/../../ground_truth/fashion_retail/a.json",
])
def test_writes_outside_permitted_folders_are_refused(data_dir, relative):
    with pytest.raises(UnsafeOutputPath):
        validate_output_path(data_dir / relative, B, data_dir)


@pytest.mark.parametrize("relative", [
    "processed/fashion_retail/sales.parquet",
    "processed/fashion_retail/quarantine/sales.csv",
    "quality_reports/fashion_retail/quality_report.json",
])
def test_writes_inside_permitted_folders_are_allowed(data_dir, relative):
    assert validate_output_path(data_dir / relative, B, data_dir) == (data_dir / relative).resolve()


def test_symlink_escape_is_refused(data_dir):
    link = data_dir / "processed" / "fashion_retail"
    try:
        link.symlink_to(data_dir / "raw" / "fashion_retail", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available on this system")
    with pytest.raises(UnsafeOutputPath):
        validate_output_path(link / "sales.parquet", B, data_dir)


def test_writers_refuse_unsafe_paths_and_write_nothing(data_dir):
    target = data_dir / "raw" / "fashion_retail" / "evil.csv"
    with pytest.raises(UnsafeOutputPath):
        write_csv(pd.DataFrame({"a": [1]}), target, B, data_dir)
    with pytest.raises(UnsafeOutputPath):
        write_json({"a": 1}, data_dir / "ground_truth" / "fashion_retail" / "x.json", B, data_dir)
    assert not target.exists()


# ---------- File formats ----------

def test_parquet_keeps_types_and_missing_values(data_dir):
    df = pd.DataFrame({
        "quantity": pd.array([1, None, 3], dtype="Int64"),
        "amount": [10.5, None, 0.0],
        "order_date": pd.to_datetime(["2026-01-05", None, "2026-06-30"]),
        "is_stockout": pd.array([True, None, False], dtype="boolean"),
        "channel": pd.array(["store", None, "online"], dtype="string"),
    })
    path = write_parquet(df, data_dir / "processed" / "fashion_retail" / "t.parquet", B, data_dir)
    back = pd.read_parquet(path)
    assert str(back["quantity"].dtype) == "Int64"
    assert back["quantity"].isna().tolist() == [False, True, False]        # missing stays missing, not 0
    assert back["amount"].isna().tolist() == [False, True, False] and back["amount"].iloc[2] == 0.0
    assert pd.api.types.is_datetime64_any_dtype(back["order_date"])
    assert back["order_date"].iloc[0] == pd.Timestamp("2026-01-05") and pd.isna(back["order_date"].iloc[1])
    assert str(back["is_stockout"].dtype) == "boolean" and pd.isna(back["is_stockout"].iloc[1])
    assert back["channel"].iloc[1] is pd.NA or pd.isna(back["channel"].iloc[1])
    assert back["channel"].iloc[0] == "store"


def test_text_outputs_use_unix_line_endings(data_dir):
    folder = data_dir / "quality_reports" / "fashion_retail"
    write_json({"a": [1, 2]}, folder / "r.json", B, data_dir)
    write_csv(pd.DataFrame({"x": ["₹1", "b"]}), folder / "r.csv", B, data_dir)
    assert b"\r\n" not in (folder / "r.json").read_bytes()
    assert b"\r\n" not in (folder / "r.csv").read_bytes()
    assert json.loads((folder / "r.json").read_text(encoding="utf-8")) == {"a": [1, 2]}
    assert "₹1" in (folder / "r.csv").read_text(encoding="utf-8")


# ---------- Staged replacement ----------

def _publish(data_dir, content: str, overwrite=True, run_id=""):
    with StagedOutputs(B, data_dir, overwrite=overwrite, run_id=run_id) as staged:
        write_csv(pd.DataFrame({"v": [content]}), staged.processed / "sales.csv", B, data_dir)
        write_json({"v": content}, staged.reports / "quality_report.json", B, data_dir)
        staged.commit()


def _read(data_dir):
    processed = pd.read_csv(data_dir / "processed" / "fashion_retail" / "sales.csv")["v"].item()
    report = json.loads((data_dir / "quality_reports" / "fashion_retail" / "quality_report.json").read_text())
    return processed, report["v"]


def _no_leftovers(data_dir):
    return outputs.leftover_folders(B, data_dir) == []


def test_first_publish_and_replacement(data_dir):
    _publish(data_dir, "first")
    assert _read(data_dir) == ("first", "first") and _no_leftovers(data_dir)
    _publish(data_dir, "second")
    assert _read(data_dir) == ("second", "second") and _no_leftovers(data_dir)


def test_existing_outputs_need_overwrite(data_dir):
    _publish(data_dir, "first")
    with pytest.raises(FileExistsError):
        _publish(data_dir, "second", overwrite=False)
    assert _read(data_dir) == ("first", "first") and _no_leftovers(data_dir)


def test_failure_before_commit_changes_nothing(data_dir):
    _publish(data_dir, "first")
    with pytest.raises(RuntimeError, match="boom"):
        with StagedOutputs(B, data_dir, overwrite=True) as staged:
            write_csv(pd.DataFrame({"v": ["partial"]}), staged.processed / "sales.csv", B, data_dir)
            raise RuntimeError("boom")
    assert _read(data_dir) == ("first", "first") and _no_leftovers(data_dir)


@pytest.mark.parametrize("failing_move", [1, 2, 3, 4])
def test_failed_replacement_restores_previous_outputs(data_dir, monkeypatch, failing_move):
    """Moves during commit: 1 processed->backup, 2 staged->processed, 3 reports->backup, 4 staged->reports.
    Whichever one fails (for example a file locked on Windows), the previous outputs survive intact."""
    _publish(data_dir, "first")
    real_move, calls = outputs._move, {"n": 0}

    def flaky_move(source, target):
        calls["n"] += 1
        if calls["n"] == failing_move:
            raise PermissionError("[WinError 32] The process cannot access the file")
        real_move(source, target)

    monkeypatch.setattr(outputs, "_move", flaky_move)
    with pytest.raises(OutputReplaceError, match="restored unchanged"):
        _publish(data_dir, "second")
    monkeypatch.setattr(outputs, "_move", real_move)
    assert _read(data_dir) == ("first", "first")
    assert _no_leftovers(data_dir)


def test_failed_rollback_keeps_backup_and_blocks_next_run(data_dir, monkeypatch):
    _publish(data_dir, "first")
    real_move, calls = outputs._move, {"n": 0}

    def move_then_fail_everything(source, target):
        calls["n"] += 1
        if calls["n"] >= 2:                     # the swap and every rollback attempt fail
            raise PermissionError("locked")
        real_move(source, target)

    monkeypatch.setattr(outputs, "_move", move_then_fail_everything)
    with pytest.raises(OutputReplaceError, match="rollback was incomplete"):
        _publish(data_dir, "second", run_id="r1")
    monkeypatch.setattr(outputs, "_move", real_move)
    backup = data_dir / "processed" / ".fashion_retail.backup-r1"
    assert pd.read_csv(backup / "sales.csv")["v"].item() == "first"          # previous output preserved
    with pytest.raises(InterruptedRunFound):
        _publish(data_dir, "third")


def test_partial_staging_creation_failure_leaves_nothing_behind(data_dir, monkeypatch):
    """If the first staging folder is created but the second cannot be, the first is removed
    so the next run is not mistaken for an interrupted one."""
    real_mkdir = outputs.Path.mkdir

    def failing_mkdir(self, *args, **kwargs):
        if self.name.startswith(".fashion_retail.staging-") and self.parent.name == "quality_reports":
            raise PermissionError("cannot create folder")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(outputs.Path, "mkdir", failing_mkdir)
    with pytest.raises(PermissionError):
        with StagedOutputs(B, data_dir) as staged:
            staged.commit()
    monkeypatch.setattr(outputs.Path, "mkdir", real_mkdir)
    assert _no_leftovers(data_dir)
    _publish(data_dir, "after failure")                       # the next run works normally
    assert _read(data_dir) == ("after failure", "after failure")


def test_staging_writes_are_validated_too(data_dir):
    with StagedOutputs(B, data_dir) as staged:
        with pytest.raises(UnsafeOutputPath):
            write_csv(pd.DataFrame({"v": [1]}), staged.processed / ".." / ".." / "raw" / "x.csv", B, data_dir)
    assert _no_leftovers(data_dir)


# ---------- Replacing a single target folder (Checkpoint 2.2) ----------

def _detection(data_dir):
    return data_dir / "quality_reports" / "fashion_retail" / "detection"


def _publish_detection(data_dir, content, overwrite=True, run_id=""):
    target = _detection(data_dir)
    with StagedOutputs(B, data_dir, overwrite=overwrite, run_id=run_id, targets=(target,)) as staged:
        write_json({"v": content}, staged.staged(target) / "summary.json", B, data_dir)
        staged.commit()


def test_target_folder_replacement_leaves_everything_else(data_dir):
    _publish(data_dir, "first")                                   # processed + reports
    _publish_detection(data_dir, "detection one")
    _publish_detection(data_dir, "detection two")
    assert _read(data_dir) == ("first", "first")                  # untouched
    assert json.loads((_detection(data_dir) / "summary.json").read_text())["v"] == "detection two"
    assert _no_leftovers(data_dir)


def test_target_outside_permitted_folders_is_refused(data_dir):
    with pytest.raises(UnsafeOutputPath):
        StagedOutputs(B, data_dir, targets=(data_dir / "raw" / "fashion_retail" / "detection",))
    with pytest.raises(ValueError):
        StagedOutputs(B, data_dir, targets=(_detection(data_dir), _detection(data_dir) / "inner"))


def test_target_folder_failure_restores_previous(data_dir, monkeypatch):
    _publish_detection(data_dir, "first")
    real_move, calls = outputs._move, {"n": 0}

    def flaky_move(source, target):
        calls["n"] += 1
        if calls["n"] == 2:                                      # moving the new folder into place fails
            raise PermissionError("[WinError 32] locked")
        real_move(source, target)

    monkeypatch.setattr(outputs, "_move", flaky_move)
    with pytest.raises(OutputReplaceError, match="restored unchanged"):
        _publish_detection(data_dir, "second")
    monkeypatch.setattr(outputs, "_move", real_move)
    assert json.loads((_detection(data_dir) / "summary.json").read_text())["v"] == "first"
    assert _no_leftovers(data_dir)


def test_leftover_inside_reports_folder_blocks_runs(data_dir):
    (data_dir / "quality_reports" / "fashion_retail" / ".detection.staging-old").mkdir(parents=True)
    with pytest.raises(InterruptedRunFound):
        _publish_detection(data_dir, "x")
    with pytest.raises(InterruptedRunFound):
        _publish(data_dir, "x")


# ---------- Windows behaviour: transient locks and clean-up problems ----------

def test_transient_lock_is_retried(data_dir, monkeypatch):
    _publish(data_dir, "first")
    real_rename, calls = outputs._rename, {"n": 0}

    def locked_twice(source, target):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError("[WinError 5] Access is denied (briefly held by a sync client)")
        real_rename(source, target)

    monkeypatch.setattr(outputs, "RENAME_PAUSE_SECONDS", 0)
    monkeypatch.setattr(outputs, "_rename", locked_twice)
    _publish(data_dir, "second")
    assert _read(data_dir) == ("second", "second") and _no_leftovers(data_dir)


def test_persistent_lock_gives_up_and_restores_previous(data_dir, monkeypatch):
    _publish(data_dir, "first")
    real_rename = outputs._rename

    def reports_locked(source, target):
        if outputs.STAGING_TAG in source.name and source.parent.name == "quality_reports":
            raise PermissionError("[WinError 32] The process cannot access the file")
        real_rename(source, target)

    monkeypatch.setattr(outputs, "RENAME_PAUSE_SECONDS", 0)
    monkeypatch.setattr(outputs, "_rename", reports_locked)
    with pytest.raises(OutputReplaceError, match="restored unchanged"):
        _publish(data_dir, "second")
    monkeypatch.setattr(outputs, "_rename", real_rename)
    assert _read(data_dir) == ("first", "first") and _no_leftovers(data_dir)


def test_undeletable_backup_after_success_only_warns(data_dir, monkeypatch):
    _publish(data_dir, "first")
    real_rmtree = outputs.shutil.rmtree

    def backup_locked(path, *args, **kwargs):
        if outputs.BACKUP_TAG in Path(path).name:
            raise PermissionError("[WinError 32] file open in Excel")
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(outputs.shutil, "rmtree", backup_locked)
    with pytest.warns(outputs.CleanupWarning, match="new outputs are in place"):
        _publish(data_dir, "second")
    monkeypatch.setattr(outputs.shutil, "rmtree", real_rmtree)
    assert _read(data_dir) == ("second", "second")
    leftovers = outputs.leftover_folders(B, data_dir)
    assert leftovers and all(outputs.BACKUP_TAG in p.name for p in leftovers)    # reported, never hidden
    with pytest.raises(InterruptedRunFound):
        _publish(data_dir, "third")


def test_undeletable_staging_after_failure_warns_and_keeps_the_error(data_dir, monkeypatch):
    _publish(data_dir, "first")
    real_rmtree = outputs.shutil.rmtree

    def staging_locked(path, *args, **kwargs):
        if outputs.STAGING_TAG in Path(path).name:
            raise PermissionError("[WinError 32] file still open")
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(outputs.shutil, "rmtree", staging_locked)
    with pytest.warns(outputs.CleanupWarning, match="temporary folder"):
        with pytest.raises(RuntimeError, match="boom"):
            with StagedOutputs(B, data_dir, overwrite=True):
                raise RuntimeError("boom")
    monkeypatch.setattr(outputs.shutil, "rmtree", real_rmtree)
    assert _read(data_dir) == ("first", "first")
