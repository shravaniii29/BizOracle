"""Safe writing of pipeline outputs.

1. Path validation (allow-list). The pipeline may write only inside
   data/processed/<business_id>/ and data/quality_reports/<business_id>/.
   Every other location, including data/raw/, the evaluation answer-key folder
   and data/ itself, is refused. Paths are fully resolved first, so ".." and
   links cannot escape.

2. Staged replacement with rollback (StagedOutputs). By default both output
   folders are replaced together; ``targets`` can limit a run to specific
   folders inside them (detection replaces only quality_reports/<business>/
   detection/, leaving processed data and other reports untouched). New
   outputs are written to temporary sibling folders. Only when everything has been written and
   checked are the previous outputs renamed to backups and the new folders
   moved into place. If any move fails (on Windows, a file open in Excel or
   locked by OneDrive is a common cause), the backups are moved back, so the
   previous outputs are never lost. Backups are deleted only after every
   folder has been replaced successfully. If a backup from an interrupted run
   is found, the run stops and says where it is, rather than guessing.

3. Windows. A folder rename fails while any file inside it is open, and OneDrive or an
   antivirus scanner can hold a file briefly. Each rename is therefore retried a few times
   on PermissionError (5 attempts, about 1.2 seconds in total) before the rollback above takes over.
   Clean-up problems after a successful replacement (an old backup that cannot be deleted)
   or after a failed run (a staging folder that cannot be deleted) never hide the real
   result: they are reported as warnings naming the folder, which the next run will also
   report before changing anything.

All text outputs use UTF-8 and "\\n" line endings on every operating system.
"""

import json
import os
import shutil
import time
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from core.paths import DATA_DIR, processed_dir, quality_reports_dir

STAGING_TAG = ".staging-"
BACKUP_TAG = ".backup-"
RENAME_ATTEMPTS = 5
RENAME_PAUSE_SECONDS = 0.3


class CleanupWarning(UserWarning):
    """A temporary folder could not be deleted. The outputs themselves are correct."""


class UnsafeOutputPath(ValueError):
    """The pipeline tried to write outside its permitted output folders."""


class InterruptedRunFound(RuntimeError):
    """A backup or staging folder from an earlier, interrupted run exists."""


class OutputReplaceError(RuntimeError):
    """Replacing outputs failed. The previous outputs were restored if possible."""


def output_roots(business_id: str, data_dir: Path = DATA_DIR) -> tuple[Path, Path]:
    """The only two folders the pipeline may write into, for one business.

    Only data_dir itself is resolved. The output folders are deliberately NOT resolved:
    if one of them were a link to somewhere else (for example to data/raw), a target
    path inside it would resolve outside the permitted folder and be refused.
    """
    base = Path(data_dir).resolve()
    return processed_dir(business_id, base), quality_reports_dir(business_id, base)


def validate_output_path(path: Path, business_id: str, data_dir: Path = DATA_DIR) -> Path:
    """Return the resolved path if it is inside a permitted output folder, else raise."""
    resolved = Path(path).resolve()
    for root in output_roots(business_id, data_dir):
        sibling_prefixes = (f".{root.name}{STAGING_TAG}", f".{root.name}{BACKUP_TAG}")
        if resolved == root or root in resolved.parents:
            return resolved
        # Staging/backup siblings created by StagedOutputs for this root.
        for parent in (resolved, *resolved.parents):
            if parent.parent == root.parent and parent.name.startswith(sibling_prefixes):
                return resolved
    raise UnsafeOutputPath(
        f"Refusing to write to {resolved}: the data quality pipeline may only write inside "
        f"{' or '.join(str(r) for r in output_roots(business_id, data_dir))}"
    )


def write_parquet(df: pd.DataFrame, path: Path, business_id: str, data_dir: Path = DATA_DIR) -> Path:
    path = validate_output_path(path, business_id, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    return path


def write_csv(df: pd.DataFrame, path: Path, business_id: str, data_dir: Path = DATA_DIR) -> Path:
    path = validate_output_path(path, business_id, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")
    return path


def write_json(obj, path: Path, business_id: str, data_dir: Path = DATA_DIR) -> Path:
    path = validate_output_path(path, business_id, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return path


def _rename(source: Path, target: Path) -> None:
    os.replace(source, target)


def _move(source: Path, target: Path) -> None:
    """Rename a folder, retrying briefly when Windows reports it as in use.
    Separate function so tests can simulate failures."""
    for attempt in range(1, RENAME_ATTEMPTS + 1):
        try:
            _rename(source, target)
            return
        except PermissionError:
            if attempt == RENAME_ATTEMPTS:
                raise
            time.sleep(RENAME_PAUSE_SECONDS)


def _remove_tree(folder: Path, what: str) -> bool:
    """Delete a folder we own; on failure warn (naming the folder) instead of raising."""
    try:
        shutil.rmtree(folder)
        return True
    except FileNotFoundError:
        return True
    except OSError as error:
        warnings.warn(f"Could not delete {what} {folder}: {error}. Delete it by hand; the next run will stop "
                      "and point to it until it is gone.", CleanupWarning, stacklevel=3)
        return False


def _sibling(root: Path, tag: str, run_id: str) -> Path:
    return root.parent / f".{root.name}{tag}{run_id}"


def _is_run_folder(path: Path) -> bool:
    return path.name.startswith(".") and (STAGING_TAG in path.name or BACKUP_TAG in path.name)


def leftover_folders(business_id: str, data_dir: Path = DATA_DIR) -> list[Path]:
    """Staging/backup folders of interrupted runs: next to the output roots or directly inside them."""
    found = set()
    for root in output_roots(business_id, data_dir):
        for folder in (root.parent, root):
            if folder.is_dir():
                prefix = f".{root.name}" if folder == root.parent else "."
                found.update(p for p in folder.iterdir()
                             if p.is_dir() and p.name.startswith(prefix) and _is_run_folder(p))
    return sorted(found)


@dataclass
class StagedOutputs:
    """Write all outputs to staging folders, then replace the real folders together.

    Usage:
        with StagedOutputs("fashion_retail", data_dir, overwrite=True) as staged:
            write_parquet(df, staged.processed / "sales.parquet", "fashion_retail", data_dir)
            ...
            staged.commit()          # nothing is replaced unless commit() succeeds
    """

    business_id: str
    data_dir: Path = DATA_DIR
    overwrite: bool = False
    run_id: str = ""
    targets: tuple = ()          # folders to replace; default: both output roots

    def __post_init__(self):
        self.run_id = self.run_id or uuid.uuid4().hex[:12]
        roots = output_roots(self.business_id, self.data_dir)
        if not self.targets:
            self.targets = roots
        resolved = []
        for target in self.targets:
            target = validate_output_path(target, self.business_id, self.data_dir)
            if _is_run_folder(target):
                raise UnsafeOutputPath(f"{target} looks like a staging or backup folder")
            resolved.append(target)
        if len(set(resolved)) != len(resolved) or any(
                a != b and a in b.parents for a in resolved for b in resolved):
            raise ValueError("Output targets must be distinct and must not contain each other")
        self.targets = tuple(resolved)
        self.staging = tuple(_sibling(t, STAGING_TAG, self.run_id) for t in self.targets)
        self.committed = False

    def staged(self, target: Path) -> Path:
        """The staging folder to write into for one of the targets."""
        target = Path(target).resolve() if Path(target).is_absolute() else Path(target)
        for real, staging in zip(self.targets, self.staging):
            if real == target or real.resolve() == target:
                return staging
        raise KeyError(f"{target} is not a target of this run")

    @property
    def processed(self) -> Path:
        return self.staged(output_roots(self.business_id, self.data_dir)[0])

    @property
    def reports(self) -> Path:
        return self.staged(output_roots(self.business_id, self.data_dir)[1])

    def __enter__(self) -> "StagedOutputs":
        leftovers = leftover_folders(self.business_id, self.data_dir)
        if leftovers:
            raise InterruptedRunFound(
                "Folders from an earlier, interrupted run were found. Nothing was changed. "
                "Check them (a backup folder holds the previous outputs) and remove or restore them "
                f"by hand before running again: {[str(p) for p in leftovers]}"
            )
        existing = [str(t) for t in self.targets if t.exists() and any(t.iterdir())]
        if existing and not self.overwrite:
            raise FileExistsError(f"Outputs already exist: {existing}. Use --overwrite to replace them.")
        created: list[Path] = []
        try:
            for folder in self.staging:
                validate_output_path(folder, self.business_id, self.data_dir)
                folder.mkdir(parents=True, exist_ok=False)
                created.append(folder)
        except BaseException:
            # Remove only the staging folders this run created, so a partial failure
            # does not look like an interrupted run next time.
            for folder in created:
                shutil.rmtree(folder, ignore_errors=True)
            raise
        return self

    def commit(self) -> None:
        """Replace the real output folders with the staged ones, with rollback on failure."""
        backups = [_sibling(t, BACKUP_TAG, self.run_id) for t in self.targets]
        moved_to_backup: list[tuple[Path, Path]] = []
        placed: list[tuple[Path, Path]] = []
        try:
            for target, staged, backup in zip(self.targets, self.staging, backups):
                if target.exists():
                    _move(target, backup)
                    moved_to_backup.append((target, backup))
                _move(staged, target)
                placed.append((target, staged))
        except OSError as error:
            problems = self._rollback(placed, moved_to_backup)
            if problems:
                raise OutputReplaceError(
                    f"Replacing outputs failed ({error}) and the automatic rollback was incomplete: "
                    f"{problems}. Your previous outputs are in the backup folders listed; "
                    "restore them by renaming before running again."
                ) from error
            raise OutputReplaceError(
                f"Replacing outputs failed ({error}). The previous outputs were restored unchanged. "
                "If a file is open (for example in Excel) or being synced, close it and try again."
            ) from error
        self.committed = True
        # The new outputs are in place. A backup that cannot be deleted (e.g. a file in it is open)
        # must not turn this success into an error.
        for _, backup in moved_to_backup:
            _remove_tree(backup, "the backup of the previous outputs (the new outputs are in place)")

    def _rollback(self, placed, moved_to_backup) -> list[str]:
        problems = []
        for target, staged in reversed(placed):
            try:
                _move(target, staged)
            except OSError as error:
                problems.append(f"could not move new {target} aside: {error}")
        for target, backup in reversed(moved_to_backup):
            try:
                if not target.exists():
                    _move(backup, target)
            except OSError as error:
                problems.append(f"could not restore {target} from {backup}: {error}")
        return problems

    def __exit__(self, exc_type, exc, tb) -> bool:
        # Staging folders are ours and contain only this run's unpublished outputs.
        for folder in self.staging:
            if folder.exists():
                _remove_tree(folder, "the temporary folder of this run")
        return False
