"""Test-only safeguard: no test may read the evaluation answer key by accident.

For the whole pytest session, a Python audit hook watches every file opened. Opening a
file for reading inside a folder named ``ground_truth`` (where the answer key lives:
data/ground_truth/<business>/ground_truth.json, also in temporary test data folders)
fails at once with GroundTruthAccessError, and the test fails even if the code under test
swallows that error.

The one permitted path is the dedicated evaluation reader,
``evaluation.answer_key.load_answer_key``: a read is allowed only while that exact function
(from that exact file) is on the call stack. Everything else is refused, including test code.

What is NOT treated as a read: writing (the generator writes the answer key), checking
whether a path exists, and listing a folder. Directories are never treated as files.

Scope: this file is loaded only by pytest. The production pipeline installs no audit hook;
audit hooks cannot be removed, so this one lives exactly as long as the test process.
"""

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

import evaluation.answer_key as _answer_key

ANSWER_KEY_FOLDER = "ground" + "_truth"
PERMITTED_FILE = os.path.normcase(os.path.abspath(_answer_key.__file__))
PERMITTED_FUNCTION = "load_answer_key"
_READ_WRITE_MASK = os.O_RDONLY | os.O_WRONLY | os.O_RDWR


class GroundTruthAccessError(RuntimeError):
    """A test (or code it called) tried to read the evaluation answer key."""


def _opens_for_reading(mode, flags) -> bool:
    if isinstance(mode, str):                      # io.open / builtins.open
        return "r" in mode or "+" in mode
    if isinstance(flags, int):                     # os.open
        return (flags & _READ_WRITE_MASK) in (os.O_RDONLY, os.O_RDWR)
    return True                                    # unknown: treat as a read


def _inside_answer_key_folder(text: str) -> bool:
    return ANSWER_KEY_FOLDER in Path(os.path.abspath(text)).parts[:-1]


def _permitted_caller() -> bool:
    frame = sys._getframe(2)
    while frame is not None:
        code = frame.f_code
        if code.co_name == PERMITTED_FUNCTION and os.path.normcase(os.path.abspath(code.co_filename)) == PERMITTED_FILE:
            return True
        frame = frame.f_back
    return False


class AnswerKeyGuard:
    def __init__(self):
        self.violations: list[str] = []
        self.reported = 0

    def __call__(self, event, args):
        if event != "open" or not args:
            return
        path = args[0]
        if path is None or isinstance(path, int):  # an already-open file descriptor
            return
        try:
            text = os.fsdecode(path)
        except TypeError:
            return
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else None
        if not _inside_answer_key_folder(text) or not _opens_for_reading(mode, flags) or os.path.isdir(text):
            return
        if _permitted_caller():
            return
        self.violations.append(text)
        raise GroundTruthAccessError(
            f"Read of the evaluation answer key refused: {text}. Only evaluation.answer_key.load_answer_key "
            "may read it (test-only safeguard in tests/conftest.py).")

    @contextmanager
    def expected(self):
        """For the guard's own tests: collect deliberate violations instead of failing the test."""
        saved, self.violations = self.violations, []
        captured = self.violations
        try:
            yield captured
        finally:
            self.violations = saved


GUARD = AnswerKeyGuard()
if not getattr(sys, "_bizoracle_answer_key_guard", False):     # install once per test process
    sys.addaudithook(GUARD)
    sys._bizoracle_answer_key_guard = True


def report(new: list[str]) -> None:
    """Fail the current test for reads that happened during it (even if the error was caught)."""
    if new:
        pytest.fail("The test read the evaluation answer key outside evaluation.answer_key.load_answer_key: "
                    + ", ".join(new), pytrace=False)


GUARD.error = GroundTruthAccessError
GUARD.report = staticmethod(report)


@pytest.fixture
def answer_key_guard():
    """The installed guard (for the guard's own tests)."""
    return GUARD


@pytest.fixture(autouse=True)
def _answer_key_never_read():
    start = len(GUARD.violations)
    yield
    new = GUARD.violations[start:]
    GUARD.reported += len(new)
    report(new)


def pytest_sessionfinish(session, exitstatus):
    """Reads outside any test (e.g. while collecting) fail the whole run."""
    unreported = GUARD.violations[GUARD.reported:]
    if unreported:
        sys.stderr.write("\nAnswer key read outside a test: " + ", ".join(unreported) + "\n")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
