"""The test-only answer-key guard (tests/conftest.py) refuses every read of the evaluation answer key
except through evaluation.answer_key.load_answer_key.

All files here are placeholders written by these tests; the real answer key is never touched.
"""

import json
import os
import shutil

import pandas as pd
import pytest

from evaluation.answer_key import load_answer_key
from pipeline.generate.ground_truth import ground_truth_path

B = "fashion_retail"
FOLDER = "ground" + "_truth"


@pytest.fixture
def placeholder(tmp_path):
    """A placeholder at the answer key's location (writing is allowed)."""
    path = ground_truth_path(B, tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"placeholder": True}), encoding="utf-8")
    (path.parent / "other.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    return path


READS = {
    "open text": lambda p: open(p, encoding="utf-8").close(),
    "open binary": lambda p: open(p, "rb").close(),
    "open read-write": lambda p: open(p, "r+", encoding="utf-8").close(),
    "open append-read": lambda p: open(p, "a+", encoding="utf-8").close(),
    "Path.read_text": lambda p: p.read_text(encoding="utf-8"),
    "Path.read_bytes": lambda p: p.read_bytes(),
    "json.load": lambda p: json.load(p.open(encoding="utf-8")),
    "pandas.read_json": lambda p: pd.read_json(p, typ="series"),
    "pandas.read_csv": lambda p: pd.read_csv(p.parent / "other.csv"),
    "os.open read-only": lambda p: os.close(os.open(p, os.O_RDONLY)),
    "os.open read-write": lambda p: os.close(os.open(p, os.O_RDWR)),
    "shutil.copyfile": lambda p: shutil.copyfile(p, p.parent.parent.parent / "copy.json"),
}


@pytest.mark.parametrize("how", READS)
def test_every_kind_of_read_is_refused(placeholder, answer_key_guard, how):
    with answer_key_guard.expected() as caught:
        with pytest.raises(answer_key_guard.error, match="answer key refused"):
            READS[how](placeholder)
    assert len(caught) == 1 and FOLDER in caught[0]


def test_relative_paths_are_refused(placeholder, answer_key_guard, monkeypatch):
    monkeypatch.chdir(placeholder.parent.parent.parent)                  # the data folder
    with answer_key_guard.expected() as caught:
        with pytest.raises(answer_key_guard.error):
            open(os.path.join(FOLDER, B, placeholder.name), "rb")
    assert caught


def test_ordinary_pipeline_code_cannot_read_it(placeholder, answer_key_guard):
    from pipeline.ingestion.raw_reader import file_sha256, read_raw_file
    for read in (lambda: read_raw_file(placeholder.parent / "other.csv"), lambda: file_sha256(placeholder)):
        with answer_key_guard.expected() as caught:
            with pytest.raises(answer_key_guard.error):
                read()
        assert caught


def test_a_caught_error_still_fails_the_test(placeholder, answer_key_guard):
    """Code that swallows the error does not hide the read: the test is failed afterwards."""
    with answer_key_guard.expected() as caught:
        try:
            placeholder.read_bytes()
        except Exception:                      # e.g. code under test with a broad except
            pass
    assert len(caught) == 1
    with pytest.raises(pytest.fail.Exception, match="read the evaluation answer key"):
        answer_key_guard.report(caught)


def test_the_evaluation_reader_is_permitted(placeholder, answer_key_guard):
    with answer_key_guard.expected() as caught:
        assert load_answer_key(B, placeholder.parent.parent.parent) == {"placeholder": True}
    assert caught == []


def test_a_function_with_the_same_name_elsewhere_is_not_permitted(placeholder, answer_key_guard):
    def load_answer_key(path):                 # same name, different file: not the evaluation reader
        return path.read_text(encoding="utf-8")

    with answer_key_guard.expected() as caught:
        with pytest.raises(answer_key_guard.error):
            load_answer_key(placeholder)
    assert caught


def test_writing_checking_and_listing_are_allowed(tmp_path, answer_key_guard):
    path = ground_truth_path(B, tmp_path)
    with answer_key_guard.expected() as caught:
        path.parent.mkdir(parents=True)
        path.write_text("{}", encoding="utf-8")                          # the generator writes it
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{}")
        os.close(os.open(path, os.O_WRONLY | os.O_TRUNC))
        assert path.exists() and path.is_file()
        assert [p.name for p in path.parent.iterdir()] == [path.name]
        shutil.rmtree(path.parent)                                       # cleaning up temp folders
    assert caught == []


def test_files_merely_named_like_it_are_not_refused(tmp_path, answer_key_guard):
    other = tmp_path / "raw" / (FOLDER + ".json")                        # not inside a ground_truth folder
    other.parent.mkdir()
    other.write_text("{}", encoding="utf-8")
    with answer_key_guard.expected() as caught:
        assert other.read_text(encoding="utf-8") == "{}"
    assert caught == []


def test_detection_runs_beside_an_answer_key_without_reading_it(placeholder, answer_key_guard):
    """Detection on a data folder that has an answer key: no read happens (in this process)."""
    import copy
    from pipeline.quality.detect import detect_business
    from pipeline.quality.findings import PickleFormat
    from tests.quality.test_detect_table import TINY, write_dataset
    data_dir = write_dataset(placeholder.parent.parent.parent, copy.deepcopy(TINY))
    with answer_key_guard.expected() as caught:
        detect_business(B, data_dir, part_format=PickleFormat())
    assert caught == []
