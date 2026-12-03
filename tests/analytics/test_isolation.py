"""Analytics never touches the evaluation answer key, and never reads raw files (test-time safeguard, not runtime
enforcement).

Same method as the Stage 2.2-2.4 isolation tests, with one difference that keeps memory low: the data is prepared
BEFORE the subprocess starts (in this process for the test format, in a separate process for Parquet), so the
subprocess only loads analytics, installs an audit hook and runs the report. The hook records every file opened and
every folder listed. The data folder holds a placeholder at the answer key's location (written here, never read).
The hook exists only in the subprocess; analytics installs no hook.
"""

import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

from core.paths import PROJECT_ROOT

B = "fashion_retail"
ANSWER_KEY_FOLDER = "ground" + "_truth"

SCRIPT = textwrap.dedent("""
    import json, os, sys
    data_dir, mode = sys.argv[1], sys.argv[2]
    import analytics.report as report            # imported before the hook: module files are not the subject
    from pipeline.quality import clean_log as L
    seen = []
    def hook(event, args):
        if event in ("open", "os.listdir", "os.scandir") and args and args[0] is not None:
            try:
                seen.append(os.fspath(args[0]))
            except TypeError:
                pass
    sys.addaudithook(hook)
    if mode == "pickle":
        code = report.main(["--business", "fashion_retail", "--data-dir", data_dir, "--month", "2026-05",
                            "--granularity", "week", "--output", os.path.join(data_dir, "analytics", "r.json")],
                           table_format=L.PickleTableFormat())
        assert code == 0
    elif mode == "probe":                        # deliberately reads the answer key: must be caught
        folder = os.path.join(data_dir, "ground" + "_truth", "fashion_retail")
        for name in os.listdir(folder):
            open(os.path.join(folder, name), "rb").close()
    else:
        code = report.main(["--business", "fashion_retail", "--data-dir", data_dir, "--month", "2026-05",
                            "--granularity", "week", "--output", os.path.join(data_dir, "analytics", "r.json")])
        assert code == 0
    print(json.dumps(seen))
""")


def _with_placeholder(source, target):
    shutil.copytree(source, target)
    placeholder = target / ANSWER_KEY_FOLDER / B / (ANSWER_KEY_FOLDER + ".json")
    placeholder.parent.mkdir(parents=True)
    placeholder.write_text('{"placeholder": true}\n', encoding="utf-8")       # written, never read here
    return target


def _accessed(data_dir, mode):
    out = subprocess.run([sys.executable, "-c", SCRIPT, str(data_dir), mode], cwd=PROJECT_ROOT,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.fixture
def data(request, pipeline_data, tmp_path):
    if request.param == "parquet":
        pytest.importorskip("pyarrow")
        source = request.getfixturevalue("parquet_pipeline_data")
    else:
        source = pipeline_data
    return request.param, _with_placeholder(source, tmp_path / "data")


@pytest.mark.parametrize("data", ["pickle", "parquet"], indirect=True)
def test_analytics_never_opens_the_answer_key_or_raw_files(data):
    mode, data_dir = data
    accessed = _accessed(data_dir, mode)
    inside = [p for p in accessed if os.path.abspath(p).startswith(os.path.abspath(data_dir))]
    assert any(os.sep + "processed" + os.sep in os.path.abspath(p) for p in inside), "processed reads not observed"
    assert any(p.endswith("validation_summary.json") for p in inside), "summary read not observed"
    assert [p for p in accessed if ANSWER_KEY_FOLDER in p] == []
    assert [p for p in inside if os.sep + "raw" + os.sep in os.path.abspath(p) + os.sep] == []
    assert (data_dir / "analytics" / "r.json").is_file()


def test_the_hook_would_catch_an_access(pipeline_data, tmp_path):
    """Proves the check above is meaningful: a deliberate read of the answer key is observed."""
    data_dir = _with_placeholder(pipeline_data, tmp_path / "data")
    assert any(ANSWER_KEY_FOLDER in p for p in _accessed(data_dir, "probe"))
