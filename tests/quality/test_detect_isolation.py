"""Detection never touches the evaluation answer key (test-time safeguard, not runtime enforcement).

The run happens in a separate Python process with an audit hook that records every file
opened and every folder listed. The data folder used here contains a file at the answer key's
location, so a single access would be caught. It is a placeholder written by this test: the
real answer key is never copied or read (tests/conftest.py refuses such reads). The hook exists
only inside this test's process; the production pipeline installs no hook.
"""

import json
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
    seen = []
    def hook(event, args):
        if event in ("open", "os.listdir", "os.scandir") and args and args[0] is not None:
            try:
                seen.append(os.fspath(args[0]))
            except TypeError:
                pass
    sys.addaudithook(hook)
    data_dir, mode = sys.argv[1], sys.argv[2]
    if mode == "pickle":
        from pipeline.quality.detect import detect_business
        from pipeline.quality.findings import PickleFormat
        detect_business("fashion_retail", data_dir, part_format=PickleFormat())
    elif mode == "probe":                     # deliberately reads the answer key: must be caught
        folder = os.path.join(data_dir, "ground" + "_truth", "fashion_retail")
        for name in os.listdir(folder):
            open(os.path.join(folder, name), "rb").close()
    else:
        from pipeline.quality.detect import main
        assert main(["--business", "fashion_retail", "--data-dir", data_dir]) == 0
    print(json.dumps(seen))
""")


@pytest.fixture
def data_with_answer_key(generated_data_dir, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(generated_data_dir / "raw" / B, data / "raw" / B)
    placeholder = data / ANSWER_KEY_FOLDER / B / (ANSWER_KEY_FOLDER + ".json")
    placeholder.parent.mkdir(parents=True)
    placeholder.write_text('{"placeholder": true}\n', encoding="utf-8")     # written, never read here
    return data


def _accessed(data_dir, mode):
    out = subprocess.run([sys.executable, "-c", SCRIPT, str(data_dir), mode], cwd=PROJECT_ROOT,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("mode", ["pickle", "parquet"])
def test_detection_never_opens_the_answer_key(data_with_answer_key, mode):
    accessed = _accessed(data_with_answer_key, mode)
    raw_reads = [p for p in accessed if f"raw" in p and p.endswith(".csv")]
    assert raw_reads, "the audit hook did not observe the raw reads; the test would be meaningless"
    touched = [p for p in accessed if ANSWER_KEY_FOLDER in p]
    assert touched == [], touched


def test_the_hook_would_catch_an_access(data_with_answer_key):
    """Proves the check above is meaningful: a deliberate read of the answer key is observed."""
    accessed = _accessed(data_with_answer_key, "probe")
    assert any(ANSWER_KEY_FOLDER in p for p in accessed)
