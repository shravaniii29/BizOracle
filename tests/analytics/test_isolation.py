"""Analytics never touches the evaluation answer key, and never reads raw files (test-time safeguard, not runtime
enforcement).

Same method as the Stage 2.2-2.4 isolation tests, with one difference that keeps memory low: the data is prepared
BEFORE the subprocess starts (in this process for the test format, in a separate process for Parquet), so the
subprocess only loads analytics, installs an audit hook and runs the report. The hook records every file opened and
every folder listed. The data folder holds a placeholder at the answer key's location (written here, never read).
The hook exists only in the subprocess; analytics installs no hook.

CP 3.3 adds the new entry points: the tools and the grounding check (after loading, they open no file at all), and
the marts command line (it reads only the verified inputs and writes only under data/analytics/<business>/; a
snapshot of the data folder before and after confirms that nothing else was created or changed, including files
written by native Parquet code that the hook cannot see).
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
    import analytics.marts as marts
    import analytics.tools as tools
    from analytics.data import load_dataset
    from analytics.grounding import check_grounding
    def hook(event, args):
        if event == "open" and args and args[0] is not None:
            try:
                seen.append(os.fspath(args[0]) + ("|w" if (isinstance(args[1], str) and set(args[1]) & set("wax+"))
                                                  or (isinstance(args[2], int) and args[2] & (os.O_WRONLY | os.O_RDWR))
                                                  else ""))
            except (TypeError, IndexError):
                pass
        elif event in ("os.listdir", "os.scandir") and args and args[0] is not None:
            try:
                seen.append(os.fspath(args[0]))
            except TypeError:
                pass
    sys.addaudithook(hook)
    if mode in ("tools", "marts-pickle", "marts-parquet"):
        fmt = L.PickleTableFormat() if mode != "marts-parquet" else None
        if mode == "tools":
            ds = load_dataset("fashion_retail", data_dir, fmt)
            seen.append("--loaded--")
            outs = [tools.call_tool(ds, t["name"], {}) for t in tools.list_tools() if not any(
                    p["required"] for p in t["parameters"].values())]
            outs.append(tools.call_tool(ds, "get_kpi", {"kpi_id": "net_sales", "start": "2026-05-01",
                                                         "end": "2026-05-31"}))
            outs.append(tools.call_tool(ds, "compare_periods", {"kpi_id": "units", "period_a": "2026-04",
                                                                 "period_b": "2026-05", "by": "category"}))
            outs.append(tools.call_tool(ds, "expense_changes", {"month": "2026-05"}))
            assert all(o["ok"] for o in outs), [o for o in outs if not o["ok"]]
            check_grounding("Net sales in 2026-05 were ₹1.00.", outs)
        else:
            assert marts.main(["--business", "fashion_retail", "--data-dir", data_dir], table_format=fmt) == 0
            assert marts.main(["--business", "fashion_retail", "--data-dir", data_dir, "--check"],
                              table_format=fmt) == 0
    elif mode == "pickle":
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


# ---------- CP 3.3 entry points ----------

def _paths(accessed):
    return [p.split("|")[0] for p in accessed if p != "--loaded--"]


def test_tools_and_grounding_open_no_file_after_loading(pipeline_data, tmp_path):
    data_dir = _with_placeholder(pipeline_data, tmp_path / "data")
    accessed = _accessed(data_dir, "tools")
    after_load = accessed[accessed.index("--loaded--") + 1:]
    assert after_load == [], after_load[:10]
    assert [p for p in accessed if ANSWER_KEY_FOLDER in p] == []


def _snapshot(folder):
    """Content of every file, except the answer-key placeholder, which is only stat-ed (never read)."""
    out = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            key = str(p.relative_to(folder))
            out[key] = (p.stat().st_size, p.stat().st_mtime_ns) if ANSWER_KEY_FOLDER in key else p.read_bytes()
    return out


@pytest.mark.parametrize("mode", ["pickle", "parquet"])
def test_marts_command_line_reads_only_verified_inputs_and_writes_only_its_folder(mode, tmp_path):
    """On the hand-made dataset (the subject is file access, not volume)."""
    from tests.analytics.conftest import tiny_tables, write_dataset
    source = write_dataset(tmp_path / "source" / "data", tiny_tables())
    if mode == "parquet":
        from tests.analytics.test_marts import _to_parquet
        source = _to_parquet(source, tmp_path / "parquet" / "data")
    data_dir = _with_placeholder(source, tmp_path / "data")
    before = _snapshot(data_dir)
    accessed = _accessed(data_dir, "marts-" + mode)
    root = os.path.abspath(data_dir)
    analytics = os.path.join(root, "analytics", B) + os.sep
    inside = [p for p in accessed if os.path.abspath(p.split("|")[0]).startswith(root)]
    assert [p for p in accessed if ANSWER_KEY_FOLDER in p] == []
    assert [p for p in _paths(inside) if os.sep + "raw" + os.sep in os.path.abspath(p) + os.sep] == []
    writes = [p.split("|")[0] for p in inside if p.endswith("|w")]
    assert writes and all(os.path.abspath(w).startswith(analytics) for w in writes), writes
    allowed_reads = (os.path.join(root, "processed", B) + os.sep, os.path.join(root, "quality_reports", B, "cleaning")
                     + os.sep, os.path.join(root, "quality_reports", B, "validation", "validation_summary.json"),
                     analytics, os.path.join(root, "analytics"))
    reads = [os.path.abspath(p) for p in _paths(inside) if not p.endswith("|w")]
    assert all(r.startswith(allowed_reads) for r in reads), [r for r in reads if not r.startswith(allowed_reads)]
    after = _snapshot(data_dir)
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    assert changed and all(k.startswith(os.path.join("analytics", B, "marts") + os.sep) for k in changed), changed
