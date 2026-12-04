"""The Analyst never touches the answer key, raw data or any file after the data is loaded (CP 3.4; same method as
the analytics isolation tests: an audit hook in a subprocess, a placeholder at the answer key's location).

The subprocess loads the hand-made dataset, answers one question through the command-line entry point with a
scripted fake model (warm-up: modules that load lazily are not the subject), then answers it again. During the
second run nothing at all may be opened or listed. The hook exists only in the subprocess.

REQUIRES THE REAL LANGGRAPH (the project .venv on Windows); skipped where it is not installed. During development
this test ran only against a local stand-in for LangGraph's interface."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

from core.paths import PROJECT_ROOT
from tests.analytics.conftest import tiny_tables, write_dataset
from tests.analytics.test_isolation import ANSWER_KEY_FOLDER, _with_placeholder

pytest.importorskip("langgraph")

SCRIPT = textwrap.dedent("""
    import json, os, sys
    data_dir = sys.argv[1]
    import langgraph.graph                          # imported before the hook: module files are not the subject
    import agents.analyst as analyst
    from agents.llm import ChatReply, ToolCall
    from agents.tools import execute
    from agents.verify import display
    from analytics.data import load_dataset
    from pipeline.quality import clean_log as L
    seen = []

    def hook(event, args):
        if event in ("open", "os.listdir", "os.scandir") and args and args[0] is not None:
            try:
                seen.append(os.fspath(args[0]))
            except TypeError:
                pass
    sys.addaudithook(hook)
    ds = load_dataset("fashion_retail", data_dir, L.PickleTableFormat())
    call = {"kpi_id": "net_sales", "start": "2026-03-01", "end": "2026-03-31"}
    envelope = execute(ds, "get_kpi", call)
    text = json.dumps({"observed": [{"text": "Net sales in 2026-03 were "
                                             + display(envelope["result"]["value"], "₹") + ".",
                                     "citations": [envelope["result_ids"][0]]}]})

    class Fake:
        def __init__(self):
            # intake (no plan, so the act loop asks once more), the tool call, "no more tools", the answer
            self.replies = [json.dumps({"route": "answer"}),
                            ChatReply("", (ToolCall("c1", "get_kpi", call),)), ChatReply(""), ChatReply(text)]

        def chat(self, messages, tools=None, *, time_left=None, ledger=None, purpose=None):   # P2-A/P2-B interface
            if ledger is not None:
                ledger.begin(1)["outcome"] = "ok"
            reply = self.replies.pop(0)
            return reply if isinstance(reply, ChatReply) else ChatReply(reply)

    assert analyst.main(["What were net sales in March 2026?"], ds=ds, client=Fake()) == 0
    seen.append("--warm--")
    assert analyst.main(["What were net sales in March 2026?", "--json"], ds=ds, client=Fake()) == 0
    print(json.dumps(seen))
""")


def test_the_analyst_opens_nothing_after_loading_and_never_the_answer_key(tmp_path):
    source = write_dataset(tmp_path / "source" / "data", tiny_tables())
    data_dir = _with_placeholder(source, tmp_path / "data")
    out = subprocess.run([sys.executable, "-c", SCRIPT, str(data_dir)], cwd=PROJECT_ROOT, capture_output=True,
                         text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = out.stdout.strip().splitlines()
    accessed = json.loads(lines[-1])
    assert '"status": "answered"' in out.stdout                          # the second run answered (JSON output)
    assert [p for p in accessed if ANSWER_KEY_FOLDER in p] == []
    root = os.path.abspath(data_dir)
    assert [p for p in accessed if os.path.abspath(p).startswith(root) and os.sep + "raw" + os.sep in p] == []
    assert accessed[accessed.index("--warm--") + 1:] == []
