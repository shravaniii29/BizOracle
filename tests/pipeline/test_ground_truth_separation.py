"""The answer key (ground truth) must be unreachable for everything except the evaluation layer.

IMPORTANT: these are TESTS, not runtime security. They fail the build if code is
written that could reach the answer key; they cannot stop a running program from
opening a file. Runtime protection comes from the architecture: the answer key is
never loaded into PostgreSQL (Stage 3 test), never returned by the API, and the
agent can only call database-backed tools (Stage 5 test).

Which code may read it (allow-list):
    evaluation/         the only reader (evaluation.answer_key.load_answer_key)
    pipeline/generate/  the only writer
    tests/              test code
Every other Python file in the project is restricted, including folders added later.

What is checked for restricted code:
1. No imports   - never imports evaluation or anything in pipeline.generate (which could
                  also regenerate the clean data), checked two ways:
                  a) statically, by parsing import statements and importlib/__import__ calls;
                  b) at runtime, by importing each restricted module in a fresh Python process
                     and checking that none of those modules was loaded, even indirectly.
2. No file path - no string in the code is a path to the answer-key folder or file.
                  Docstrings, comments and Markdown are NOT checked, so documentation may
                  describe the evaluation boundary freely.
Also checked: the answer key is written only to its own folder, and the raw and sample
files carry no column that reveals which rows were changed.
"""

import ast
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from core.paths import PROJECT_ROOT
from evaluation.answer_key import load_answer_key

ANSWER_KEY_FOLDER = "ground" + "_truth"          # split only for readability of the checks below
ANSWER_KEY_FILE = ANSWER_KEY_FOLDER + ".json"
FORBIDDEN_MODULES = ("evaluation", "pipeline.generate")
ALLOWED_TO_ACCESS = ("evaluation", "pipeline/generate", "tests")
NOT_PROJECT_CODE = {".venv", "venv", "env", "node_modules", ".git", "__pycache__", "data", ".pytest_cache"}
# Backup copies of replaced files, kept in "Claude outputs/checkpoint-<version>-backup/" folders
# (not importable, not runtime code); the live files are scanned.
BACKUP_PARENT = "Claude outputs"
SUSPICIOUS_COLUMN_WORDS = ("inject", "issue", "anomal", "truth", "dirty", "is_error", "corrupt")


# ---------- The checker ----------

def _is_forbidden(module: str | None) -> bool:
    return bool(module) and any(module == f or module.startswith(f + ".") for f in FORBIDDEN_MODULES)


def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                ids.add(id(body[0].value))
    return ids


def _is_answer_key_path(text: str) -> bool:
    parts = [p for p in re.split(r"[\\/]", text) if p]
    return ANSWER_KEY_FOLDER in parts or any(p.endswith(ANSWER_KEY_FILE) for p in parts)


def find_access_violations(source: str) -> list[str]:
    """Return human-readable reasons why this code could reach the answer key."""
    tree = ast.parse(source)
    docstrings = _docstring_nodes(tree)
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            problems += [f"imports {a.name}" for a in node.names if _is_forbidden(a.name)]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if _is_forbidden(node.module):
                problems.append(f"imports from {node.module}")
            else:
                problems += [f"imports {node.module}.{a.name}" for a in node.names
                             if _is_forbidden(f"{node.module}.{a.name}")]
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if name in ("import_module", "__import__") and node.args and isinstance(node.args[0], ast.Constant):
                if _is_forbidden(str(node.args[0].value)):
                    problems.append(f"dynamically imports {node.args[0].value}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            if _is_answer_key_path(node.value):
                problems.append(f"builds a path to the answer key: {node.value!r}")
    return problems


def _is_checkpoint_backup(relative: Path) -> bool:
    parts = relative.parts
    return (len(parts) > 2 and parts[0] == BACKUP_PARENT
            and parts[1].startswith("checkpoint-") and parts[1].endswith("-backup"))


def _restricted_python_files() -> list[Path]:
    """Every project Python file except the allow-listed folders."""
    files = []
    for path in PROJECT_ROOT.rglob("*.py"):
        relative = path.relative_to(PROJECT_ROOT)
        if NOT_PROJECT_CODE.intersection(relative.parts):
            continue
        if _is_checkpoint_backup(relative):
            continue
        if any(relative.as_posix().startswith(allowed + "/") for allowed in ALLOWED_TO_ACCESS):
            continue
        files.append(path)
    return sorted(files)


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(PROJECT_ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


# ---------- The checker itself works ----------

ALLOWED = '''
"""Module docstring may mention data/ground_truth/ and ground_truth.json freely."""
# A comment may too: data/ground_truth/fashion_retail/ground_truth.json
def f():
    """So may a function docstring: ground_truth."""
    raise PermissionError("The ground_truth answer key is only available to evaluation")
'''

VIOLATIONS = {
    "import": "import evaluation.answer_key",
    "from-import": "from evaluation.answer_key import load_answer_key",
    "from-package-import": "from pipeline.generate import ground_truth",
    "generator-run": "from pipeline.generate.run import generate",
    "generator-engine": "from pipeline.generate.engine import simulate",
    "dynamic-import": "import importlib\nimportlib.import_module('evaluation.answer_key')",
    "path-parts": "from pathlib import Path\np = Path('data') / 'ground_truth' / 'fashion_retail'",
    "path-string": "open('data/ground_truth/fashion_retail/ground_truth.json')",
    "windows-path": r"open('data\\ground_truth\\x.json')",
}


def test_checker_allows_documentation_and_messages():
    assert find_access_violations(ALLOWED) == []


@pytest.mark.parametrize("name", sorted(VIOLATIONS))
def test_checker_catches_real_access(name):
    assert find_access_violations(VIOLATIONS[name]), name


# ---------- The rules hold for the project ----------

def test_restricted_scope_covers_all_other_project_code():
    restricted = {p.relative_to(PROJECT_ROOT).as_posix() for p in _restricted_python_files()}
    assert "core/metrics.py" in restricted and "pipeline/__init__.py" in restricted
    assert not any(p.startswith(("evaluation/", "pipeline/generate/", "tests/")) for p in restricted)


def test_only_checkpoint_backup_folders_are_skipped():
    assert _is_checkpoint_backup(Path("Claude outputs/checkpoint-3.0-backup/core/metrics.py"))
    assert _is_checkpoint_backup(Path("Claude outputs/checkpoint-2.3-backup/pipeline/quality/contracts.py"))
    assert not _is_checkpoint_backup(Path("Claude outputs/verify_cleaning.py"))
    assert not _is_checkpoint_backup(Path("core/checkpoint-3.0-backup/metrics.py"))
    assert not _is_checkpoint_backup(Path("Claude outputs/stage-2.2-detection-backup-contract-1.1.0/x.py"))


def test_restricted_code_has_no_access_to_answer_key():
    offenders = {}
    for path in _restricted_python_files():
        problems = find_access_violations(path.read_text(encoding="utf-8"))
        if problems:
            offenders[str(path.relative_to(PROJECT_ROOT))] = problems
    assert not offenders, offenders


def test_restricted_modules_do_not_load_answer_key_at_runtime():
    modules = [_module_name(p) for p in _restricted_python_files()]
    assert "core.metrics" in modules and "pipeline" in modules
    script = textwrap.dedent("""
        import importlib, json, sys
        importlib.import_module(sys.argv[1])
        forbidden = %r
        print(json.dumps(sorted(m for m in sys.modules
                                if any(m == f or m.startswith(f + ".") for f in forbidden))))
    """) % (FORBIDDEN_MODULES,)
    loaded = {}
    for module in modules:
        out = subprocess.run([sys.executable, "-c", script, module], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, check=True)
        found = json.loads(out.stdout.strip().splitlines()[-1])
        if found:
            loaded[module] = found
    assert not loaded, loaded


def test_answer_key_is_written_only_to_its_own_folder(generated):
    path = generated.ground_truth_file
    assert path.parent.name == "fashion_retail"
    assert path.parent.parent.name == ANSWER_KEY_FOLDER
    for other in ("raw", "processed", "samples"):
        assert other not in path.parts


def test_raw_and_sample_files_have_no_marker_columns(generated, clean):
    for name, path in {**generated.raw_files, **generated.sample_files}.items():
        header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert header == list(clean[name].columns), name
        for column in header:
            assert not any(word in column.lower() for word in SUSPICIOUS_COLUMN_WORDS), column


def test_raw_files_do_not_contain_issue_labels(generated):
    for path in generated.raw_files.values():
        assert "DQ-" not in path.read_text(encoding="utf-8")


def test_evaluation_reader_returns_the_written_answer_key(generated, data_dir, tmp_path):
    assert load_answer_key("fashion_retail", data_dir) == generated.ground_truth
    with pytest.raises(FileNotFoundError):
        load_answer_key("fashion_retail", tmp_path)


def test_answer_key_has_expected_structure(truth):
    for key in ("business_id", "generator_version", "seed", "scale", "currency", "date_range",
                "measurement_periods", "definitions", "raw_files", "dq_issue_summary", "dq_issues",
                "business_effects"):
        assert key in truth, key
    assert {a["anomaly_id"] for a in truth["business_effects"]["anomalies"]} == {"A1", "A2", "A3"}
    for anomaly in truth["business_effects"]["anomalies"]:
        assert anomaly["expected_findings"]["entities"]
        assert anomaly["causal_role"] in {"revenue_driver", "profit_driver_not_revenue_driver"}
