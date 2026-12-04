"""The Analyst benchmark (CP 3.4): about 25 questions, run through the real Analyst, scored against the tools.

    python -m agents.benchmark                          check the question file against the data (no model calls)
    python -m agents.benchmark --live                   the live run: every question through the Analyst and Groq
    options for --live: --only q01,q12   --resume FILE   --out FILE   --pause SECONDS

Expected figures are tool calls (tool, arguments, path into the result) written in benchmark_questions.json and
evaluated here, at run time, on the loaded dataset through analytics.tools.call_tool. No figure is stored in the
question file and nothing is read from the answer key; this module imports nothing from evaluation/ or
pipeline.generate.

Per question the benchmark records:
- route: answer / clarify / refuse, from the Analyst status, against the expected route;
- tools: each expected tool (or one of a list of alternatives) was called successfully;
- grounded: the answer passed verification (status answered);
- figures: an expected figure is found when an Observed item of a verified answer states the number at the
  expected path of the expected result (analytics.grounding.check_grounding against that result) and cites the
  same result, the same tool call, or a result of the same KPI. A figure whose result has no reliable value (a
  status other than ok, no value, or a list element that does not exist in this data) is not applicable;
- steps (tool calls executed), model calls, latency and tokens (input, output, total, cached input and reasoning,
  when Groq reports them), and per model call the node, request size, seconds, usage or the redacted error (T0);
- when the model was unavailable, the provider's limit type (for example TPM) and retry-after, in llm_error;
- label_warnings: how many non-blocking label_mismatch warnings the answer had (G1-c), to measure the check before
  it could ever become a rule;
- provider_attempts, retries, retry_wait_s and retry_reasons (P2-A: every provider attempt and retry wait), and
  rejected_numbers_count (P2-D: numbers rejected by verification attempts).
- P2-B, when the client has the rate governor: pacing_wait_s and gate_wait_s (queue), governed_attempts and
  headers_seen (attempts with rate-limit headers), governor_decisions, estimates (estimated against actual input
  tokens, cached excluded, and the output reserve against actual output, per answered model call), accounting_model
  (the assumed refill model), and stop_reasons. Questions without governor data (older results) are left out of the
  governor totals, never counted as zero. The summary's rate_governor block has the totals and estimation_stats.

There is no pass/fail threshold (roadmap): the summary is recorded in the docs. The live run writes its full JSON
under data/analytics/fashion_retail/agent/ (git-ignored), after every question, so an interrupted run can resume.

Each question gets its own Analyst (one conversation each); a follow-up uses its parent's Analyst. The chat client
holds no conversation data and is shared (and with it the rate governor); a client created by the command is
closed when the run ends.
"""

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from agents.analyst import (ANSWERED, CLARIFY, ERROR, FALLBACK, NO_ANSWER, REFUSED, STEP_LIMIT, UNAVAILABLE,
                            Analyst)
from agents.llm import LLMConfigError, unavailable_summary
from agents.token_estimate import estimation_stats
from agents.tools import TOOL_NAMES
from agents.verify import display, index_results
from analytics.grounding import check_grounding
from analytics.results import canonical_json
from analytics.tools import call_tool

BENCHMARK_RESULT_VERSION = 1
QUESTIONS_PATH = Path(__file__).with_name("benchmark_questions.json")
ROUTES = ("answer", "clarify", "refuse")
GROUPS = ("single_value", "trend", "ranking", "comparison_why", "composite", "data_trust", "follow_up", "clarify",
          "refuse")
ROUTE_OF_STATUS = {ANSWERED: "answer", FALLBACK: "answer", NO_ANSWER: "answer", STEP_LIMIT: "answer",
                   CLARIFY: "clarify", REFUSED: "refuse", UNAVAILABLE: "unavailable", ERROR: "error"}
QUESTION_KEYS = {"id", "group", "question", "expected_route", "expected_tools", "expected_figures", "follow_up_of"}
FIGURE_KEYS = {"tool", "args", "path"}
MODEL_STEPS = ("intake", "plan", "act", "compose")
TOKEN_KEYS = ("input_tokens", "output_tokens", "total_tokens", "cached_input_tokens", "reasoning_tokens")
STOP_AFTER_UNAVAILABLE = 2


class BenchmarkSpecError(ValueError):
    """The question file is malformed (wrong keys, unknown tool, bad path syntax)."""


# ---------- question file ----------

def validate_questions(doc) -> list:
    """Structural problems in the question file (an empty list when it is valid)."""
    problems, seen = [], set()
    questions = doc.get("questions") if isinstance(doc, dict) else None
    if not isinstance(questions, list) or not questions:
        return ["the file needs a non-empty 'questions' list"]
    for q in questions:
        qid = q.get("id") if isinstance(q, dict) else None
        where = f"question {qid or '?'}"
        if not isinstance(q, dict) or not isinstance(qid, str):
            problems.append(f"{where}: needs a string id")
            continue
        if qid in seen:
            problems.append(f"{where}: duplicate id")
        if set(q) - QUESTION_KEYS:
            problems.append(f"{where}: unexpected keys {sorted(set(q) - QUESTION_KEYS)}")
        if q.get("group") not in GROUPS:
            problems.append(f"{where}: unknown group {q.get('group')!r}")
        if not isinstance(q.get("question"), str) or not q["question"].strip():
            problems.append(f"{where}: needs question text")
        if q.get("expected_route") not in ROUTES:
            problems.append(f"{where}: expected_route must be one of {ROUTES}")
        if "follow_up_of" in q and q["follow_up_of"] not in seen:
            problems.append(f"{where}: follow_up_of must name an earlier question")
        tools = q.get("expected_tools")
        if not isinstance(tools, list):
            problems.append(f"{where}: expected_tools must be a list")
            tools = []
        for need in tools:
            options = need if isinstance(need, list) else [need]
            if not options or any(t not in TOOL_NAMES for t in options):
                problems.append(f"{where}: unknown tool in {need!r}")
        figures = q.get("expected_figures")
        if not isinstance(figures, list):
            problems.append(f"{where}: expected_figures must be a list")
            figures = []
        if q.get("expected_route") != "answer" and (tools or figures):
            problems.append(f"{where}: only answer questions have expected tools or figures")
        for figure in figures:
            if not isinstance(figure, dict) or set(figure) != FIGURE_KEYS:
                problems.append(f"{where}: a figure is exactly {{tool, args, path}} (no stored values)")
                continue
            if figure["tool"] not in TOOL_NAMES or not isinstance(figure["args"], dict):
                problems.append(f"{where}: figure needs a known tool and an args object")
            try:
                parse_path(figure["path"])
            except BenchmarkSpecError as error:
                problems.append(f"{where}: {error}")
        seen.add(qid)
    return problems


def load_questions(path=QUESTIONS_PATH) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = validate_questions(doc)
    if problems:
        raise BenchmarkSpecError("; ".join(problems))
    return doc


def questions_sha256(path=QUESTIONS_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------- paths into results ----------

_STEP = re.compile(r"\.?([A-Za-z_][A-Za-z0-9_]*)|\[(-?\d+)\]|\[([A-Za-z_][A-Za-z0-9_]*)=([^\]]+)\]")


def parse_path(path) -> list:
    """'a.b[0].c', '[-1]' and '[key=value]' steps."""
    if not isinstance(path, str) or not path:
        raise BenchmarkSpecError("a figure path must be a non-empty string")
    steps, position = [], 0
    while position < len(path):
        match = _STEP.match(path, position)
        if not match or (position == 0 and path.startswith(".")):
            raise BenchmarkSpecError(f"bad path {path!r} at position {position}")
        key, index, sel_key, sel_value = match.groups()
        steps.append(("key", key) if key else ("index", int(index)) if index is not None
                     else ("select", sel_key, sel_value))
        position = match.end()
    return steps


class Absent(Exception):
    """The path does not exist in this result: `missing_key` (the result has no such field: a question-file
    error) or `no_element` (an index or selector finds no list element: depends on the data)."""

    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason


def resolve(result, path) -> dict:
    """Follows the path. Returns the value, the concrete path (positive indexes, as check_grounding reports
    them), and the nearest enclosing result_id, kpi_id, unit and status."""
    node, concrete = result, ""
    context = {"result_id": None, "kpi_id": None, "unit": None, "status": None}

    def note(n):
        if isinstance(n, dict):
            for key in context:
                if n.get(key) is not None:
                    context[key] = n[key]

    note(node)
    for step in parse_path(path):
        if step[0] == "key":
            if not isinstance(node, dict) or step[1] not in node:
                raise Absent("missing_key", f"no field {step[1]!r} at {concrete or 'the result'}")
            node = node[step[1]]
            concrete += ("." if concrete else "") + step[1]
        else:
            if not isinstance(node, list):
                raise Absent("missing_key", f"{concrete or 'the result'} is not a list")
            if step[0] == "index":
                if not -len(node) <= step[1] < len(node):
                    raise Absent("no_element", f"{concrete} has {len(node)} elements")
                position = step[1] % len(node)
            else:
                matches = [i for i, item in enumerate(node)
                           if isinstance(item, dict) and str(item.get(step[1])) == step[2]]
                if not matches:
                    raise Absent("no_element", f"no element of {concrete} with {step[1]}={step[2]}")
                position = matches[0]
            node = node[position]
            concrete += f"[{position}]"
        note(node)
    return {"value": node, "path": concrete, **context}


# ---------- expected figures ----------

def expected_figures(ds, question, cache=None) -> list:
    """Evaluates the question's expected figures on the dataset. Each figure: the spec, its status (pending,
    not_applicable or invalid) and, when pending, the value and where it lives. The envelope is kept under the
    private key `_envelope` for scoring and removed before the record is saved."""
    cache = {} if cache is None else cache
    out = []
    for spec in question.get("expected_figures") or []:
        key = canonical_json({"tool": spec["tool"], "args": spec["args"]})
        if key not in cache:
            cache[key] = call_tool(ds, spec["tool"], spec["args"])
        envelope = cache[key]
        figure = {"tool": spec["tool"], "args": spec["args"], "path": spec["path"], "status": "pending",
                  "reason": None}
        if not envelope.get("ok"):
            out.append({**figure, "status": "invalid", "reason": (envelope.get("error") or {}).get("type")})
            continue
        try:
            found = resolve(envelope["result"], spec["path"])
        except Absent as absent:
            status = "invalid" if absent.reason == "missing_key" else "not_applicable"
            out.append({**figure, "status": status, "reason": f"{absent.reason}: {absent}"})
            continue
        value = found["value"]
        figure.update(tool_id=envelope["tool_id"], concrete_path=found["path"], result_id=found["result_id"],
                      kpi_id=found["kpi_id"], unit=found["unit"], value=value)
        if found["status"] not in (None, "ok"):
            figure.update(status="not_applicable", reason=f"result status {found['status']}")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            figure.update(status="not_applicable", reason="no numeric value" if value is None else "not numeric")
        else:
            figure["display"] = _display(value, found["unit"])
        figure["_envelope"] = envelope
        out.append(figure)
    return out


def _display(value, unit) -> str:
    """For the reports only (scoring uses check_grounding): counts in units such as 'status' as integers."""
    if isinstance(value, int) and unit not in ("₹", "fraction", "fractions"):
        return f"{value:,}"
    return display(value, unit)


def _kpi_ids(node) -> set:
    found = set()

    def walk(n):
        if isinstance(n, dict):
            if isinstance(n.get("kpi_id"), str):
                found.add(n["kpi_id"])
            for v in n.values():
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)

    walk(node)
    return found


def _cites_expected(item, figure, index) -> bool:
    for cited in item.get("citations") or []:
        if cited in (figure.get("tool_id"), figure.get("result_id")):
            return True
        node = index.get(cited)
        if node is None:
            continue
        if figure.get("kpi_id"):
            if figure["kpi_id"] in _kpi_ids(node):
                return True
        elif node.get("tool") == figure["tool"]:
            return True
    return False


def score_figure(figure, answer, agent_results) -> str:
    """found or missing, for a pending figure and a verified answer."""
    index = index_results(agent_results)
    for item in (answer or {}).get("observed") or []:
        report = check_grounding(item.get("text", ""), [figure["_envelope"]["result"]])
        at_path = any(m.get("path") == figure["concrete_path"]
                      for token in report["tokens"] for m in token.get("matches") or [])
        if at_path and _cites_expected(item, figure, index):
            return "found"
    return "missing"


# ---------- one question ----------

def _agent_results(analyst, status) -> list:
    """The tool results the verified answer could cite: the Analyst keeps them with each answered turn."""
    if status in (ANSWERED, FALLBACK) and analyst.history:
        return analyst.history[-1].get("results") or []
    return []


def _retry_metrics(result, model_calls) -> dict:
    """P2-A/P2-D figures for one question, from the Analyst result (missing fields count as zero)."""
    attempts = [a for c in model_calls for a in (c.get("attempts") or [])]
    reasons = Counter(a.get("outcome") for a in attempts if a.get("wait_s") is not None)
    rejected = sum(len(r.get("numbers") or []) for e in result.get("trace") or [] if e.get("step") == "verify"
                   for r in e.get("rejected") or [])
    return {"provider_attempts": result.get("provider_attempts", len(attempts)),
            "retries": sum(c.get("retries", 0) for c in model_calls),
            "retry_wait_s": result.get("provider_wait_s", 0.0),
            "retry_reasons": dict(sorted(reasons.items())),
            "rejected_numbers_count": rejected}


def _governor_metrics(result, model_calls) -> dict:
    """P2-B figures for one question: pacing and queue waits, the share of attempts with rate-limit headers, the
    governor's decisions, estimate/actual pairs per answered model call, and stop reasons. Questions whose attempts
    carry no governor data (an older result, or a client without the governor) get only stop_reasons, and are left
    out of the governor totals (missing, never zero)."""
    stops = Counter((c.get("stop") or {}).get("stop") for c in model_calls if (c.get("stop") or {}).get("stop"))
    out = {"stop_reasons": dict(sorted(stops.items()))}
    attempts = [a for c in model_calls for a in (c.get("attempts") or [])]
    governed = [a for a in attempts if isinstance(a.get("governor"), dict) or "est_input" in a]
    if not governed:
        return out
    estimates = []
    for call in model_calls:
        ok = [a for a in (call.get("attempts") or []) if a.get("outcome") == "ok" and "est_input" in a]
        usage = call.get("usage") or {}
        if ok and isinstance(usage.get("input_tokens"), int):
            pair = {"node": call.get("node"), "est_input": ok[-1]["est_input"],
                    "actual_input": usage["input_tokens"] - usage.get("cached_input_tokens", 0),
                    "est_reserve": ok[-1].get("est_reserve")}
            if isinstance(usage.get("output_tokens"), int):
                pair["actual_output"] = usage["output_tokens"]
            estimates.append(pair)
    decisions = Counter((a.get("governor") or {}).get("decision") for a in governed
                        if (a.get("governor") or {}).get("decision"))
    models = sorted({(a.get("governor") or {}).get("model") for a in governed
                     if (a.get("governor") or {}).get("model")})
    out.update(pacing_wait_s=round(sum(a.get("pacing_wait_s") or 0.0 for a in governed), 3),
               gate_wait_s=round(sum(a.get("gate_wait_s") or 0.0 for a in governed), 3),
               governed_attempts=len(governed), headers_seen=sum(1 for a in governed if a.get("headers")),
               governor_decisions=dict(sorted(decisions.items())), estimates=estimates,
               accounting_model=models[0] if len(models) == 1 else (models or None))
    return out


def run_question(question, analyst, ds, cache=None, clock=time.perf_counter) -> dict:
    started = clock()
    result = analyst.ask(question["question"])
    seconds = round(clock() - started, 3)
    status = result["status"]
    agent_results = _agent_results(analyst, status)
    route = ROUTE_OF_STATUS.get(status, "error")
    calls = result.get("tool_calls") or []
    model_calls = result.get("model_calls") or []
    failed = [c for c in model_calls if not c.get("ok")]
    called_ok = {c["name"] for c in calls if c.get("ok")}
    record = {
        "id": question["id"], "group": question["group"], "question": question["question"],
        "follow_up_of": question.get("follow_up_of"), "status": status,
        "expected_route": question["expected_route"], "route": route,
        "route_ok": route == question["expected_route"],
        "tools_called": [c["name"] for c in calls], "tool_errors": [c["error"] for c in calls if c.get("error")],
        "tools_ok": None, "missing_tools": [], "grounded": None, "figures": [],
        "seconds": seconds, "steps": sum(1 for c in calls if c.get("executed")),
        "llm_calls": len(model_calls) if model_calls else
        sum(1 for e in result.get("trace") or [] if e.get("step") in MODEL_STEPS and "rule" not in e),
        "model_calls": model_calls,
        "llm_error": failed[-1]["error"] if failed else None,
        "tokens": {k: v for k, v in (result.get("usage") or {}).items() if k in TOKEN_KEYS},
        "verification_problems": (result.get("verification") or {}).get("problems") or [],
        "label_warnings": len(((result.get("grounding") or {}).get("warnings")) or []),
        **_retry_metrics(result, model_calls),
        **_governor_metrics(result, model_calls),
        "result": result,
    }
    if question["expected_route"] == "answer":
        missing = []
        for need in question["expected_tools"]:
            options = need if isinstance(need, list) else [need]
            if not called_ok.intersection(options):
                missing.append(need)
        record.update(tools_ok=not missing, missing_tools=missing, grounded=status == ANSWERED)
        for figure in expected_figures(ds, question, cache):
            if figure["status"] == "pending":
                figure["status"] = score_figure(figure, result.get("answer"), agent_results) \
                    if status == ANSWERED else "missing"
                if status != ANSWERED:
                    figure["reason"] = "no verified answer"
            figure.pop("_envelope", None)
            record["figures"].append(figure)
    return record


# ---------- the run ----------

def _with_parents(questions, wanted) -> set:
    """The wanted ids plus the questions they follow up (a follow-up needs its parent's conversation)."""
    by_id = {q["id"]: q for q in questions}
    out = set()
    for qid in wanted:
        while qid and qid not in out:
            out.add(qid)
            qid = by_id[qid].get("follow_up_of")
    return out


def run_benchmark(ds, client, doc, only=None, previous=None, on_record=None, pause=0.0,
                  clock=time.perf_counter, sleep=time.sleep) -> list:
    """Runs the questions in file order and returns the records.

    only: ids to run (their parents are added). previous: records of an earlier run to keep; questions whose
    record ended in llm_unavailable or error, and the follow-ups of re-run questions, are run again.
    The run stops early after STOP_AFTER_UNAVAILABLE consecutive llm_unavailable results (rate limits): resume
    from the saved file later."""
    questions = doc["questions"]
    by_id = {q["id"]: q for q in questions}
    unknown = set(only or ()) - set(by_id)
    if unknown:
        raise BenchmarkSpecError(f"unknown question ids: {sorted(unknown)}")
    wanted = _with_parents(questions, only) if only else set(by_id)
    kept = {r["id"]: r for r in previous or [] if r.get("status") not in (UNAVAILABLE, ERROR)}
    rerun = {q for q in wanted if q not in kept}
    for q in questions:                                  # a re-run question re-runs its follow-ups and parents
        if q.get("follow_up_of") in rerun and q["id"] in wanted:
            rerun.add(q["id"])
    rerun = _with_parents(questions, rerun)
    records, analysts, cache, unavailable = [], {}, {}, 0
    for q in questions:
        if q["id"] not in wanted and q["id"] not in rerun:
            continue
        if q["id"] not in rerun:
            records.append(kept[q["id"]])
            continue
        if unavailable >= STOP_AFTER_UNAVAILABLE:
            break
        if records and pause:
            sleep(pause)
        parent = q.get("follow_up_of")
        analyst = analysts[parent] if parent in analysts else Analyst(ds, client)
        analysts[q["id"]] = analyst
        record = run_question(q, analyst, ds, cache, clock)
        unavailable = unavailable + 1 if record["status"] == UNAVAILABLE else 0
        records.append(record)
        if on_record:
            on_record(record, records)
    return records


def _rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def _governor_summary(records) -> dict:
    """P2-B totals over the questions that carry governor data (see _governor_metrics)."""
    governed = [r for r in records if r.get("governed_attempts")]
    stops = sum((Counter(r.get("stop_reasons") or {}) for r in records), Counter())
    pairs = [e for r in governed for e in r.get("estimates") or []]
    attempts = sum(r["governed_attempts"] for r in governed)
    models = set()
    for r in governed:
        value = r.get("accounting_model")
        models.update([value] if isinstance(value, str) else (value or []))
    models = sorted(models)
    return {"governed_questions": len(governed),
            "pacing_wait_s": round(sum(r.get("pacing_wait_s", 0.0) for r in governed), 3),
            "gate_wait_s": round(sum(r.get("gate_wait_s", 0.0) for r in governed), 3),
            "header_share": _rate(sum(r.get("headers_seen", 0) for r in governed), attempts),
            "estimation": {"input": estimation_stats((e["est_input"], e["actual_input"]) for e in pairs),
                           "output_reserve": estimation_stats((e.get("est_reserve"), e.get("actual_output"))
                                                              for e in pairs)},
            "governor_decisions": dict(sorted(sum((Counter(r.get("governor_decisions") or {}) for r in governed),
                                                  Counter()).items())),
            "stop_reasons": dict(sorted(stops.items())),
            "accounting_model": models[0] if len(models) == 1 else (models or None)}


def summarize(records) -> dict:
    answer = [r for r in records if r["expected_route"] == "answer"]
    figures = Counter(f["status"] for r in answer for f in r["figures"])
    seconds = [r["seconds"] for r in records]
    tokens = Counter()
    for r in records:
        tokens.update(r.get("tokens") or {})
    groups = {}
    for r in records:
        g = groups.setdefault(r["group"], {"questions": 0, "route_ok": 0, "grounded": 0, "figures_found": 0,
                                           "figures_applicable": 0})
        g["questions"] += 1
        g["route_ok"] += r["route_ok"]
        g["grounded"] += bool(r["grounded"])
        g["figures_found"] += sum(f["status"] == "found" for f in r["figures"])
        g["figures_applicable"] += sum(f["status"] in ("found", "missing") for f in r["figures"])
    by_route = {}
    for route in ROUTES:
        subset = [r for r in records if r["expected_route"] == route]
        by_route[route] = {"questions": len(subset), "route_ok": sum(r["route_ok"] for r in subset),
                           "accuracy": _rate(sum(r["route_ok"] for r in subset), len(subset))}
    statuses = Counter(r["status"] for r in records)
    model_errors = Counter((r.get("llm_error") or {}).get("limit") or (r.get("llm_error") or {}).get("error_type")
                           for r in records if r.get("llm_error"))
    return {
        "questions": len(records),
        "statuses": dict(sorted(statuses.items())),
        "complete": not statuses.get(UNAVAILABLE) and not statuses.get(ERROR),
        "route_accuracy": _rate(sum(r["route_ok"] for r in records), len(records)),
        "by_expected_route": by_route,
        "tool_selection_accuracy": _rate(sum(bool(r["tools_ok"]) for r in answer), len(answer)),
        "grounded_answer_rate": _rate(sum(bool(r["grounded"]) for r in answer), len(answer)),
        "fallback_answers": sum(r["status"] == FALLBACK for r in answer),
        "figures": {"found": figures["found"], "missing": figures["missing"],
                    "not_applicable": figures["not_applicable"], "invalid": figures["invalid"],
                    "correctness": _rate(figures["found"], figures["found"] + figures["missing"])},
        "latency_seconds": {"mean": round(statistics.fmean(seconds), 3) if seconds else None,
                            "median": round(statistics.median(seconds), 3) if seconds else None,
                            "max": max(seconds) if seconds else None},
        "mean_tool_calls": round(statistics.fmean(r["steps"] for r in records), 2) if records else None,
        "mean_model_calls": round(statistics.fmean(r["llm_calls"] for r in records), 2) if records else None,
        "tokens": dict(tokens),
        "model_errors": dict(sorted(model_errors.items())),
        "label_warnings": sum(r.get("label_warnings", 0) for r in records),
        "provider_attempts": sum(r.get("provider_attempts", 0) for r in records),
        "provider_retries": sum(r.get("retries", 0) for r in records),
        "retry_wait_s": round(sum(r.get("retry_wait_s", 0.0) for r in records), 3),
        "retry_reasons": dict(sorted(sum((Counter(r.get("retry_reasons") or {}) for r in records), Counter()).items())),
        "rejected_numbers": sum(r.get("rejected_numbers_count", 0) for r in records),
        "rate_governor": _governor_summary(records),
        "groups": groups,
    }


def build_document(records, ds, model, questions_path=QUESTIONS_PATH, doc=None) -> dict:
    doc = doc or load_questions(questions_path)
    return {
        "benchmark_result_version": BENCHMARK_RESULT_VERSION,
        "benchmark_version": doc.get("benchmark_version"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "questions_sha256": questions_sha256(questions_path),
        "dataset": {"business_id": getattr(ds, "business_id", None),
                    "window": [d.isoformat() for d in ds.window],
                    "contract_version": getattr(ds, "contract_version", None),
                    "fingerprint": getattr(ds, "fingerprint", None)},
        "summary": summarize(records),
        "records": records,
    }


def _pct(rate):
    return "-" if rate is None else f"{rate * 100:.1f}%"


def _estimate_text(stats) -> str:
    if not stats or not stats.get("n"):
        return "-"
    text = f"mean {stats['mean_error_pct']:+.1f}%, max under {stats['max_under_pct']:.1f}%"
    if stats.get("p90_under_pct") is not None:
        text += f", p90 under {stats['p90_under_pct']:.1f}%"
    return text + f" (n={stats['n']})"


def _governor_line(g) -> str:
    stops = ", ".join(f"{k} {v}" for k, v in (g.get("stop_reasons") or {}).items()) or "none"
    if not g.get("governed_questions"):
        return f"Rate governor: no data   Stops: {stops}"
    return (f"Pacing wait: {g['pacing_wait_s']} s   Queue wait: {g['gate_wait_s']} s   Rate headers: "
            f"{_pct(g['header_share'])}   Input estimate: {_estimate_text(g['estimation']['input'])}   "
            f"Stops: {stops}   Accounting: {g.get('accounting_model') or '-'} (assumed)")


def render_summary(document) -> str:
    """A plain-text summary (for the console, and for docs/stage-3-agent.md)."""
    s = document["summary"]
    lines = [f"Analyst benchmark: {s['questions']} questions, model {document.get('model') or '-'}, "
             f"{document.get('created_at', '')}",
             f"Statuses: {', '.join(f'{k} {v}' for k, v in s['statuses'].items())}"
             + ("" if s["complete"] else "  (INCOMPLETE: re-run with --resume)"),
             f"Route accuracy: {_pct(s['route_accuracy'])} ("
             + ", ".join(f"{route} {_pct(s['by_expected_route'][route]['accuracy'])}" for route in ROUTES) + ")",
             f"Tool selection: {_pct(s['tool_selection_accuracy'])}   Grounded answers: "
             f"{_pct(s['grounded_answer_rate'])}   Fallback answers: {s['fallback_answers']}",
             f"Figures: {s['figures']['found']} found, {s['figures']['missing']} missing "
             f"(correctness {_pct(s['figures']['correctness'])}); {s['figures']['not_applicable']} not applicable, "
             f"{s['figures']['invalid']} invalid",
             f"Latency: mean {s['latency_seconds']['mean']} s, median {s['latency_seconds']['median']} s, "
             f"max {s['latency_seconds']['max']} s   Tool calls/question: {s['mean_tool_calls']}   "
             f"Model calls/question: {s['mean_model_calls']}",
             f"Tokens: {', '.join(f'{k} {v}' for k, v in s['tokens'].items()) or '-'}",
             f"Model errors: {', '.join(f'{k} {v}' for k, v in s.get('model_errors', {}).items()) or 'none'}   "
             f"Label warnings (non-blocking): {s.get('label_warnings', 0)}",
             f"Provider attempts: {s.get('provider_attempts', 0)}   Retries: {s.get('provider_retries', 0)} "
             f"({', '.join(f'{k} {v}' for k, v in s.get('retry_reasons', {}).items()) or 'none'})   "
             f"Retry wait: {s.get('retry_wait_s', 0.0)} s   Rejected numbers (verification): "
             f"{s.get('rejected_numbers', 0)}",
             _governor_line(s.get("rate_governor") or {}),
             "", f"{'id':4} {'group':15} {'status':29} {'route':6} {'tools':6} {'figures':8} {'secs':>7}"]
    for r in document["records"]:
        applicable = [f for f in r["figures"] if f["status"] in ("found", "missing")]
        figs = f"{sum(f['status'] == 'found' for f in applicable)}/{len(applicable)}" if applicable else "-"
        tools = "-" if r["tools_ok"] is None else ("ok" if r["tools_ok"] else "miss")
        lines.append(f"{r['id']:4} {r['group']:15} {r['status']:29} {'ok' if r['route_ok'] else 'WRONG':6} "
                     f"{tools:6} {figs:8} {r['seconds']:7.2f}")
    return "\n".join(lines)


# ---------- the data check (no model) ----------

def check_questions(ds, doc) -> tuple:
    """Evaluates every expected figure on the dataset without the model. Returns (rows, invalid count)."""
    rows, invalid, cache = [], 0, {}
    for q in doc["questions"]:
        for figure in expected_figures(ds, q, cache):
            invalid += figure["status"] == "invalid"
            rows.append({"id": q["id"], "tool": figure["tool"], "path": figure["path"], "status": figure["status"],
                         "display": figure.get("display"), "reason": figure["reason"]})
    return rows, invalid


def render_check(rows, invalid) -> str:
    lines = [f"{'id':4} {'tool':26} {'path':52} expected value / status"]
    for r in rows:
        shown = r["display"] if r["status"] == "pending" else f"{r['status'].upper()}: {r['reason']}"
        lines.append(f"{r['id']:4} {r['tool']:26} {r['path']:52} {shown}")
    applicable = sum(r["status"] == "pending" for r in rows)
    not_applicable = sum(r["status"] == "not_applicable" for r in rows)
    lines.append(f"\n{len(rows)} expected figures: {applicable} with a value, {not_applicable} not applicable in this "
                 f"data, {invalid} invalid.")
    return "\n".join(lines)


# ---------- command line ----------

def default_output_path() -> Path:
    from core.paths import DATA_DIR
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return DATA_DIR / "analytics" / "fashion_retail" / "agent" / f"benchmark-{stamp}.json"


def _write(path: Path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(document, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


def _parser():
    parser = argparse.ArgumentParser(prog="python -m agents.benchmark",
                                     description="Analyst benchmark. Without --live: check the question file "
                                                 "against the data (no model calls).")
    parser.add_argument("--live", action="store_true", help="run the questions through the Analyst and the model")
    parser.add_argument("--only", help="comma-separated question ids (their parents are added)")
    parser.add_argument("--resume", type=Path, help="an earlier result file: keep its completed questions")
    parser.add_argument("--out", type=Path, help="result file (default data/analytics/fashion_retail/agent/...)")
    parser.add_argument("--pause", type=float, default=2.0, help="seconds between questions (default 2)")
    return parser


def _out(text):
    sys.stdout.buffer.write((text.rstrip() + "\n").encode("utf-8"))
    sys.stdout.flush()


def main(argv=None, ds=None, client=None, model=None) -> int:
    args = _parser().parse_args(argv)
    doc = load_questions()
    if ds is None:
        from analytics.data import load_dataset
        ds = load_dataset("fashion_retail")
    if not args.live:
        if args.only or args.resume or args.out:
            print("--only, --resume and --out need --live", file=sys.stderr)
            return 2
        rows, invalid = check_questions(ds, doc)
        _out(render_check(rows, invalid))
        _out("No model calls were made. Use --live for the benchmark run.")
        return 1 if invalid else 0
    created = None
    previous = None
    if args.resume:
        previous = json.loads(args.resume.read_text(encoding="utf-8")).get("records") or []
    if client is None:
        try:
            from dotenv import load_dotenv

            from agents.llm import load_settings, make_chat_client
            from core.paths import PROJECT_ROOT
            load_dotenv(PROJECT_ROOT / ".env")
            settings = load_settings()
            client, model = make_chat_client(settings), settings.model
            created = client                       # P2-B: closed below; an injected client is not
        except LLMConfigError as error:
            print(f"Configuration error: {error}", file=sys.stderr)
            return 1
    out = args.out or args.resume or default_output_path()
    only = [q.strip() for q in args.only.split(",") if q.strip()] if args.only else None

    def save(record, records):
        _write(out, build_document(records, ds, model, doc=doc))
        line = f"{record['id']}: {record['status']} ({record['seconds']:.1f} s)"
        if record.get("llm_error"):
            line += f" - {unavailable_summary(record['llm_error'])}"
        print(line, file=sys.stderr, flush=True)

    try:
        records = run_benchmark(ds, client, doc, only=only, previous=previous, on_record=save, pause=args.pause)
    except LLMConfigError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 1
    finally:
        close = getattr(created, "close", None)
        if callable(close):
            close()
    document = build_document(records, ds, model, doc=doc)
    _write(out, document)
    _out(render_summary(document))
    _out(f"\nFull results: {out}")
    return 0 if document["summary"]["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
