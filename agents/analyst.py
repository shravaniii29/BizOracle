"""The BizOracle Analyst agent: one LangGraph workflow over the analytics tools (CP 3.4, Agent v0.1).

    python -m agents.analyst "What was net realised revenue in June 2026?"     one question
    python -m agents.analyst                                                  a conversation (type exit to stop)
    options: --json (the full result as JSON), --trace (the steps, on stderr)

Workflow (each box is a graph node; the model is used only in intake, act and compose):

    intake ─┬─ clarify ───────────────────────────────────────────────────────► finalize
            ├─ refuse ────────────────────────────────────────────────────────► finalize
            └─ plan → act ─┬─ execute ─┬─ act (loop, within the limits)
                           │           └─ compose  (plan complete: every planned call succeeded, no error in the
                           │                        latest step)
                           └─ compose → verify ─┬─ finalize               (verified)
                                                ├─ compose                (first failure, with feedback)
                                                └─ fallback → finalize    (second failure)

- intake: deterministic checks first (empty question, SQL or file requests, forecasts, dates outside the data);
  then ONE model call chooses answer / clarify / refuse, lists its assumptions and, for answer, the tool plan
  (T1 package 1: intake and plan were two calls).
- plan: no model call; checks the plan (known tools only, at most MAX_PLAN_STEPS) and builds the act messages.
- execute: every call goes through analytics.tools.call_tool (agents.tools.execute); an identical call is reused,
  not repeated; structured errors go back to the model; after two consecutive errors from one tool the model is
  told to stop using it.
- plan-complete shortcut (T1): after execute, the workflow goes straight to compose, without another act call, only
  when the plan is valid and non-empty, every planned step has its own successful call (counted per tool), and no
  call in the latest step failed or hit the limit. Otherwise the act loop continues exactly as before.
- compose: a short prompt (agents.prompts.compose_messages): data facts, the question, the tool calls and results,
  and the answer rules; no tool schemas or KPI catalogue.
- verify: agents.verify.verify_answer (per-statement grounding, citations, statuses, no causes in Observed).
- fallback: agents.verify.fallback_answer (values formatted by code, or a notice when there are none).
Limits per question: AGENT_MAX_TOOL_CALLS tool calls (default 6), 10 model calls, 120 seconds.

Conversation memory is the list of earlier turns kept by the Analyst object (the last 5): their questions, answers
and results, which a follow-up may cite. Nothing is kept after the process ends.

ONE ANALYST PER CONVERSATION. The history lives only in the instance (`Analyst.history`); there is no module-level
or shared state, and each question builds its own workflow and graph. A server (S1) must therefore create one
Analyst per user conversation, or keep each conversation's history itself and pass it to its own instance, and must
never share one instance across unrelated users or conversations: that would leak one conversation's questions,
answers and results into another. The dataset and the chat client hold no conversation data and may be shared.

Statuses: answered, answered_unverified_fallback, no_verified_answer, clarification_needed, refused,
llm_unavailable, step_limit, error.

Diagnostics (T0): every model call is recorded in the result's `model_calls` list (and streamed as a `model_call`
event): the node, whether tools were offered, the request size in characters, the seconds taken, and either the
token usage (input, output, total, cached input, reasoning, when reported) or the redacted provider error (limit
type, retry-after and so on; see agents.llm.describe_api_error). `usage` stays the sum over the calls.

Provider attempts (P2-A): each question has one AttemptLedger (on its workflow) shared by all its model calls; the
client counts every provider attempt in it before sending, so `provider_attempts` in the result is exact on every
exit path. AGENT_MAX_PROVIDER_ATTEMPTS (default 12, 1-50) caps the attempts per question; MAX_LLM_CALLS still counts
logical model calls only. Each model_calls entry gets `attempts` (bounded entries: n, outcome, status, limit,
seconds, timeout, wait and its source), `retries`, `final` and, when the call stopped before an attempt, `stop`.
The time left in the question (MAX_SECONDS) is passed to the client, which never starts an attempt without enough
time. Each verify event records the numbers the verification rejected (`rejected`, P2-D): bounded, numbers only.

Rate governor (P2-B): each model call passes its node as `purpose` (the output reserve of the token estimate). With
the Groq client, each attempt entry also carries the estimate (est_input, est_reserve, est_features), the pacing and
queue waits, the governor's decision and the allowlisted rate-limit headers of its response; `provider_pacing_s` in
the result is the question's pacing and queue time (never provider attempts). The command line closes a client it
created.

Grounding detail (G1): the result's `grounding` gives, for the last verified draft, every number with the result
and field it matched (`numbers`), and non-blocking `warnings` (label_mismatch). Warnings never change the status,
never fail verification and never trigger a retry.
"""

import os

# One thread for native numeric libraries (before numpy loads), as in the marts command line.
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from typing import TypedDict  # noqa: E402

from agents import prompts  # noqa: E402
from agents.llm import AttemptLedger, LLMConfigError, LLMUnavailable, budget_exhausted  # noqa: E402
from agents.tools import TOOL_NAMES, as_message_content, execute, tool_schemas  # noqa: E402
from agents.verify import (citation_map, data_notes, fallback_answer, feedback, parse_answer,  # noqa: E402
                           render_markdown, verify_answer)
from analytics.grounding import check_grounding  # noqa: E402
from analytics.results import canonical_json  # noqa: E402

AGENT_RESULT_VERSION = 1
DEFAULT_MAX_TOOL_CALLS = 6
MAX_LLM_CALLS = 10
MAX_SECONDS = 120.0
MAX_ERRORS_PER_TOOL = 2
MAX_COMPOSE_ATTEMPTS = 2
HISTORY_TURNS = 5
RECURSION_LIMIT = 80
DEFAULT_MAX_PROVIDER_ATTEMPTS = 12
# P2-D: bounds on the rejected numbers recorded for each verification attempt
REJECT_CODES = ("unsupported_number", "unreliable_value")
MAX_REJECTED_ITEMS, MAX_REJECTED_NUMBERS, MAX_NUMBER_CHARS = 10, 5, 32
_NUMERIC_TOKEN = re.compile(r"^[+\-−]?₹?[+\-−]?\d[\d.,]*%?$")
_SECTIONS = ("observed", "hypotheses", "recommendations")

ANSWERED, FALLBACK, NO_ANSWER = "answered", "answered_unverified_fallback", "no_verified_answer"
CLARIFY, REFUSED, UNAVAILABLE, STEP_LIMIT, ERROR = (
    "clarification_needed", "refused", "llm_unavailable", "step_limit", "error")

_SQL = re.compile(r"\b(sql|select\s+.+\s+from|drop\s+table|database|raw\s+data|csv|parquet|file|files|"
                  r"ground[\s_-]*truth|answer[\s_-]*key)\b", re.IGNORECASE)
_FORECAST = re.compile(r"\b(forecast\w*|predict\w*|projection\w*|will\s+.+\s+next|next\s+(month|week|quarter|year))\b",
                       re.IGNORECASE)
_OUTSIDE = re.compile(r"\b(july|august|september|october|november|december|20(?!26)\d\d)\b", re.IGNORECASE)

REFUSALS = {
    "empty": "Please ask a question about the Fashion Retail business.",
    "access": "I can only answer through the analytics tools; I have no SQL, database, file or raw-data access.",
    "forecast": "Forecasting is not available yet (it arrives with the forecasting model). I can show how a KPI "
                "moved over the data window instead.",
    "scope": "That is outside what the Fashion Retail analytics tools can measure.",
}
SUGGESTIONS = ("What was net realised revenue in June 2026?", "Which categories had the highest refunds in May 2026?",
               "How did net sales change from May to June 2026, by category?")
OUTSIDE_WINDOW = "The data covers {start} to {end}. Which period inside it should I use?"


class AnalystState(TypedDict, total=False):
    question: str
    history: list
    route: str
    assumptions: list
    clarification: dict
    refusal: str
    plan: list
    plan_valid: bool
    batch_errors: int
    compose_messages: list
    messages: list
    pending: list
    tool_calls: list
    results: list
    cache: dict
    error_streak: dict
    steps: int
    llm_calls: int
    attempts: int
    draft: str
    verification: dict
    answer: dict
    status: str
    notice: str
    usage: dict
    model_calls: list
    trace: list
    started: float


# ---------- helpers ----------

def _numbers_free(text: str) -> bool:
    """True if text states no figure (used for model text that is not verified against results)."""
    return not check_grounding(text or "", [])["unmatched"]


def _request_chars(messages, tools) -> int:
    """The size of a model request in characters (message texts, tool calls and tool schemas), for comparing prompt
    sizes offline; tokens come from the provider."""
    size = sum(len(m.get("content") or "") + (len(json.dumps(m["tool_calls"], ensure_ascii=False))
                                              if m.get("tool_calls") else 0) for m in messages)
    return size + (len(json.dumps(tools, ensure_ascii=False)) if tools else 0)


def _rejected_numbers(problems) -> tuple:
    """P2-D: the numbers a verification attempt rejected, bounded and numbers only: at most MAX_REJECTED_ITEMS
    entries {code, section, item, numbers}, each with at most MAX_REJECTED_NUMBERS strings of at most
    MAX_NUMBER_CHARS characters that look like a number token (anything else becomes "[non-numeric]"). No draft
    text. Returns (entries, truncated). Never raises."""
    rejected, truncated = [], False
    try:
        for problem in problems or []:
            if not isinstance(problem, dict) or problem.get("code") not in REJECT_CODES:
                continue
            if len(rejected) >= MAX_REJECTED_ITEMS:
                truncated = True
                break
            detail = problem.get("detail") if isinstance(problem.get("detail"), list) else []
            truncated = truncated or len(detail) > MAX_REJECTED_NUMBERS
            numbers = []
            for token in detail[:MAX_REJECTED_NUMBERS]:
                token = token if isinstance(token, str) else ""
                numbers.append(token if len(token) <= MAX_NUMBER_CHARS and _NUMERIC_TOKEN.match(token)
                               else "[non-numeric]")
            item = problem.get("item")
            rejected.append({"code": problem["code"],
                             "section": problem.get("section") if problem.get("section") in _SECTIONS else None,
                             "item": item if isinstance(item, int) and not isinstance(item, bool)
                             and 0 <= item <= 99 else None,
                             "numbers": numbers})
    except Exception:                                     # noqa: BLE001 - diagnostics must not break verification
        return [], True
    return rejected, truncated


def _parse_plan(raw) -> tuple:
    """The plan steps from the intake reply: known tools only, at most MAX_PLAN_STEPS. The plan is valid (eligible
    for the plan-complete shortcut) only if it is a non-empty list in which every step was kept unchanged. A step
    whose tool is not a string naming a known tool (a list, dict, number, null, bool, unknown name) is dropped, which
    makes the plan invalid; the string check comes first, so no value can raise (e.g. an unhashable list)."""
    if not isinstance(raw, list):
        return [], False
    steps = [{"step": str(s.get("step", ""))[:200], "tool": s["tool"]}
             for s in raw if isinstance(s, dict) and isinstance(s.get("tool"), str) and s["tool"] in TOOL_NAMES]
    valid = bool(raw) and len(steps) == len(raw) and len(steps) <= prompts.MAX_PLAN_STEPS
    return steps[:prompts.MAX_PLAN_STEPS], valid


def _plan_complete(state) -> bool:
    """The plan-complete shortcut (T1): a valid plan, no failed or limited call in the latest step, and every
    planned step matched by its own successful call (distinct successful calls counted per tool)."""
    plan = state.get("plan") or []
    if not plan or not state.get("plan_valid") or state.get("batch_errors", 0):
        return False
    needed = Counter(step["tool"] for step in plan)
    done = Counter(name for name, _ in {(c["name"], c["tool_id"]) for c in state.get("tool_calls") or []
                                        if c.get("ok") and c.get("tool_id")})
    return all(done[tool] >= count for tool, count in needed.items())


def _add_usage(state, reply) -> dict:
    usage = dict(state.get("usage") or {})
    for key, value in (reply.usage or {}).items():
        if isinstance(value, (int, float)):
            usage[key] = usage.get(key, 0) + value
    return usage


class _Workflow:
    """The graph's nodes and routers, bound to one dataset, one chat client and the limits."""

    def __init__(self, ds, client, max_tool_calls=None, emit=None, clock=time.monotonic,
                 max_provider_attempts=None):
        self.ds, self.client, self.clock = ds, client, clock
        self.max_tool_calls = max_tool_calls or DEFAULT_MAX_TOOL_CALLS
        self.emit = emit or (lambda event: None)
        cap = DEFAULT_MAX_PROVIDER_ATTEMPTS if max_provider_attempts is None else max_provider_attempts
        self.ledger = AttemptLedger(_check_attempt_cap(cap))          # this question only

    # ----- shared -----

    def _event(self, state, kind, **data) -> list:
        event = {"step": kind, "t": round(self.clock() - state["started"], 3), **data}
        self.emit(event)
        return list(state.get("trace") or []) + [event]

    def _out_of_time(self, state) -> bool:
        return self.clock() - state["started"] > MAX_SECONDS

    def _llm(self, state, messages, tools=None, node=""):
        """One model call. Returns (reply, updates); LLMUnavailable becomes the llm_unavailable status. The call is
        recorded in model_calls (usage, or the provider's redacted error) and streamed as a model_call event."""
        calls = list(state.get("model_calls") or [])
        record = {"call": len(calls) + 1, "node": node, "tools_offered": bool(tools),
                  "request_chars": _request_chars(messages, tools)}
        updates = {"llm_calls": state.get("llm_calls", 0) + 1}
        started = self.clock()
        first = len(self.ledger.log)
        time_left = MAX_SECONDS - (started - state["started"])
        try:
            if self.ledger.used >= self.ledger.cap:            # the question's provider attempts are used up
                self.ledger.stop("attempt_budget", cap=self.ledger.cap)
                raise budget_exhausted(self.ledger)
            reply = self.client.chat(messages, tools=tools, time_left=time_left, ledger=self.ledger, purpose=node)
        except LLMUnavailable as error:
            details = dict(getattr(error, "details", None) or {}) or {"error_type": "LLMUnavailable",
                                                                         "message": str(error)}
            record.update(ok=False, seconds=round(self.clock() - started, 3), error=details,
                          **self._attempt_fields(first, details.get("kind") or "unavailable", state))
            updates.update(status=UNAVAILABLE, model_calls=calls + [record],
                           notice=f"The language model is unavailable ({error}). No answer was produced; please "
                                  "try again later.")
            self.emit({"step": "model_call", "t": round(self.clock() - state["started"], 3), **record})
            return None, updates
        record.update(ok=True, seconds=round(self.clock() - started, 3), usage=dict(reply.usage or {}),
                      tool_calls=len(reply.tool_calls), **self._attempt_fields(first, "ok", state))
        updates.update(usage=_add_usage(state, reply), model_calls=calls + [record])
        self.emit({"step": "model_call", "t": round(self.clock() - state["started"], 3), **record})
        return reply, updates

    def _attempt_fields(self, first, final, state) -> dict:
        """This call's provider attempts from the question's ledger (entries since `first`), streamed as
        model_attempt events. Never raises: diagnostics must not break the workflow."""
        try:
            entries = self.ledger.log[first:]
            attempts = [{k: v for k, v in e.items() if k != "type"} for e in entries if e.get("type") == "attempt"]
            stops = [{k: v for k, v in e.items() if k != "type"} for e in entries if e.get("type") == "stop"]
            for attempt in attempts:
                self.emit({"step": "model_attempt", "t": round(self.clock() - state["started"], 3), **attempt})
            out = {"attempts": attempts, "retries": max(0, len(attempts) - 1), "final": final}
            if stops:
                out["stop"] = stops[-1]
            return out
        except Exception as failure:                      # noqa: BLE001
            return {"attempts": [], "retries": 0, "final": final, "diagnostics_error": type(failure).__name__}

    # ----- nodes -----

    def intake(self, state):
        question = (state.get("question") or "").strip()
        base = {"route": None, "assumptions": [], "plan": [], "messages": [], "pending": [], "tool_calls": [],
                "cache": {}, "error_streak": {}, "steps": 0, "llm_calls": 0, "attempts": 0, "draft": "",
                "verification": {}, "answer": {}, "status": "", "notice": "", "usage": {}, "model_calls": [],
                "plan_valid": False, "batch_errors": 0, "compose_messages": []}
        results = [r for turn in (state.get("history") or []) for r in turn.get("results", [])]
        base["results"] = list({r["tool_id"]: r for r in results}.values())
        state = {**state, **base}
        reason = ("empty" if not question else "access" if _SQL.search(question)
                  else "forecast" if _FORECAST.search(question) else None)
        if reason:
            return {**base, "route": "refuse", "refusal": REFUSALS[reason],
                    "trace": self._event(state, "intake", route="refuse", rule=reason)}
        if _OUTSIDE.search(question):
            window = self.ds.window
            text = OUTSIDE_WINDOW.format(start=window[0].isoformat(), end=window[1].isoformat())
            return {**base, "route": "clarify", "clarification": {"question": text, "options": []},
                    "trace": self._event(state, "intake", route="clarify", rule="outside_window")}
        reply, updates = self._llm(state, prompts.intake_messages(
            self.ds, question, prompts.history_text(state.get("history") or [])), node="intake")
        if reply is None:
            return {**base, **updates, "trace": self._event(state, "intake", route="unavailable")}
        parsed = prompts.parse_json_object(reply.content) or {}
        route = parsed.get("route") if parsed.get("route") in ("answer", "clarify", "refuse") else "answer"
        assumptions = [a for a in parsed.get("assumptions") or [] if isinstance(a, str) and a.strip()]
        out = {**base, **updates, "route": route, "assumptions": assumptions}
        if route == "clarify":
            out["clarification"] = parsed.get("clarification") if isinstance(parsed.get("clarification"), dict) \
                else {}
        if route == "refuse":
            out["refusal"] = str(parsed.get("refusal_reason") or "")
        if route == "answer":
            out["plan"], out["plan_valid"] = _parse_plan(parsed.get("plan"))
        out["trace"] = self._event(state, "intake", route=route, assumptions=assumptions)
        return out

    def clarify(self, state):
        raw = state.get("clarification") or {}
        question = raw.get("question") if isinstance(raw.get("question"), str) else ""
        options = [o for o in raw.get("options") or [] if isinstance(o, str)][:4]
        if not question or not _numbers_free(question) or not all(_numbers_free(o) for o in options):
            question, options = "Could you say which measure and which period you mean?", []
        lines = [question] + [f"- {o}" for o in options]
        return {"status": CLARIFY, "notice": "\n".join(lines),
                "trace": self._event(state, "clarify", question=question, options=options)}

    def refuse(self, state):
        reason = state.get("refusal") or ""
        if reason not in REFUSALS.values():
            reason = REFUSALS["scope"] + (f" ({reason})" if reason and _numbers_free(reason) else "")
        notice = reason + "\nYou could ask, for example:\n" + "\n".join(f"- {s}" for s in SUGGESTIONS)
        return {"status": REFUSED, "notice": notice, "trace": self._event(state, "refuse", reason=reason)}

    def plan(self, state):
        """No model call (T1): the plan came from intake; build the act messages from it."""
        steps = state.get("plan") or []
        messages = prompts.act_messages(self.ds, state["question"], state.get("assumptions") or [], steps,
                                        prompts.history_text(state.get("history") or []))
        return {"messages": messages,
                "trace": self._event(state, "plan", plan=steps, complete_plan=bool(state.get("plan_valid")))}

    def act(self, state):
        reply, updates = self._llm(state, state["messages"], tools=tool_schemas(), node="act")
        if reply is None:
            return {**updates, "pending": [], "trace": self._event(state, "act", ok=False)}
        calls = [{"id": c.id, "name": c.name, "args": c.args} for c in reply.tool_calls]
        messages = list(state["messages"]) + [{"role": "assistant", "content": reply.content or "",
                                               "tool_calls": calls}]
        return {**updates, "pending": calls, "messages": messages,
                "trace": self._event(state, "act", tool_calls=[{"name": c["name"], "args": c["args"]}
                                                                for c in calls])}

    def execute(self, state):
        messages, records = list(state["messages"]), list(state.get("tool_calls") or [])
        results, cache = list(state.get("results") or []), dict(state.get("cache") or {})
        streak, steps = dict(state.get("error_streak") or {}), state.get("steps", 0)
        trace = list(state.get("trace") or [])
        batch_errors = 0
        for call in state.get("pending") or []:
            key = canonical_json({"name": call["name"], "args": call["args"]})
            started = self.clock()
            if key in cache:
                envelope, executed = cache[key], False
            elif steps >= self.max_tool_calls:
                envelope = {"ok": False, "tool": call["name"], "error": {
                    "type": "limit", "parameter": None,
                    "message": f"tool call limit ({self.max_tool_calls}) reached; answer with the evidence you have"}}
                executed = False
            else:
                envelope, executed = execute(self.ds, call["name"], call["args"]), True
                steps += 1
                if envelope.get("ok"):
                    cache[key] = envelope
            content = as_message_content(envelope)
            if not envelope.get("ok") and executed:
                streak[call["name"]] = streak.get(call["name"], 0) + 1
                if streak[call["name"]] >= MAX_ERRORS_PER_TOOL:
                    content += (f"\nThis tool has failed {MAX_ERRORS_PER_TOOL} times in a row: do not call "
                                f"{call['name']} again for this question.")
            elif envelope.get("ok"):
                streak[call["name"]] = 0
                if envelope["tool_id"] not in {r["tool_id"] for r in results}:
                    results.append(envelope)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
            record = {"name": call["name"], "args": call["args"], "ok": bool(envelope.get("ok")),
                      "executed": executed, "tool_id": envelope.get("tool_id"),
                      "error": (envelope.get("error") or {}).get("type"),
                      "seconds": round(self.clock() - started, 3)}
            records.append(record)
            batch_errors += not record["ok"]
            event = {"step": "tool", "t": round(self.clock() - state["started"], 3), **record}
            self.emit(event)
            trace.append(event)
        return {"messages": messages, "tool_calls": records, "results": results, "cache": cache,
                "error_streak": streak, "steps": steps, "pending": [], "trace": trace, "batch_errors": batch_errors}

    def compose(self, state):
        """The answer, from the short compose prompt (T1): the act conversation's tool calls and results are
        carried over (with their IDs), the act system prompt, catalogue and tool schemas are not. A retry adds the
        draft and the verification feedback to the same short prompt."""
        if state.get("attempts", 0) == 0:
            messages = prompts.compose_messages(self.ds, state["question"], state.get("assumptions") or [],
                                                prompts.history_text(state.get("history") or []),
                                                list(state.get("messages") or [])[2:])
        else:
            messages = list(state["compose_messages"]) + [
                {"role": "assistant", "content": state.get("draft", "")},
                {"role": "user", "content": state["verification"]["feedback"]}]
        reply, updates = self._llm(state, messages, node="compose")
        if reply is None:
            return {**updates, "trace": self._event(state, "compose", ok=False)}
        return {**updates, "compose_messages": messages, "draft": reply.content or "",
                "attempts": state.get("attempts", 0) + 1,
                "trace": self._event(state, "compose", attempt=state.get("attempts", 0) + 1)}

    def verify(self, state):
        answer, problems = parse_answer(state.get("draft", ""))
        report = verify_answer(answer, state.get("results") or [], problems)
        report["feedback"] = feedback(report) if not report["passed"] else ""
        rejected, truncated = _rejected_numbers(report["problems"])
        out = {"verification": report,
               "trace": self._event(state, "verify", passed=report["passed"],
                                    problems=[p["code"] for p in report["problems"]],
                                    rejected=rejected, rejected_truncated=truncated)}
        if report["passed"]:
            out.update(answer=answer, status=ANSWERED)
        return out

    def fallback(self, state):
        answer = fallback_answer(state.get("results") or [])
        status = FALLBACK if answer["observed"] else NO_ANSWER
        return {"answer": answer, "status": status, "trace": self._event(state, "fallback", status=status)}

    def finalize(self, state):
        status = state.get("status") or STEP_LIMIT
        return {"status": status, "trace": self._event(state, "finalize", status=status)}

    # ----- routers -----

    def after_intake(self, state):
        if state.get("status") == UNAVAILABLE:
            return "finalize"
        return {"clarify": "clarify", "refuse": "refuse"}.get(state.get("route"), "plan")

    def after_plan(self, state):
        return "finalize" if state.get("status") == UNAVAILABLE else "act"

    def _budget_for_compose(self, state) -> bool:
        return state.get("llm_calls", 0) < MAX_LLM_CALLS

    def after_act(self, state):
        if state.get("status") == UNAVAILABLE:
            return "finalize"
        if state.get("pending"):                        # execute answers calls past the limit with a limit error
            return "execute"
        return self._to_compose(state, limited=False)

    def after_execute(self, state):
        if _plan_complete(state):                       # T1: no extra act call when the plan is done
            return self._to_compose(state, limited=False)
        if state.get("steps", 0) < self.max_tool_calls and not self._out_of_time(state) \
                and state.get("llm_calls", 0) < MAX_LLM_CALLS - 1:
            return "act"
        return self._to_compose(state, limited=True)

    def _to_compose(self, state, limited):
        if not state.get("results"):
            # nothing to cite: a limit was reached (step_limit), or the model stopped without evidence (fallback
            # gives the no-verified-answer notice)
            return "finalize" if limited else "fallback"
        return "compose" if self._budget_for_compose(state) else "fallback"

    def after_compose(self, state):
        return "finalize" if state.get("status") == UNAVAILABLE else "verify"

    def after_verify(self, state):
        if state.get("status") == ANSWERED:
            return "finalize"
        if state.get("attempts", 0) < MAX_COMPOSE_ATTEMPTS and self._budget_for_compose(state) \
                and not self._out_of_time(state):
            return "compose"
        return "fallback"


def build_graph(workflow: _Workflow):
    """The compiled LangGraph state graph."""
    from langgraph.graph import END, START, StateGraph
    graph = StateGraph(AnalystState)
    for name in ("intake", "clarify", "refuse", "plan", "act", "execute", "compose", "verify", "fallback",
                 "finalize"):
        graph.add_node(name, getattr(workflow, name))
    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", workflow.after_intake,
                                {"clarify": "clarify", "refuse": "refuse", "plan": "plan", "finalize": "finalize"})
    graph.add_edge("clarify", "finalize")
    graph.add_edge("refuse", "finalize")
    graph.add_conditional_edges("plan", workflow.after_plan, {"act": "act", "finalize": "finalize"})
    graph.add_conditional_edges("act", workflow.after_act, {"execute": "execute", "compose": "compose",
                                                            "fallback": "fallback", "finalize": "finalize"})
    graph.add_conditional_edges("execute", workflow.after_execute, {"act": "act", "compose": "compose",
                                                                    "fallback": "fallback", "finalize": "finalize"})
    graph.add_conditional_edges("compose", workflow.after_compose, {"verify": "verify", "finalize": "finalize"})
    graph.add_conditional_edges("verify", workflow.after_verify, {"finalize": "finalize", "compose": "compose",
                                                                  "fallback": "fallback"})
    graph.add_edge("fallback", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


# ---------- the result ----------

def build_result(state: dict) -> dict:
    """The AnalystResult: JSON-safe, for the CLI now and the API later."""
    status = state.get("status") or STEP_LIMIT
    answer = state.get("answer") or {}
    results = state.get("results") or []
    if status in (ANSWERED, FALLBACK):
        cited = list((state.get("verification") or {}).get("cited_ids") or []) if status == ANSWERED else \
            [c for item in answer.get("observed", []) for c in item["citations"]]
        notes = data_notes(results, cited)
        status_line = None if status == ANSWERED else "Unverified: showing tool values only."
        markdown = render_markdown(answer, notes, status_line)
    else:
        cited, notes = [], []
        notice = state.get("notice") or ""
        if status == NO_ANSWER:
            notice = answer.get("notice", "")
        elif status == STEP_LIMIT and not notice:
            notice = "No usable evidence could be gathered within the limits for this question."
        markdown = notice.strip() + "\n"
    verification = state.get("verification") or {}
    return {
        "agent_result_version": AGENT_RESULT_VERSION,
        "question": state.get("question", ""),
        "status": status,
        "answer": answer if status in (ANSWERED, FALLBACK, NO_ANSWER) else {},
        "markdown": markdown,
        "citations": citation_map(results, cited),
        "data_notes": notes,
        "assumptions": state.get("assumptions") or [],
        "plan": state.get("plan") or [],
        "tool_calls": state.get("tool_calls") or [],
        "verification": {"passed": verification.get("passed"),
                         "problems": [p["code"] for p in verification.get("problems", [])],
                         "attempts": state.get("attempts", 0)},
        "grounding": {"numbers": verification.get("grounding") or [],
                      "warnings": verification.get("warnings") or []},
        "usage": state.get("usage") or {},
        "model_calls": state.get("model_calls") or [],
        "trace": state.get("trace") or [],
    }


def _check_attempt_cap(value) -> int:
    """An explicitly supplied provider-attempt cap: an integer from 1 to 50. Zero, negatives, booleans and
    non-integers are rejected (never replaced by the default)."""
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 50:
        raise ValueError(f"max_provider_attempts must be an integer from 1 to 50, got {value!r}")
    return value


def _provider_attempt_cap() -> int:
    """AGENT_MAX_PROVIDER_ATTEMPTS: an integer from 1 to 50 (default 12); anything else is a configuration error."""
    raw = os.environ.get("AGENT_MAX_PROVIDER_ATTEMPTS", "").strip()
    if not raw:
        return DEFAULT_MAX_PROVIDER_ATTEMPTS
    if not raw.isdigit() or not 1 <= int(raw) <= 50:
        raise LLMConfigError(f"AGENT_MAX_PROVIDER_ATTEMPTS must be an integer from 1 to 50, got {raw!r}")
    return int(raw)


class Analyst:
    """One conversation with the Analyst. `ask` answers a question; the last 5 answered turns are kept in this
    instance so follow-ups can refer to (and cite) earlier results.

    Use one instance per user conversation and never share an instance between conversations (see the module
    docstring): the history is per instance, so sharing one would leak conversation history between users."""

    def __init__(self, ds, client, max_tool_calls=None, *, max_provider_attempts=None, clock=None):
        self.ds, self.client = ds, client
        env = os.environ.get("AGENT_MAX_TOOL_CALLS", "").strip()
        self.max_tool_calls = max_tool_calls or (int(env) if env.isdigit() and 1 <= int(env) <= 20 else None)
        self.max_provider_attempts = (_provider_attempt_cap() if max_provider_attempts is None
                                      else _check_attempt_cap(max_provider_attempts))
        self.clock = clock or time.monotonic
        self.history = []

    def ask(self, question: str, on_event=None) -> dict:
        workflow = _Workflow(self.ds, self.client, self.max_tool_calls, emit=on_event, clock=self.clock,
                             max_provider_attempts=self.max_provider_attempts)
        graph = build_graph(workflow)
        state = {"question": question, "history": list(self.history), "trace": [], "started": workflow.clock()}
        try:
            final = graph.invoke(state, config={"recursion_limit": RECURSION_LIMIT})
        except LLMConfigError:
            raise
        except Exception as error:                     # a bug, reported as such and never as an answer
            final = {**state, "status": ERROR, "notice": f"The Analyst stopped with an internal error "
                                                         f"({type(error).__name__}). No answer was produced."}
            final["trace"] = list(state["trace"]) + [{"step": "error", "error": type(error).__name__}]
        result = build_result(final)
        # from the question's ledger, so exact even when an exception unwound the graph
        result["provider_attempts"] = workflow.ledger.used
        result["provider_wait_s"] = round(workflow.ledger.wait_s, 3)
        result["provider_pacing_s"] = round(getattr(workflow.ledger, "pacing_s", 0.0), 3)   # P2-B: pacing and queue
        if result["status"] in (ANSWERED, FALLBACK):
            self.history = (self.history + [{"question": question, "markdown": result["markdown"],
                                             "results": final.get("results") or []}])[-HISTORY_TURNS:]
        return result


# ---------- command line ----------

def _parser():
    parser = argparse.ArgumentParser(prog="python -m agents.analyst",
                                     description="Ask the BizOracle Analyst a question about the Fashion Retail data.")
    parser.add_argument("question", nargs="?", help="the question (omit it for a conversation)")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--trace", action="store_true", help="print each step on stderr")
    return parser


def _print_result(result, as_json):
    out = json.dumps(result, ensure_ascii=False, indent=2, default=str) if as_json else result["markdown"]
    sys.stdout.buffer.write((out.rstrip() + "\n").encode("utf-8"))
    sys.stdout.flush()


def main(argv=None, ds=None, client=None) -> int:
    args = _parser().parse_args(argv)
    created = []                                   # P2-B: a client made here is closed here; an injected one is not
    try:
        return _run(args, ds, client, created)
    finally:
        for made in created:
            close = getattr(made, "close", None)
            if callable(close):
                close()


def _run(args, ds, client, created) -> int:
    try:
        if client is None:
            from dotenv import load_dotenv

            from agents.llm import load_settings, make_chat_client
            from core.paths import PROJECT_ROOT
            load_dotenv(PROJECT_ROOT / ".env")
            client = make_chat_client(load_settings())
            created.append(client)
        if ds is None:
            from analytics.data import load_dataset
            ds = load_dataset("fashion_retail")
    except LLMConfigError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 1
    analyst = Analyst(ds, client)
    on_event = (lambda e: print(f"[{e['t']:7.2f}s] {e['step']}: "
                                f"{json.dumps({k: v for k, v in e.items() if k not in ('step', 't')}, default=str)}",
                                file=sys.stderr, flush=True)) if args.trace else None
    questions = [args.question] if args.question else None
    code = 0
    while True:
        if questions is not None:
            if not questions:
                break
            question = questions.pop(0)
        else:
            try:
                question = input("\nQuestion (or exit): ").strip()
            except EOFError:
                break
            if question.lower() in ("exit", "quit", ""):
                break
        try:
            result = analyst.ask(question, on_event=on_event)
        except LLMConfigError as error:
            print(f"Configuration error: {error}", file=sys.stderr)
            return 1
        _print_result(result, args.json)
        code = 1 if result["status"] in (UNAVAILABLE, ERROR) else 0
    return code


if __name__ == "__main__":
    sys.exit(main())
