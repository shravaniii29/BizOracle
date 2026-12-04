# BizOracle — Stage 3 Analyst agent, Agent v0.1 (CP 3.4)

Reference for `agents/`: one LangGraph **Analyst** agent that answers questions about the Fashion Retail data using
the CP 3.3 analytics tools only. The LLM chooses tools and writes the text; **every number comes from a tool result**
and is checked by a deterministic verifier before an answer is returned. Scope and decisions are in
`stage-3-roadmap.md` (CP 3.4, R-2, R-5, R-11); the tools are in `stage-3-tools.md`.

## 1. Running it

```
python -m agents.analyst "What was net realised revenue in June 2026?"   one question
python -m agents.analyst                                                a conversation (type exit to stop)
    --json   the full result as JSON        --trace   each step on stderr

python -m agents.benchmark                     data check of the 25 questions (no model calls)
python -m agents.benchmark --live [--only q01] [--resume FILE] [--out FILE] [--pause SECONDS]
```

- **Settings** come from `.env` (template: `.env.example`).
  - Required: `GROQ_API_KEY` and `LLM_MODEL` (currently `openai/gpt-oss-120b`).
  - Optional: model, retry and rate-governor settings with validated ranges (§5, §6). An invalid value stops with
    `LLMConfigError`, which names the variable and never its value.
- **Provider:** Groq through `langchain-groq` (R-2), on the **free tier**: for gpt-oss-120b, 30 requests per minute
  (RPM), 1,000 requests per day (RPD), 8,000 tokens per minute (TPM) and 200,000 tokens per day (TPD).
- **Benchmark results** are written to `data/analytics/fashion_retail/agent/` (git-ignored) after every question,
  so an interrupted run can resume.

## 2. Architecture

```
intake ─┬─ clarify ───────────────────────────────────────────────► finalize
        ├─ refuse ────────────────────────────────────────────────► finalize
        └─ plan → act ─┬─ execute ─┬─ act (loop, within the limits)
                       │           └─ compose (plan complete)
                       └─ compose → verify ─┬─ finalize             (verified)
                                            ├─ compose              (one retry, with feedback)
                                            └─ fallback → finalize  (second failure)
```

| Node | What it does | Model call |
|---|---|---|
| intake | Deterministic checks first: empty question, SQL or file requests, forecasts, dates outside the data. Then one model call returns the route (answer / clarify / refuse), assumptions and a tool plan | yes |
| plan | Checks the plan (known tools only, limited length) and builds the act messages | no |
| act | The model calls tools, with the tool schemas and KPI catalogue | yes |
| execute | Runs each call through `analytics.tools.call_tool`. Identical calls are reused; structured errors go back to the model; after two consecutive errors from one tool the model is told to stop using it | no |
| compose | Writes the answer from a short prompt: data facts, question, tool calls and results, answer rules | yes |
| verify | `agents.verify.verify_answer`: per-statement grounding, citations, no causes stated as facts in Observed | no |
| fallback | A code-formatted answer from the results, or a notice when there are none | no |

**Answers** have three sections:
- **Observed:** facts, each citing a `result_id`;
- **Hypotheses**;
- **Recommendations.**

The result also carries:
- `grounding` (G1): every number with the result and field it matched, plus non-blocking `label_mismatch` warnings;
- the step `trace`;
- `model_calls` (T0): per call, the node, request size, seconds, token usage or the redacted provider error, and
  its provider attempts.

**Statuses:**

| Status | Meaning |
|---|---|
| `answered` | a verified answer |
| `answered_unverified_fallback` | the verifier failed twice; the code-formatted fallback is returned |
| `no_verified_answer` | no verified answer and no usable results |
| `clarification_needed` | the question is ambiguous |
| `refused` | out of scope |
| `llm_unavailable` | the model couldn't be reached |
| `step_limit` | a per-question limit was hit |
| `error` | an internal bug, reported as such and never as an answer |

**Limits per question:**

| Limit | Value |
|---|---|
| Tool calls | 6 (`AGENT_MAX_TOOL_CALLS`) |
| Logical model calls | 10 |
| Time | 120 s |
| Provider attempts | 12 (`AGENT_MAX_PROVIDER_ATTEMPTS`, 1–50) |
| Graph recursion | 80 |

**Memory:**
- The last 5 turns of a conversation live in one `Analyst` instance.
- **One Analyst per user conversation.** A server must never share an instance across conversations.
- The dataset and the chat client hold no conversation data and may be shared.

**Isolation:** tools only. No SQL, no file access, no answer key.

## 3. How the work was optimised (T0, G1, T1 package 1)

| q01 (single KPI, live) | Model calls | Input tokens | Output tokens | Total tokens | Latency |
|---|---|---|---|---|---|
| Before T1 (`…175647`) | 5 | 10,622 | 1,077 | 11,699 | 28.03 s |
| After T1 package 1 (`…203930`, with one verification retry) | 4 | 6,972 | 2,245 | 9,217 | 8.93 s |
| After P2-A (`…220327`) | 3 | — | — | 6,443 | 7.05 s |

What changed:
- **T1** merged intake and plan into one call, slimmed the compose prompt, and skips the second act call when the
  plan is complete.
- **T0** added the per-call diagnostics.
- **G1** made grounding visible per number, rejected unreliable values in every section, and added the label
  warning (warning only).

## 4. Model access and retries (`agents/llm.py`, P2-A)

- `GroqChatClient` makes the provider attempts itself. ChatGroq's own retries are off (`max_retries=0`), so every
  attempt and wait is visible.
- **Classification:**
  - retried: rate limits (TPM, RPM, unnamed), 408/409/5xx, timeouts, network errors;
  - never retried: daily limits, 413 or context overflow, 400/422, invalid responses, configuration errors
    (401/403/404);
  - `x-should-retry: false` turns a retry off;
  - unknown exceptions propagate unchanged.
- **Waits:** the provider's own value is used exactly and never shortened. The order is `retry-after-ms`,
  `retry-after`, "try again in", then reset-tokens for TPM. Otherwise bounded exponential backoff with jitter.
- **Limits:**
  - a wait longer than `AGENT_MAX_WAIT_SECONDS` (60) or than the time left stops the call with a diagnostic;
  - each attempt's timeout is `min(LLM_TIMEOUT_SECONDS, time left)`;
  - no attempt starts with less than 5 s left.
- **Every attempt is counted before it is sent** in the question's `AttemptLedger`, so `provider_attempts` is exact
  on every exit path.
- **Diagnostics are redacted:** the API key, any `gsk_` key, organisation ids and bearer tokens never reach a
  message, trace or result file.

## 5. Rate governor (`agents/rate_governor.py`, `agents/token_estimate.py`, P2-B)

**Purpose:** send requests at a pace the free tier allows, using Groq's own headers where available. Requests go out
one at a time, in order, and a 429 is respected by every waiting request.

**Components** (one of each per `GroqChatClient`, shared by every question and benchmark run that uses that client):
- **Managed HTTP client:** a `groq.DefaultHttpxClient` handed to ChatGroq.
  - Its response hook reads only the allowlisted rate-limit headers and the status code. It never reads the request,
    its headers (Authorization) or any body. The headers are `x-ratelimit-{limit,remaining,reset}-requests`
    (requests per day), `x-ratelimit-{limit,remaining,reset}-tokens` (tokens per minute), `retry-after` and
    `retry-after-ms`.
  - Close it with `close()` or a `with` block. The command line and the benchmark close clients they create.
- **Token estimate:** `ceil(text/3.0 + schema/6.0 + tool_calls/3.0 + 4·messages + 8)` input tokens, plus an output
  reserve of 400 (intake), 300 (act), 1,500 (compose) or 1,000 (other). The request is planned as their sum. No
  `max_tokens` is sent.
- **RateGovernor:** token and request pacing, the admission gate and 429 blocking, all under **one lock**.

**Planning:**
- `L = min(LLM_TPM_LIMIT, header limit-tokens)`, so a higher limit is never assumed.
- **Safety is applied once:** usable tokens are `raw − (1 − safety)·L`; requests per minute are capped at
  `floor(safety·rpm)` in a local 60 s log.
- **Raw capacity** comes from a fresh header snapshot (no older than `min(LLM_HEADER_MAX_AGE_SECONDS, reset-tokens)`)
  as `min(L, remaining + age·L/60)` minus tokens reserved since. Otherwise it comes from the local bucket (capacity
  L, refilled at L/60 per second, re-anchored to every fresh snapshot).

**Size bands** (with L = 8,000 and safety 0.9):

| Band | Condition | Rule |
|---|---|---|
| Normal | need ≤ 7,200 | sent when usable capacity covers it |
| Oversized | 7,200 < need ≤ 8,000 | sent only when raw capacity covers it, no other ticket is open and no other oversized request is active |
| Above the limit | need > 8,000 | refused without sending (`exceeds_rate_capacity`) |

**Each provider attempt:**
1. **Open a ticket.** The ticket number, token reservation and queue place are assigned in one critical section.
   Every check happens before anything changes. A refusal makes no provider attempt: `daily_limit`,
   `exceeds_rate_capacity`, or `pacing_exceeds_budget` for a wait longer than `AGENT_MAX_PACING_WAIT_SECONDS` or past
   the question's deadline.
2. **Wait for its turn.** The ticket must be the head of the queue with no 429 block, no pending block, no daily
   block, enough capacity and room in the requests-per-minute plan. Sleeps happen outside the lock, and the ticket
   keeps its place.
3. **Send.** P2-A's deadline and cap checks run again, the attempt is counted, then the request is sent. The ticket
   holds the gate until its response headers arrive (the response hook) or the attempt ends.
4. **Close.** This runs on every path: an unsent ticket is refunded; a sent one is settled from its usage (unless its
   own header already re-anchored the bucket); the gate is released.

**HTTP 429:** the hook sets the shared block before it releases the gate.
- The block lasts from the capture time plus `retry-after-ms` or `retry-after`, so it is never shorter than Groq
  asked.
- With no retry value, a *pending* block holds everyone until the owner's P2-A classification sets the block from
  P2-A's own wait. If the owner fails before classifying, the block falls back to `AGENT_BACKOFF_BASE_SECONDS`.
- A daily limit stops the others without sending.
- A 429 whose headers show 0 tokens remaining (TPM) also empties the bucket, so after the block queued requests wait
  for capacity.
- The owner's own retry is credited with its P2-A wait and isn't paced again.
- The governor reacts only to responses that pass through the hook.

**Settings** (all optional):

| Variable | Default | Range |
|---|---|---|
| `LLM_PACING` | on | on / off (off records decisions but never waits or refuses; 429 blocks and the gate still apply) |
| `LLM_TPM_LIMIT` | 8000 | 1,000–1,000,000 |
| `LLM_RPM_LIMIT` | 30 | 1–1,000 |
| `LLM_RATE_SAFETY` | 0.9 | 0.5–1.0 |
| `LLM_HEADER_MAX_AGE_SECONDS` | 10 | 1–60 |
| `AGENT_MAX_PACING_WAIT_SECONDS` | 30 | 0–120 |

**Diagnostics:**
- Each attempt records `est_input`, `est_reserve`, `est_features`, `pacing_wait_s`, `gate_wait_s`, `wait_reasons`,
  `governor` (ticket, band, decision, source, raw, usable, limits, `model: assumed-bucket-v1`) and `headers`
  (allowlisted numbers only).
- The result records `provider_pacing_s`.
- The benchmark adds per question: pacing and queue waits, header share, governor decisions, estimate/actual pairs
  and stop reasons. Its summary line gives the pacing wait, queue wait, header share, input-estimate error, stops and
  accounting model.

**Documented by Groq and assumed by us:**
- *Documented:* the limit types; the meaning of the headers; `retry-after` only with a 429; that cached tokens don't
  count.
- *Assumed* (not documented): continuous refill at L/60 per second; whether TPM sums input and output; whether
  `max_tokens` is reserved. These are recorded as `accounting_model: "assumed-bucket-v1"`. A 429 always overrides
  them.

## 6. Benchmark (`agents/benchmark.py`)

- **The questions:** 25 in total.
  - By route: 21 answer, 2 clarify, 2 refuse.
  - By group: single value 5, comparison or why 4, composite 4, trend 3, ranking 3, clarify 2, refuse 2, data trust 1,
    follow-up 1.
- **Expected tools and figures** are derived from the analytics tools, never from the answer key. Each question gets
  its own Analyst; a follow-up uses its parent's.
- **Metrics:** route accuracy (by expected route), tool-selection accuracy, grounded-answer rate, fallback answers,
  figure correctness, latency, model calls, tokens, model errors, label warnings, provider attempts and retries,
  rejected numbers, and the rate-governor block (§5).
- **There is no pass/fail threshold** (roadmap).
- **Live runs recorded so far:** q01 only (§3). The first run, before T0, failed at compose. The three runs since
  answered it, with route accuracy and grounded answers at 100%.

## 7. Tests

**The test suite is fully offline:**
- a scripted fake model;
- sockets blocked;
- `time.sleep` forbidden in the retry and governor tests (virtual clocks and sleeps);
- no key and no network.

| File | Covers |
|---|---|
| `test_tools_binding.py`, `test_analyst_graph.py`, `test_grounding_enforced.py`, `test_isolation.py`, `test_workflow_t1.py` | binding, routing, tool-error recovery, verifier retry and fallback, limits, conversation isolation, T1 shortcut |
| `test_llm_config.py`, `test_diagnostics.py`, `test_grounding_g1.py` | settings, LangChain conversion, T0 usage and errors, G1 grounding detail |
| `test_benchmark.py` | question validation, scoring, resume, the command line |
| `test_retries_p2a.py` | classification, waits, deadlines, attempt accounting, P2-D rejected numbers |
| `test_token_estimate_p2b.py` | the estimate, output reserves, error statistics |
| `test_rate_governor_p2b.py` | header parsing and freshness, safety applied once, size bands, bucket, RPM, daily limit, clocks, cleanup, atomic ticket registration |
| `test_admission_gate_p2b.py` | through the real `chat` loop: request order across threads, the 429 shared block (retry-after, ms, pending, fallback, daily, failing hook, TPM), no double counting, P2-A preserved, redaction, client lifecycle |
| `test_http_headers_p2b.py` | the installed groq/httpx stack over `httpx.MockTransport`: managed client and hook, headers on success and 429, retries, arrival order, no request during a 429 wait |

**Final results** (Windows, project `.venv`, after P2-B):
- `tests/agents`: **383 passed, 0 skipped**;
- ground-truth separation + answer-key guard: **39 passed**, with 2 known DeprecationWarnings from two old helper
  scripts outside the application code.

## 8. Known limitations

- **Accounting is an assumption.** The refill and TPM model is not documented by Groq (§5). The governor is
  conservative and a 429 always wins, but its estimates aren't verified.
- **The rate governor hasn't been seen live yet.** After P2-B there has been no live run, so Groq's headers on
  successful responses, the header share and the estimate error on real calls haven't been observed. Without
  headers, the governor uses the local bucket.
- **The token estimate is provisional.** Its constants come from 9 calls of one question, all overestimated by 9–26%.
  They change only through a reviewed code change, after enough benchmark data. There is no runtime adaptation.
- **Single process.** The governor sees only its own process. Other users of the same Groq organisation can still
  cause 429s, which are then handled as in §5. Separate processes don't coordinate.
- **One request at a time per client.** That is fine for the sequential Analyst and benchmark. A server with many
  users will queue requests through one client per process.
- **Free-tier capacity.** About 6,400 to 9,200 tokens per answered question means a full 25-question benchmark run
  is close to the 200,000 tokens-per-day limit. It may need `--resume` on a second day.
- **Benchmark coverage.** Live results are recorded for q01 only; the full 25-question live run is still to be
  recorded.
- **Unused async client.** ChatGroq keeps an async client it never uses; it isn't closed explicitly.
- **Out of scope here** (roadmap): multiple agents, memory beyond one conversation, RAG, ML tools (added in CP 3.8),
  API and UI (S1, F1).
