# BizOracle — Backend API (S1)

The FastAPI backend serves the dashboard and the Analyst agent. **Every figure comes from the CP 3.3 analytics
tools** (`analytics.tools.call_tool`): the API computes no KPI. The Analyst is the CP 3.4 agent, unchanged.
PostgreSQL stores application state only (Analyst conversations and turns). The processed datasets and marts stay
in the analytics layer, which verifies them on load.

## 1. Setup on Windows

### 1.1 Install PostgreSQL 17

1. Download the **PostgreSQL 17** Windows installer from https://www.postgresql.org/download/windows/ (the
   EDB installer).
2. Run it. Keep the components *PostgreSQL Server*, *pgAdmin 4* and *Command Line Tools*; Stack Builder isn't
   needed. Keep port **5432**. Choose a password for the `postgres` superuser and keep it safe.
3. Open **SQL Shell (psql)** from the Start menu, or run:

   ```
   "C:\Program Files\PostgreSQL\17\bin\psql.exe" -U postgres
   ```

4. Create the application user and databases. Choose your own password; the test database is optional:

   ```sql
   CREATE ROLE bizoracle LOGIN PASSWORD 'choose-a-strong-password';
   CREATE DATABASE bizoracle OWNER bizoracle;
   CREATE DATABASE bizoracle_test OWNER bizoracle;
   \q
   ```

### 1.2 Configure `.env`

In the project's `.env` (never committed):

```
DATABASE_URL=postgresql://bizoracle:choose-a-strong-password@localhost:5432/bizoracle
CORS_ORIGINS=http://localhost:5173
```

- `postgresql://` URLs use the psycopg 3 driver automatically.
- A password with special characters (`@ : / # %`) must be URL-encoded (for example `@` → `%40`).
- **Without `DATABASE_URL`**, the backend uses a local SQLite file (`data/app/bizoracle.db`, git-ignored). This is a
  development fallback only.
- **A placeholder `DATABASE_URL`** copied from `.env.example` makes the database unreachable. The dashboard still
  works, but the Analyst endpoints answer 503 until the URL is correct.
- The Analyst needs `GROQ_API_KEY` and `LLM_MODEL`, as in CP 3.4. The tables are created automatically on first
  start.

### 1.3 Install and start

From the project folder:

```
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn backend.app.main:create_app --factory --reload --port 8000
```

- Health: http://localhost:8000/api/health
- Interactive documentation (Swagger UI): http://localhost:8000/docs

The processed data must already be validated, as for the CLI tools. Run **one worker process**: the Analyst
registry and the rate governor are per process.

### 1.4 Tests

```
.venv\Scripts\python.exe -m pytest tests/backend -q
```

- All offline: SQLite in memory, the scripted fake model, no network.
- The PostgreSQL integration test runs only when `TEST_DATABASE_URL` is set, for example in PowerShell:
  `$env:TEST_DATABASE_URL="postgresql://bizoracle:<password>@localhost:5432/bizoracle_test"`.

## 2. Conventions

**Responses:**
- Success: `{"ok": true, "data": ...}`.
- Error: `{"ok": false, "error": {"type", "message", "parameter"?, "allowed"?}}`.
- Internal errors are logged on the server only. The response says "Internal server error".

**Status codes:**

| Status | When |
|---|---|
| 200 | success, including Analyst clarifications and refusals |
| 400 | missing or invalid `X-Session-Id` |
| 404 | unknown route, KPI or conversation |
| 405 | wrong method |
| 409 | the conversation is still answering a question |
| 422 | invalid period, filter, KPI parameter or body |
| 500 | internal error |
| 503 | data not loaded, database unavailable, or the Analyst unavailable or not configured |

**Data payloads:** tool envelopes are returned unchanged: `{ok, tool, tool_id, request, result, result_ids,
data_fingerprint}`. `result` is the catalogue result object (value, status, period, filters, counts, details,
coverage), and `result_ids` are the citations the Analyst uses.

**Common query parameters:**
- `start` and `end`: `YYYY-MM-DD`, inside the data window (2026-01-01 to 2026-06-30). The default is the whole window.
- Filters: `category`, `subcategory`, `channel`, `payment_method`, using exact values from `/api/meta`.

## 3. Endpoints

| Method and path | Returns | Tools used |
|---|---|---|
| `GET /api/health` | status of the data, database (backend type only, never the URL) and Analyst (configured yes or no, never the key); 503 when the data or database is down | – |
| `GET /api/meta` | business, data window, gate and fingerprint, filter values (categories, subcategories by category, channels, payment methods), granularities, the 56 KPIs | `list_kpis` |
| `GET /api/kpis` | the KPI catalogue | `list_kpis` |
| `GET /api/kpis/{kpi_id}` | one KPI for the period and filters | `get_kpi` |
| `GET /api/dashboard/summary` | KPI cards (net sales, net realised revenue, orders, AOV, units, gross margin, refund ratio, active customers, new customers), each with `comparison` against the previous period of the same length | `get_kpi`, `compare_periods` |
| `GET /api/dashboard/trends?kpi=net_sales&granularity=week` | a KPI per day, week or month | `get_trend` |
| `GET /api/dashboard/categories?kpi=net_sales` | categories ranked by the KPI, and the underperforming categories | `rank`, `underperforming_categories` |
| `GET /api/dashboard/products?kpi=net_sales&top_n=10&order=desc` | products ranked by the KPI (`top_n` 1–50) | `rank` |
| `GET /api/dashboard/customers` | customer status as of `end`, and new/active customers, repeat rate, revenue per customer | `customer_activity`, `get_kpi` |
| `GET /api/dashboard/inventory` | below reorder, shortage list and days of cover as of `end` (category filters), and stockout rate | `inventory_status`, `get_kpi` |
| `GET /api/dashboard/returns` | refund ratio, returned units, defective rate, return-reason mix | `get_kpi` |
| `GET /api/dashboard/expenses?month=YYYY-MM` | expense change and rising expenses, expense by category, opex (default: the month of `end`, or the last month of the data) | `expense_changes`, `get_kpi` |
| `GET /api/dashboard/marketing` | CTR, CPC, attributed CAC and 30-day cohort revenue, overall and per channel | `marketing_efficiency` |
| `GET /api/dashboard/data-quality?dataset=` | validation gate, warnings, per-check results, quarantine and coverage | `data_quality_context` |
| `POST /api/analyst/chat` | ask a question (body `{"question", "conversation_id"?}`) | the Analyst |
| `GET /api/analyst/conversations?limit=50` | the caller's conversations, newest first | – |
| `GET /api/analyst/conversations/{id}` | one conversation with its turns | – |

**KPI cards** are `{"kpi_id", "available": true, "data": <envelope>, "comparison"?}`. A KPI that cannot take a
requested filter, or cannot be computed for the period, is `{"available": false, "reason", "message"}`. The other
cards are still returned.

## 4. The Analyst over HTTP

**Session:** every Analyst request needs an `X-Session-Id` header: 8–64 letters, digits or hyphens. The frontend
generates a random UUID once and keeps it. Conversations belong to that session, and another session's
conversation answers 404. There is no login (out of scope); the session id works as the conversation key.

**A new conversation** (PowerShell):
```
$h = @{ "X-Session-Id" = "3f1c2a9e-0b7d-4e55-9c1a-2d8f6b7e1a10" }
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/analyst/chat -Headers $h `
  -ContentType "application/json" -Body '{"question": "What was net realised revenue in March 2026?"}'
```

To continue it, send the returned `conversation_id` with the next question.

**The response:**
- `data` is `{"conversation_id", "turn"}`.
- `turn` is `{"id", "question", "status", "markdown", "answer", "seconds", "created_at"}`.
- `turn.answer` holds:
  - `answer`: Observed facts with citations, Hypotheses, Recommendations;
  - `citations`, `data_notes`, `assumptions`;
  - `grounding`: each number with the result and field it matched;
  - `verification`, `tool_calls` (name, arguments, ok), `usage`;
  - `notice`, for non-answers.

**Statuses:**

| Status | HTTP |
|---|---|
| `answered`, `answered_unverified_fallback`, `clarification_needed`, `refused`, `no_verified_answer`, `step_limit` | 200 |
| `llm_unavailable` (rate limit or provider failure) | 503 (`analyst_unavailable`), with the stored turn in `data` |
| `error` | 500 (`analyst_error`), with the stored turn in `data` |
| no key or model configured | 503 (`analyst_not_configured`), and nothing is stored |

**How it behaves:**
- Each conversation has its **own Analyst instance**, so histories are never shared. Instances are kept in a bounded
  in-memory registry (`ANALYST_MAX_LIVE_CONVERSATIONS`, default 200). An evicted conversation, or one from before a
  restart, is rebuilt from its last 5 stored answered turns.
- One question at a time per conversation; a second concurrent question returns 409.
- The Analyst keeps its grounding, verification, fallback, 120 s budget, retries and rate governor. One chat client
  is shared per process and closed on shutdown.
- An answer usually takes 5–20 s. A rate-limited model can take longer, within the 120 s budget.

## 5. Code layout

```
backend/app/
  main.py          create_app (factory), lifespan, CORS, error handlers, routers
  config.py        settings (DATABASE_URL, CORS_ORIGINS, BIZORACLE_BUSINESS, ANALYST_MAX_LIVE_CONVERSATIONS)
  state.py         startup and shutdown: dataset, dashboard service, database and store, Analyst service
  errors.py        ApiError and the envelopes
  services/        dashboard.py (tool requests per view, cache), analyst.py (conversation registry)
  db/              models.py (conversations, turns), session.py (engine), store.py (conversation store)
  schemas/         Pydantic request and response models
  routes/          health.py, dashboard.py, analyst.py
tests/backend/     config, dashboard service, Analyst service, store, API, PostgreSQL integration (opt-in)
```

## 6. Known limitations

- **No authentication** (out of scope). The session id isolates conversations but isn't a security boundary
  against someone who knows another session's id.
- **One worker process.** The conversation registry, the busy guard and the rate governor are per process.
- **Read-only data.** The dataset is loaded once at startup. Restart the backend after re-running the data pipeline.
- **No streaming.** The chat endpoint returns the full answer when it's ready.
- **No migrations.** The two tables are created on start. Schema changes in later checkpoints need a manual migration
  or a reset of the development database.
