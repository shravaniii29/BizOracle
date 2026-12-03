# BizOracle — Stage 3 roadmap (Business Intelligence Foundation)

**Status: APPROVED (3 December 2026); REVISED (3 December 2026, R-9 to R-21). This is the binding source of truth
for Stage 3 and for the serving and frontend checkpoints (S1, F1) placed inside it.** Scope changes, architectural
changes or new decisions need your explicit approval and are recorded in §7.

**Revision summary:** CP 3.1 is complete. CP 3.2 is split into 3.2a and 3.2b. The serving layer (S1) and the first
frontend (F1) now come straight after Agent v0.1 and before any ML. Forecasting is the primary ML checkpoint; anomaly
detection and inactivity risk are optional and never block the rest. The feature checkpoint, K-Means and the PyTorch
autoencoder are removed. The approved decisions below remain as recorded; where a revision supersedes part of one,
§7 says so.

**Companion:** `stage-3-kpi-catalogue.md`, which defines every KPI.

**Baseline:** Stage 2.4 as pushed to `main`. That means contract 1.2.0, processed Parquet in `data/processed/<b>/`,
and the validation gate at PASS_WITH_WARNINGS.

---

## 1. Decisions (recorded)

| # | Decision |
|---|---|
| D-1 | **Agent v0.1 comes right after the tool contract (CP 3.3) and before any ML (CP 3.4).** ML later adds to its tools |
| D-2 | **Inactivity:** no order in the 60 days up to the as-of date. Inactivity-risk labels use a 61-day window after the cutoff |
| D-3 | **Marketing to acquisition mapping:** paid_social → instagram, search_ads → google_search, email → email, influencer → influencer; store_walk_in and referral are **organic**. Cohort window: 30 days. These metrics are always labelled **"acquisition-channel attribution"** and never ROAS: there is no campaign-to-sale or click-to-sale link |
| D-4 | **Realised gross profit** adds back restocked returned units at cost. Defective returns stay a loss (V6) |
| D-5 | **Underperforming category:** revenue growth ≥ 10 percentage points below the business-wide growth, **or** cohort return rate ≥ 3 percentage points above the business-wide rate. Each test needs **≥ 30 orders in both of its comparison periods**; otherwise the result is `insufficient_data`. Underlying counts and rates are always shown. Growth test: June vs May. Return-rate test: May, the latest mature month (R-1) |
| D-6 | **Returns maturity:** a cohort return rate uses only sales at least 30 days old at the data end |
| D-7 | **No SQL fallback.** Agents use the controlled analytical tools only |
| D-8 | **PostgreSQL, SQLAlchemy and FastAPI** arrive together in the later serving stage, not in Stage 3 |
| D-9 | **PyTorch:** a small autoencoder, **optional**, instead of an LSTM. No LSTM |
| D-10 | **New top-level packages** `analytics/` and `features/` |
| D-11 | **Persisted outputs** (marts, features, model outputs) go to Parquet under `data/analytics/<business>/`, with input fingerprints, and are git-ignored |
| D-12 | **Leakage rule:** detector and model design never consults the generator's anomaly or issue code, or the answer-key contents. Evaluation against the key happens only through `evaluation/`, after configurations are frozen, and once |

Revised later (see §7): D-8 by R-10 (serving moves before ML, still outside the Stage 3 analytics packages), D-9 by
R-14 (no PyTorch), and the multi-agent stage of R-5 by R-11.

---

## 2. Architectural principles

1. **One revenue definition.** `core/metrics.py` stays the single source of revenue definitions. `analytics/` wraps and
   extends it and never redefines it. Parity tests prove they agree.
2. **One reader of processed data.** Only `analytics/data.py` reads processed Parquet. Features, ML, agents and later
   the API all go through `analytics`.
3. **No analytics on unverified data.** Before loading, analytics checks that:
   - the Stage 2.4 validation gate is not `FAIL`;
   - the contract version is 1.2.0;
   - the SHA-256 of each processed table matches the fingerprint recorded in `validation_summary.json`.

   Otherwise it refuses with an error.
4. **Every result can be audited.** Each result object carries:
   - KPI ID and formula, period, filters and value(s), unit;
   - row counts and **coverage** (excluded quarantined or removed records and amounts in scope, approved empty values);
   - data fingerprint and a **deterministic `result_id`**.
5. **Deterministic numbers.** The LLM never produces or alters figures. Every number in an agent answer must match a
   cited result, and a grounding check enforces this.
6. **Read-only tools with parameter validation.** Unknown KPIs, unknown dimensions, out-of-window dates or invalid
   filters raise an error; nothing is reinterpreted.
7. **Strictly as of a date.** Feature builders use only events dated on or before `as_of`, and leakage tests prove it.
8. **Fingerprinted Parquet outputs.** Marts, features and model outputs are written with staged, all-or-nothing
   publishing (reusing `pipeline/quality/outputs.py`), and record their input fingerprints.
9. **Ground-truth isolation.** The key is read only through `evaluation/answer_key.py`.
   `test_ground_truth_separation.py` already covers every new package. Each new entry point also gets an audit-hook
   isolation test.
10. **No unnecessary infrastructure.**
    - Pandas only: no database, no caching layer, no DuckDB, no task queue.
    - Fashion Retail only. Settings are keyed by business ID, but nothing is generalised for other businesses yet.
    - Each dependency is added in the checkpoint that first needs it.
    - PostgreSQL arrives only in S1, as a **read model** for serving (R-10): it stores loaded marts, model scores and
      application state, and never computes a KPI.
11. **Fixed dataset as-of date (R-18).** The data covers 2026-01-01 to 2026-06-30. Every calculation, default and
    label that needs "now" uses the dataset as-of date, 2026-06-30, taken from the business window in
    `core.businesses` (its end date). It is a property of the dataset, never the system clock and never presented as
    the real current date (the UI says "data as of 30 June 2026").

---

## 3. Architecture and data flow

```
Stage 2 (done)   data/processed/<b>/*.parquet + quarantine/ ; quality_reports/<b>/validation/validation_summary.json
                                   │  gate ≠ FAIL, contract 1.2.0, processed SHA-256 = summary fingerprints
                                   ▼
analytics/       data.py ── AnalyticsDataset (frozen tables + window + fingerprints + quarantine coverage)
                 periods.py ── Period, granularity, last complete month, maturity cut-offs
                 kpis/*.py ── pure KPI functions  ──►  results.py (KPIResult / SeriesResult / RankingResult)
                 catalogue.py ── KPI registry (id, formula, unit, grain, tables, filters, function)
                 tools.py ── validated read-only tool functions (the agent and API contract)
                 grounding.py ── check that every number in a text is backed by a cited result
                 marts.py ── persisted daily marts  ──►  data/analytics/<b>/marts/*.parquet
                                   │
          ┌────────────────────────┼─────────────────────────────┐
agents/ (3.4)               features/ (3.5)                    evaluation/ (existing; only key reader)
Analyst agent v0.1          as-of feature builders             KPI parity vs key (3.1), model scoring (3.8)
LangGraph, tools only       ──► data/analytics/<b>/features/
                                   │
                            ml/ (3.6–3.9) ── train · evaluate vs baselines · batch-score
                                   └──► data/analytics/<b>/models/*.parquet ──► tools get_anomalies / get_forecast
```

**Revised (R-10, R-11, R-14):** the `ml/` box now covers forecasting (CP 3.5, mandatory) and the optional anomaly
detection (CP 3.6) and inactivity risk (CP 3.7); there is no PyTorch. Serving and the frontend are placed before ML:

```
analytics/ (KPIs, tools, grounding, marts) ── agents/analyst (LangGraph, tools only)
        │ marts + model scores (Parquet, fingerprinted)            │ in process
        ▼                                                          ▼
backend/ loader ──► PostgreSQL (read model: marts, scores, agent runs) ◄── SQLAlchemy ── FastAPI
                                                                                          │
                                                          frontend/ React + Vite + Recharts
```

- **Stage 4, serving and frontend (S1, F1):** PostgreSQL, SQLAlchemy and FastAPI, then React, Vite, CSS
  Modules/plain CSS and Recharts. Dashboard endpoints read loaded marts through SQLAlchemy; detail, drill-down and
  agent endpoints call `analytics.tools` in process. Both return the same result objects. No KPI is re-implemented in
  SQL, so there is no SQL-vs-pandas KPI parity: the loader reconciles row counts and fingerprints instead.
- **Multi-agent work is dropped** (R-11).

---

## 4. Leakage and isolation rules (binding)

1. **Never consulted for design:** `pipeline/generate/anomalies.py`, `pipeline/generate/inject_issues.py`, or the
   contents of `data/ground_truth/` must not be read when designing KPIs, features, detectors or models.
2. **Answer key access:** the key is read only through `evaluation/answer_key.py`. Only `evaluation/` and its tests may
   call it.
3. **Model evaluation:** each model's configuration (features, hyperparameters, thresholds) is frozen and recorded
   before evaluation, then evaluated once through `evaluation/`. Any later re-run is reported separately as tuned
   after seeing results.
4. **What features may use:** no `dq_flags`, because some come from full-period statistics. Only plain missing-value
   indicators.
5. **Chronology:** all splits and backtests are chronological, and scalers and encoders are fitted on training data
   only.
6. **Isolation tests:** every new command-line entry point gets a subprocess audit-hook isolation test (Pickle and
   Parquet variants plus a probe), the same pattern as Stages 2.2–2.4.

---

## 5. Checkpoint sequence

Every checkpoint follows the same workflow:
1. Proposal.
2. Build in the workspace.
3. Full suite and slow tests.
4. Package (ZIP, diff, checksums, report).
5. Your review.
6. Transfer with backups.
7. Your local tests.
8. Run on the real data where relevant.

Each checkpoint must leave the full suite green, apart from the known skip.

**Mandatory:** 3.0 to 3.5, S1, F1, 3.8 and R. **Optional:** 3.6 and 3.7 (R-17). CP 3.0 and CP 3.1 are complete.

### CP 3.0 — Decisions, catalogue and documentation fixes (mandatory, documentation only) — DONE

| | |
|---|---|
| **Entry** | This roadmap and the KPI catalogue are approved |
| **Objective** | Make the documentation consistent with the approved plan before any code |
| **Files** | New: `docs/stage-3-roadmap.md`, `docs/stage-3-kpi-catalogue.md` (these two documents). Modified: `README.md` (remove Bootstrap, remove the SQL fallback, correct the model list (autoencoder optional, no LSTM), correct agents and stage order); `docs/metric-definitions.md` (stage numbering, SQL parity in the serving stage); `.gitignore` (add `data/analytics/*`). `core/metrics.py`, **docstring and comments only** (R-4) |
| **Dependencies** | None |
| **Tests** | Full suite unchanged; no code changes |
| **Deliverables** | Updated documentation; the roadmap and catalogue in `docs/` |
| **Exit** | Documentation reviewed; full suite green; no file outside the manifest changed |
| **Excluded** | Any code |

### CP 3.1 — Analytics core, plus revenue, product and returns KPIs (mandatory) — DONE

| | |
|---|---|
| **Entry** | CP 3.0 merged; Stage 2.4 outputs present locally with gate PASS or PASS_WITH_WARNINGS |
| **Objective** | Trusted data access and the first KPI families |
| **Scope** | **Data loading:** gate, contract and fingerprint checks; window from `core.businesses`; quarantine coverage index. **Periods:** inclusive dates, ISO weeks, months, completeness flags, last complete month, the 30-day maturity cut-off. **Result objects** with deterministic `result_id`, and a catalogue registry. **KPIs:** revenue (wrapping `core.metrics`), discount rate, AOV, units per order, average selling price, growth, share, product and category rankings; refund ratio; cohort return rate (D-6); return-reason mix; defective rate; underperforming categories (D-5). CLI `python -m analytics.report`. **KPI parity against the answer key**, in `evaluation/` (R-3) |
| **Files** | `analytics/__init__.py`, `data.py`, `periods.py`, `results.py`, `catalogue.py`, `kpis/__init__.py`, `kpis/revenue.py`, `kpis/products.py`, `kpis/returns.py`, `report.py`; `evaluation/kpi_parity.py`; tests `tests/analytics/test_data.py`, `test_periods.py`, `test_results.py`, `test_revenue.py`, `test_products.py`, `test_returns.py`, `test_report.py`, `test_isolation.py`; `tests/evaluation/test_kpi_parity.py` |
| **Dependencies** | None new (pandas, pyarrow) |
| **Tests** | Hand-worked tiny datasets; rules that must hold (category sum = total, monthly sum = window total, net realised = net sales − refunds, shares sum to 1, growth undefined when the base is 0); **parity with `core.metrics.revenue_metrics`** for every month, category and channel; loading refusals (FAIL gate, fingerprint mismatch, wrong contract); `insufficient_data` cases; deterministic `result_id`; isolation; a full-size slow test with expected values you've reviewed |
| **Deliverables** | KPI report JSON for any valid period and filter; KPI parity report against the key (differences explained by quarantine) |
| **Exit** | All tests green; parity exact; expected values approved; `analytics/` is the only reader of processed Parquet (enforced by a test that searches the code) |
| **Excluded** | Other KPI families, tools, marts on disk, ML, agents, API, database |

### CP 3.2a — Inventory and customer KPIs (mandatory)

| | |
|---|---|
| **Entry** | CP 3.1 merged |
| **Scope** | **Inventory:** `stockout_days`, `stockout_rate`, `below_reorder`, `days_of_cover`, `shortage_list`, `inventory_value`. **Customers:** `active_customers`, `new_customers`, `repeat_rate`, `recency_days`, `customer_status` (D-2, R-6), `inactive_customers`, `revenue_per_customer`. Definitions as in the catalogue (§7, §9); `sell_through`, `inventory_turnover` and `top_decile_share` are removed (catalogue §15) |
| **Files** | `analytics/kpis/inventory.py`, `analytics/kpis/customers.py`; additions to `analytics/catalogue.py` and `analytics/report.py`; tests `tests/analytics/test_inventory.py`, `test_customers.py` |
| **Dependencies** | None new |
| **Tests** | Hand-worked tiny datasets per KPI; `as_of` rules (days of cover needs a 28-day history; customer status needs `as_of` ≥ 2026-03-01); empty `customer_id` excluded from customer KPIs with coverage reported; statuses partition the customer population; revenue per customer from `core.metrics`; registry text matches the catalogue; full-size candidate values printed for review, not asserted |
| **Exit** | All tests green; candidate values reviewed against your data |
| **Excluded** | Marketing, expenses, profitability, tools, marts |

### CP 3.2b — Marketing, expense and profitability KPIs (mandatory)

| | |
|---|---|
| **Entry** | CP 3.2a merged |
| **Scope** | **Marketing (acquisition-channel attribution only, D-3):** `spend`, `impressions`, `clicks`, `ctr`, `cpc`, `attributed_new_customers`, `attributed_cac`, `cohort_revenue_30d` (R-7). No return on spend or ROAS of any kind (catalogue §15). **Expenses:** `expense_by_category`, `expense_change`, `rising_expenses`, `expense_to_revenue`. **Profitability:** `cogs`, `gross_profit`, `gross_margin`, `restocked_cost`, `realised_gross_profit` (D-4), `realised_gross_margin`, `opex`, `marketing_spend`, `operating_profit` (whole months) |
| **Files** | `analytics/kpis/marketing.py`, `expenses.py`, `profitability.py`; additions to `catalogue.py`, `report.py`; tests `tests/analytics/test_marketing.py`, `test_expenses.py`, `test_profitability.py` |
| **Dependencies** | None new |
| **Tests** | Tiny datasets per family; the attribution label on every attributed result; R-7 cohort cut-off; the operating-profit month rule; current-unit-cost label on COGS; **catalogue coverage test:** every catalogue KPI not removed in §15 has a registered function and a test, and no removed KPI is registered |
| **Exit** | The catalogue implemented (minus §15 removals); candidate values reviewed |
| **Excluded** | Tools, marts, ML, agents |

### CP 3.3 — Tool contract, grounding helper and persisted marts (mandatory)

| | |
|---|---|
| **Entry** | CP 3.2b merged |
| **Scope** | Tool functions with parameter validation (catalogue §12, as amended by §15): `list_kpis`, `get_kpi`, `get_trend`, `rank`, `compare_periods` (contributions by dimension sum to the change), `underperforming_categories`, `inventory_status`, `customer_activity`, `expense_changes`, `marketing_efficiency`, `data_quality_context`. `check_grounding(text, results)`. Daily marts (business-day, category-day, product-day) with fingerprints and staged publishing; CLI `python -m analytics.marts` |
| **Files** | `analytics/tools.py`, `analytics/grounding.py`, `analytics/marts.py`; tests `tests/analytics/test_tools.py`, `test_grounding.py`, `test_marts.py`, isolation for the marts CLI |
| **Dependencies** | None new |
| **Tests** | Every invalid parameter refused; tool output equals direct KPI calls; contribution identity; grounding accepts a correctly cited text and rejects invented, altered or uncited numbers; mart rebuild byte-identical; refusal when inputs change; rollback |
| **Exit** | Tools documented; all tests green |
| **Excluded** | LangGraph, LLM calls, API, ML |

### CP 3.4 — Agent v0.1: one Analyst agent over the tools (mandatory)

| | |
|---|---|
| **Entry** | CP 3.3 merged; Groq key and model name in `.env` (R-2), which I never touch |
| **Scope** | One LangGraph Analyst agent (R-11) with nodes for planning, tool execution, a **deterministic verifier** (`check_grounding` before every answer; one retry, then a refusal notice) and answer writing. Capabilities: a short plan before tools; iterative investigation with a step limit; recovery from tool parameter errors; clarification of ambiguous requests and refusal of out-of-scope ones; short memory within a conversation; a recorded step trace. Answers: **Observed** (with `result_id` citations), **Hypotheses**, **Recommendations**. Tools only: no SQL, no file access. CLI `python -m agents.analyst "question"`. Benchmark of about 25 questions whose expected tools and figures come from the analytics tools (never the answer key) |
| **Files** | `agents/__init__.py`, `agents/analyst.py`, `agents/tools.py`, `agents/prompts.py`, `agents/llm.py`, `agents/benchmark.py`, `agents/benchmark_questions.json`; tests `tests/agents/test_tools_binding.py`, `test_analyst_graph.py` (fake chat model), `test_grounding_enforced.py`, `test_isolation.py` |
| **Dependencies** | `langgraph`, `langchain-core`, `langchain-groq` |
| **Tests** | Fully offline with a fake model: routing, tool-error recovery, verifier retry and refusal, step limit, no tool outside the contract, isolation |
| **Exit** | Offline tests green; live benchmark run once and recorded (tool-selection accuracy, grounded-answer rate, figure correctness, refusal correctness), no pass/fail threshold |
| **Excluded** | Multiple agents, memory beyond one conversation, RAG, API, UI, ML tools |

### S1 — Serving layer: PostgreSQL, SQLAlchemy and FastAPI (mandatory, Stage 4)

| | |
|---|---|
| **Entry** | CP 3.4 merged; PostgreSQL available locally (connection string in `.env`) |
| **Scope** | PostgreSQL as a **read model** (R-10): loaded marts with their fingerprints, a dataset metadata table (as-of date, gate, contract version, fingerprint), and application tables for agent conversations, runs, tool calls and cited results. A loader that reconciles row counts and checksums against the mart fingerprints and refuses a mismatched or stale load. FastAPI endpoints: metadata and health, KPI list, KPI, trend, rank, compare, data quality, agent ask (streamed steps) and agent run history. A single build command that runs marts and the database load in order. Documentation that still describes SQL-vs-pandas KPI parity (`README.md`, `docs/metric-definitions.md`, the `core/metrics.py` docstring, docstring only) is corrected here |
| **Files** | `backend/` (application, settings, database models, loader, routes); tests `tests/backend/` |
| **Dependencies** | `fastapi`, `uvicorn`, `sqlalchemy`, a PostgreSQL driver (exact packages proposed in S1) |
| **Tests** | API tests on small test data (SQLite through SQLAlchemy for unit tests; one PostgreSQL integration test that runs when a database URL is configured); the loader refuses mismatched fingerprints; mart endpoints equal tool output for the same request; the agent endpoint streams the trace with a fake model and stores the run; OpenAPI schema generated |
| **Exit** | All tests green; the API serves the real data locally |
| **Excluded** | Authentication, background jobs, KPIs in SQL, ML endpoints |

### F1 — Frontend core (mandatory, Stage 4)

| | |
|---|---|
| **Entry** | S1 merged |
| **Scope** | React + Vite, CSS Modules/plain CSS, Recharts. Pages: **Overview** (KPI cards with change vs the previous period, revenue trend, category breakdown, attention panel), **Products and returns** (rankings, underperforming table with both tests, return reasons, cohort return rate), **Ask BizOracle** (chat with the live step trace; numbers link to the result cards they cite; suggested questions), and a **Data trust** panel (gate, quarantine coverage, fingerprint, "data as of 30 June 2026"). Global filters: period, category, channel |
| **Files** | `frontend/` |
| **Dependencies** | npm packages for React, Vite, Recharts and the test tools (proposed in F1) |
| **Tests** | Component tests (Vitest) for KPI cards, filters and the chat trace; **one end-to-end golden-path smoke test** (build, API, UI, one agent question with a fake model) |
| **Exit** | Works from a fresh clone following the README; the golden-path test passes and stays green in every later checkpoint |
| **Excluded** | Authentication, custom chart builders, saved dashboards, ML pages |

### CP 3.5 — Revenue forecasting (mandatory, the primary ML checkpoint)

| | |
|---|---|
| **Entry** | CP 3.4 merged (S1 and F1 may be in progress); configuration frozen in a model card before evaluation |
| **Scope** | As-of daily features for business and category (lags 1/7/14 days, rolling 7/14/28-day windows, day of week, values shifted one day), built in this checkpoint with leakage tests (R-12). Forecasts of daily net sales, 7 and 14 days ahead. Baselines: seasonal naive and the 4-week weekday mean. Model: XGBoost pooled across the 7 categories. Rolling-origin backtest over May–June (6 weekly folds); MAE, WAPE and skill vs seasonal naive. Explanations from XGBoost's built-in per-prediction contributions (R-21) |
| **Files** | `features/__init__.py`, `features/daily.py`; `ml/__init__.py`, `ml/forecast.py`, `ml/cards/forecast.md`; tests `tests/features/test_daily.py`, `test_leakage.py`, `tests/ml/test_forecast.py` |
| **Dependencies** | `xgboost` |
| **Tests** | Leakage: changing or deleting every event after `as_of` leaves features byte-identical; chronological splits asserted; determinism; baselines always reported; no `dq_flags` used |
| **Exit** | Model card with an honest comparison, including "does not beat the baseline" if that is the result |
| **Excluded** | Per-product forecasting, LSTM, tuning after evaluation |

### CP 3.6 — Anomaly detection (OPTIONAL)

| | |
|---|---|
| **Entry** | CP 3.5 merged **and** you choose to do it; configuration frozen before evaluation |
| **Scope** | Robust z-score baseline (median/MAD after removing day-of-week effects) vs Isolation Forest on business-day and category-day vectors, reusing the CP 3.5 feature conventions. Evaluated once through `evaluation/` at event level (±1 day): precision, recall, F1 |
| **Files** | `ml/anomaly.py`, `ml/cards/anomaly.md`, `evaluation/anomaly_eval.py`; tests `tests/ml/test_anomaly.py`, `tests/evaluation/test_anomaly_eval.py` |
| **Dependencies** | `scikit-learn` |
| **Exit** | Both methods reported against each other; frozen configuration recorded. If done after CP 3.8, it adds its own scoring, tool and UI integration |

### CP 3.7 — Inactivity risk and RFM segments (OPTIONAL)

| | |
|---|---|
| **Entry** | CP 3.5 merged **and** you choose to do it; configuration frozen before evaluation |
| **Scope** | **RFM rule segments:** deterministic, explainable segments from recency, frequency and monetary value as of a date (no clustering; R-13). **Inactivity risk (D-2):** rule baseline (recency) vs **logistic regression** (R-15) on `customer_snapshot(as_of)` features. **Chronological split (R-16):** train cutoff 2026-02-28 (label: no order 2026-03-01 to 2026-04-30); test cutoff 2026-04-30 (label: no order 2026-05-01 to 2026-06-30). Metrics: PR-AUC, recall at the top decile, calibration. Customers with `no_purchase_in_window` are excluded from the risk population (R-6) |
| **Files** | `features/customers.py`, `ml/inactivity.py`, `ml/segments.py`, `ml/cards/inactivity.md`; tests `tests/features/test_customers.py`, `tests/ml/test_inactivity.py`, `test_segments.py` |
| **Dependencies** | `scikit-learn` |
| **Exit** | Honest comparison with the rule baseline; segment definitions documented. If done after CP 3.8, it adds its own integration |

### CP 3.8 — ML integration, model tools and evaluation report (mandatory)

| | |
|---|---|
| **Entry** | CP 3.5 and F1 merged. CP 3.6 and CP 3.7 are **not** required (R-17): whatever optional models exist are included, the rest are left out |
| **Scope** | `python -m ml.score` writes the forecasts (and any optional model outputs) with fingerprints; the loader adds them to PostgreSQL. Model tools (`get_forecast`, and `get_anomalies`, `get_inactivity_risk`, `get_segments` only if their checkpoints were done) read the scored outputs only. The Analyst agent gains those tools. Frontend: forecast vs actual with the baseline on Overview; the **Customers and marketing** and **Operations** pages (KPI-based, plus optional model views where available). A consolidated `docs/stage-3-evaluation.md` |
| **Files** | `ml/score.py`; extensions to `analytics/tools.py` (model outputs read through `analytics/data.py`), `agents/tools.py`, `backend/`, `frontend/`; `docs/stage-3-evaluation.md`; tests for scoring, model tools, agent binding and the new endpoints |
| **Dependencies** | None new |
| **Tests** | Scoring deterministic; model tools read only scored files; agent benchmark extended with model-backed questions (grounded); golden-path test green |
| **Exit** | The agent answers model-backed questions with grounding; evaluation report reviewed |

### R — Release and demonstration (mandatory)

| | |
|---|---|
| **Entry** | CP 3.8 merged |
| **Scope** | README with an architecture diagram, setup and a demo script; screenshots; model cards and the evaluation report linked; optional `docker compose` for PostgreSQL only (R-20) |
| **Exit** | **Fresh-clone test:** clone, install, run the build command, start the API and the UI, ask three benchmark questions, within a documented time on your Windows machine |
| **Excluded** | Authentication, deployment to a cloud host, mandatory Docker |

---

## 6. Order, dependencies and priorities (revised)

**Order:** 3.2a → 3.2b → 3.3 → 3.4 → S1 → F1 → 3.5 → 3.8 → R, with the optional 3.6 and 3.7 after 3.5 if chosen.

**Dependencies**

| Checkpoint | Needs |
|---|---|
| 3.2a | 3.1 |
| 3.2b | 3.2a |
| 3.3 | 3.2b |
| 3.4 | 3.3 |
| S1 | 3.4 |
| F1 | S1 |
| 3.5 | 3.4 (may be built while S1 and F1 are reviewed) |
| 3.6, 3.7 (optional) | 3.5; independent of each other; **nothing depends on them** |
| 3.8 | 3.5 and F1 |
| R | 3.8 |

**Priorities**
- **Mandatory:** 3.2a, 3.2b, 3.3, 3.4, S1, F1, 3.5, 3.8, R. Together these are the complete product: trusted KPIs,
  grounded agent, API, dashboard and one evaluated ML model integrated end to end.
- **Optional:** 3.6 (anomaly detection) and 3.7 (inactivity risk and RFM segments). If time is short, they are
  dropped; the end-to-end path is never cut.

**Removed:** the separate feature checkpoint (R-12), K-Means (R-13), the PyTorch autoencoder (R-14), multi-agent
work (R-11), LSTM, ML for expense anomalies, per-product forecasting, the SQL fallback, KPIs in SQL (R-10).

**From S1 onwards,** every checkpoint keeps the golden-path smoke test green (build, API, UI, one agent question),
and no module counts as done until something downstream uses it.

---

## 7. Resolved issues and change log

| # | Issue | Resolution (approved 3 December 2026) |
|---|---|---|
| R-1 | The cohort return rate for June isn't mature, because the data ends on 30 June | **Growth test:** June vs May. **Return-rate test:** May, the latest mature month, against the business-wide rate for May. The 30-order minimum applies to the periods each test uses. Every result states the months used |
| R-2 | LLM provider for Agent v0.1 | **Groq** through `langchain-groq`, configured through environment variables (`LLM_PROVIDER`, `GROQ_API_KEY`, model name). Tests stay fully offline (fake model, no key, no network) |
| R-3 | The KPI parity check against the answer key needs the key's format | The format definition (`pipeline/generate/ground_truth.py`) may be read. Key **values** are accessed only through `evaluation/answer_key.py`, at run time, and never during design |
| R-4 | Stage numbers in `core/metrics.py` | Edited in CP 3.0, **docstring and comments only**. No code change |
| R-5 | Where Agent v0.1 belongs | Agent v0.1 is **CP 3.4**. Multi-agent development (Investigator, Reporter, supervisor) is **Stage 4**. The order of the later serving stage (PostgreSQL, SQLAlchemy, FastAPI) and the frontend will be decided separately |
| R-6 | Customers who never ordered in the window | Status `no_purchase_in_window`, never `inactive`, and excluded from the inactivity-risk population |
| R-7 | The marketing cohort window for late signups | A cohort window is the signup day plus the next 29 days (30 days). Signups **up to and including 2026-06-01** have a complete window (1 June + 29 days = 30 June) and are included. Signups from **2026-06-02** onwards are excluded from cohort revenue and attributed return on spend. CAC includes every signup in the period |
| R-8 | Default parameters | Approved: shortage when days of cover < 7, using a 28-day demand window; rising expenses at +10% and ₹10,000; rankings capped at 50; inactive list capped at 100, with the total always given |

**Two maturity rules with different conventions** (stated so they aren't confused):
- **Return maturity (D-6):** a sale is mature when at least 30 days have passed since its sale date by the data end.
  The sale date must therefore be on or before **2026-05-31**.
- **Cohort window (D-3/R-7):** 30 calendar days *including* the signup day. The signup date must therefore be on or
  before **2026-06-01**.

Later changes to this roadmap are added here with their approval date.

**Revision of 3 December 2026 (approved)**

| # | Change | Resolution |
|---|---|---|
| R-9 | CP 3.2 was too wide for one reviewable package | Split into **3.2a** (inventory, customers) and **3.2b** (marketing, expenses, profitability) |
| R-10 | Nothing demonstrable until after ML; risk of duplicated KPI logic in SQL | **S1 (serving) and F1 (frontend) move before ML**, as Stage 4 checkpoints placed after CP 3.4. D-8 still holds in that PostgreSQL, SQLAlchemy and FastAPI arrive together and outside the Stage 3 analytics packages; only their position changes. **PostgreSQL is a read model:** loaded marts, model scores and application state. No KPI is computed in SQL, so SQL-vs-pandas KPI parity is replaced by load reconciliation against fingerprints; the documents that describe the old parity are corrected in S1 |
| R-11 | Agent architecture | **One LangGraph Analyst agent** with planning, execution, a deterministic verifier and answer nodes. The multi-agent stage (Investigator, Reporter, supervisor; R-5) is dropped. Stage 4 now means serving and frontend |
| R-12 | A feature checkpoint without a consumer is hard to review | **Merged into the model checkpoints:** each model builds its own as-of features with leakage tests |
| R-13 | Segmentation has no ground truth, so K-Means cannot be evaluated meaningfully | **K-Means dropped.** Explainable RFM rule segments kept (optional CP 3.7) |
| R-14 | PyTorch autoencoder (old CP 3.9, D-9) | **Removed.** No PyTorch in the project |
| R-15 | Model for inactivity risk | **Logistic regression** vs the rule baseline, instead of XGBoost: suits about 12,000 customers with RFM-type features, explainable and easy to calibrate |
| R-16 | The old split (train cutoff 31 March, labels to 31 May; test cutoff 30 April) trained on outcomes not observable at the test date (temporal leakage) | **Corrected:** train cutoff 2026-02-28 with labels 2026-03-01 to 2026-04-30 (fully observable by the test cutoff); test cutoff 2026-04-30 with labels 2026-05-01 to 2026-06-30. Binding if CP 3.7 is implemented |
| R-17 | Optional work must not block the product | **Forecasting (CP 3.5) is the mandatory primary ML checkpoint.** Anomaly detection (CP 3.6) and inactivity risk (CP 3.7) are optional; CP 3.8 needs only CP 3.5 and F1 |
| R-18 | What "today" means | A **fixed dataset as-of date, 2026-06-30** (the end of the business window in `core.businesses`), used for every "current" calculation, default and label. Never the system clock, and never presented as the real current date |
| R-19 | KPIs with little value, weak assumptions or a misleading reading | Six KPIs removed, recorded with reasons in the catalogue change log (§15 C-1 to C-6): `top_decile_share`, `cpm`, `sell_through`, `inventory_turnover`, `cohort_revenue_per_acquired`, `attributed_return_on_spend`. Acquisition-channel attribution rules (D-3, R-7) are unchanged; no direct campaign-to-sales relationship is implied anywhere |
| R-20 | Infrastructure scope | Authentication and mandatory Docker are out of scope; an optional `docker compose` file for PostgreSQL may be added at release |
| R-21 | Explaining forecasts | XGBoost's built-in per-prediction contributions; no separate `shap` dependency |

## 8. Summary of principles and decisions

- **Order (revised):** KPIs (3.1, 3.2a, 3.2b), then tools and grounding (3.3), then Agent v0.1 (3.4), then serving
  (S1) and the frontend (F1), then forecasting (3.5), then ML integration (3.8) and release (R). Anomaly detection
  (3.6) and inactivity risk (3.7) are optional.
- **Data and revenue:**
  - pandas over the processed Parquet;
  - one reader of processed data, which refuses to load unless validation passed and the checksums match;
  - `core/metrics.py` stays the single revenue definition.
- **Every result can be audited:** formula, period, filters, coverage, exclusions, fingerprint and a deterministic ID.
  Agents cite result IDs, and a grounding check enforces this.
- **Agents:** tools only. No SQL and no file access.
- **Marketing:** results are acquisition-channel attribution, never ROAS.
- **Leakage:** features are strictly as of a date. Models are compared with baselines, configurations are frozen
  before a single evaluation through `evaluation/`, and nothing is designed from the generator's anomaly code or the
  key.
- **Outputs:** Parquet under `data/analytics/<b>/` with fingerprints, git-ignored.
- **Agent v0.1** uses Groq, configurable through environment variables, and its tests run offline. One agent only;
  multi-agent work is dropped.
- **Infrastructure:** PostgreSQL, SQLAlchemy and FastAPI arrive in S1 as a read model and API (no KPIs in SQL); no
  LSTM, no PyTorch, no authentication, no mandatory Docker; Fashion Retail only; a fixed dataset as-of date of
  2026-06-30.
