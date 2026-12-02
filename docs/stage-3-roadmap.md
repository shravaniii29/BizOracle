# BizOracle — Stage 3 roadmap (Business Intelligence Foundation)

**Status: APPROVED (3 December 2026). This is the binding source of truth for Stage 3.** Scope changes, architectural
changes or new decisions need your explicit approval and are recorded in §7.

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

Later stages, not part of Stage 3:
- **Multi-agent:** Investigator, Reporter and a supervisor.
- **Serving:** PostgreSQL, SQLAlchemy and FastAPI, with SQL-vs-pandas parity tests.
- **Frontend:** React, Vite, CSS Modules/plain CSS and Recharts.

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

**Mandatory:** 3.0 to 3.8. **Optional:** 3.9.

### CP 3.0 — Decisions, catalogue and documentation fixes (mandatory, documentation only)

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

### CP 3.1 — Analytics core, plus revenue, product and returns KPIs (mandatory)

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

### CP 3.2 — Inventory, customers, marketing, expenses and profitability KPIs (mandatory)

| | |
|---|---|
| **Entry** | CP 3.1 merged |
| **Scope** | **Inventory:** stockout days and rate, below-reorder, days of cover, sell-through, inventory value, turnover. **Customers:** active, new, repeat rate, recency, inactive (D-2), `no_purchase_in_window` status (R-6), revenue per customer, top-decile share. **Marketing:** CTR, CPC, CPM, acquisition-attributed CAC, cohort revenue and attributed return on spend (D-3; signups up to 2026-06-01, R-7). **Expenses:** by category, MoM and trailing-3-month change, expense-to-revenue. **Profitability:** COGS, gross profit and margin, realised gross profit (D-4), operating profit (monthly) |
| **Files** | `analytics/kpis/inventory.py`, `customers.py`, `marketing.py`, `expenses.py`, `profitability.py`; updates to `catalogue.py`, `report.py`; tests `tests/analytics/test_inventory.py`, `test_customers.py`, `test_marketing.py`, `test_expenses.py`, `test_profitability.py` |
| **Dependencies** | None new |
| **Tests** | Tiny datasets per family; inventory figures agree with the 2.4 reconciliation (units sold = processed + quarantined); attribution labels present on every marketing result; maturity exclusions; empty `customer_id` excluded from customer KPIs, with coverage reported; slow-test expected values extended |
| **Deliverables** | The complete KPI catalogue implemented |
| **Exit** | Catalogue coverage test (every catalogue ID has a function and a test); expected values approved |
| **Excluded** | Tools, marts, ML, agents |

### CP 3.3 — Tool contract, grounding helper and persisted marts (mandatory)

| | |
|---|---|
| **Entry** | CP 3.2 merged |
| **Scope** | **Tool functions with parameter validation** (catalogue §10): `list_kpis`, `get_kpi`, `get_trend`, `rank`, `compare_periods` (contribution by dimension; contributions sum to the change), `inventory_status`, `customer_activity`, `expense_changes`, `marketing_efficiency`, `data_quality_context`. All return JSON-serialisable results. **`check_grounding(text, results)`:** extracts numbers from text and verifies each matches a cited result value under defined rounding rules. **Persisted daily marts** (business-day, category-day, product-day), with fingerprints and staged publishing; CLI `python -m analytics.marts` |
| **Files** | `analytics/tools.py`, `analytics/grounding.py`, `analytics/marts.py`; tests `tests/analytics/test_tools.py`, `test_grounding.py`, `test_marts.py`, plus isolation for the marts CLI |
| **Dependencies** | None new |
| **Tests** | Every invalid parameter rejected; tool output equals direct KPI calls; contribution identity; grounding accepts a correctly cited text and rejects an invented, altered or uncited number; mart rebuild gives byte-identical output; refusal when inputs change; rollback |
| **Deliverables** | The agent-ready tool contract; marts in `data/analytics/<b>/marts/` |
| **Exit** | Tools documented in the catalogue; all tests green |
| **Excluded** | LangGraph, LLM calls, API, ML |

### CP 3.4 — Agent v0.1: one Analyst agent over the tools (mandatory)

| | |
|---|---|
| **Entry** | CP 3.3 merged; you have placed a Groq API key and model name in `.env` (R-2), which I never touch |
| **Objective** | An end-to-end question → tools → grounded answer, as early as possible |
| **Scope** | One LangGraph Analyst agent (plan → call tools → answer). It may only use the CP 3.3 tools; there is no SQL and no file access. Answers have three sections: **Observed** (with `result_id` citations), **Hypotheses** and **Recommendations**. **The grounding check runs before every answer is returned:** an ungrounded answer is retried once, then returned with a refusal notice. The provider is configurable through `LLM_PROVIDER`. CLI `python -m agents.analyst "question"`. A **benchmark** of 15 business questions whose expected figures come from the analytics tools (not the answer key), used to check correct tool use and grounding |
| **Files** | `agents/__init__.py`, `agents/analyst.py` (graph), `agents/tools.py` (LangChain tool wrappers over `analytics.tools`), `agents/prompts.py`, `agents/llm.py` (provider selection from `.env`), `agents/benchmark.py` with `agents/benchmark_questions.json`; tests `tests/agents/test_tools_binding.py`, `test_analyst_graph.py` (**a fake chat model**, so tests need no network), `test_grounding_enforced.py`, `test_isolation.py` |
| **Dependencies** | `langgraph`, `langchain-core`, `langchain-groq` (R-2); `python-dotenv` is already present |
| **Tests** | Fully offline with a fake model: tool calls are routed and validated; an ungrounded answer is caught; refusal path; no tool outside the contract; isolation. The live benchmark is a manual run, with the report kept in `Claude outputs/` |
| **Deliverables** | A working CLI agent; benchmark report (tool-selection accuracy, grounded-answer rate) |
| **Exit** | Offline tests green; the live benchmark has been run and its results recorded for your review. The rate is recorded, with no pass/fail threshold yet |
| **Excluded** | Investigator, Reporter, supervisor, memory/RAG, API, UI, ML tools |

### CP 3.5 — Feature builders as of a date (mandatory)

| | |
|---|---|
| **Entry** | CP 3.4 merged (or CP 3.3 if you deliberately reorder) |
| **Scope** | `business_day` and `category_day` features (lags of 1/7/14 days; rolling 7/14/28-day windows; day of week; values shifted one day for forecasting); `customer_snapshot(as_of)` (RFM, tenure, purchase-gap statistics, return rate from returns with return_date ≤ as_of, discount share, online share, top-category share, loyalty tier, acquisition channel); `product_day` inventory features. Zero-filling from the inventory calendar. Persisted under `data/analytics/<b>/features/` |
| **Files** | `features/__init__.py`, `features/daily.py`, `features/customers.py`, `features/inventory.py`, `features/build.py` (CLI); tests `tests/features/test_daily.py`, `test_customers.py`, `test_inventory.py`, `test_leakage.py`, `test_isolation.py` |
| **Dependencies** | None new |
| **Tests** | **Leakage:** change or delete every event after `as_of`, and the features stay byte-identical. Schema and dtypes; determinism; no `dq_flags` used (checked by searching the code) |
| **Exit** | Leakage tests green for every builder |
| **Excluded** | Models |

### CP 3.6 — Anomaly detection and customer segmentation (mandatory)

| | |
|---|---|
| **Entry** | CP 3.5 merged; configurations frozen and recorded in a model card before evaluation |
| **Scope** | **Anomalies:** a robust z-score baseline (median/MAD after removing day-of-week effects) vs **Isolation Forest**, both on the business-day and category-day vectors. **Segmentation:** RFM rule segments vs **K-Means** (log-scaled, standardised RFM plus tenure; k from 3 to 6, chosen by silhouette and interpretability) |
| **Files** | `ml/__init__.py`, `ml/anomaly.py`, `ml/segmentation.py`, `ml/cards/` (model cards, Markdown); `evaluation/anomaly_eval.py`; tests `tests/ml/test_anomaly.py`, `test_segmentation.py`, `tests/evaluation/test_anomaly_eval.py` |
| **Dependencies** | `scikit-learn` |
| **Tests** | Determinism (fixed seeds); no future data in fitting; segmentation stability (bootstrap ARI); evaluation through the harness at event level (±1 day), precision, recall and F1, run once |
| **Deliverables** | Model cards; scored outputs (Parquet) under `data/analytics/<b>/models/` |
| **Exit** | Both models reported against their baselines; frozen configurations recorded |
| **Excluded** | Forecasting, inactivity risk, PyTorch |

### CP 3.7 — Revenue forecasting and inactivity risk (mandatory)

| | |
|---|---|
| **Entry** | CP 3.6 merged; configurations frozen |
| **Scope** | **Forecasting** of daily net sales at business and category level, 7 and 14 days ahead. Baselines: seasonal naive (same weekday last week) and the 4-week weekday mean. Model: **XGBoost** pooled across the 7 categories. Rolling-origin backtest over May–June (6 weekly folds); MAE, WAPE and skill vs seasonal naive. **Inactivity risk (D-2):** train cutoff 31 March (label: no order 1 April–31 May); test cutoff 30 April (label: no order 1 May–30 June). Baselines: a recency rule and logistic regression. Model: XGBoost. Metrics: PR-AUC, recall at the top decile, calibration |
| **Files** | `ml/forecast.py`, `ml/inactivity.py`, model cards; tests `tests/ml/test_forecast.py`, `test_inactivity.py` |
| **Dependencies** | `xgboost` |
| **Tests** | Chronological splits asserted; no feature uses data on or after its cutoff; determinism; baselines always reported |
| **Exit** | Model cards with honest comparisons, including "does not beat the baseline" if that's the result |
| **Excluded** | LSTM, per-product forecasting |

### CP 3.8 — Batch scoring, model tools and evaluation report (mandatory)

| | |
|---|---|
| **Entry** | CP 3.7 merged |
| **Scope** | `python -m ml.score` writes anomalies, segments, forecasts and risk scores with fingerprints. New tools `get_anomalies`, `get_segments`, `get_forecast`, `get_inactivity_risk` read **only** the scored Parquet, never training. The Analyst agent gains those tools. A consolidated Stage 3 evaluation report |
| **Files** | `ml/score.py`; `analytics/tools.py` (extended, reading model outputs through `analytics/data.py`); `agents/tools.py` (extended); `docs/stage-3-evaluation.md`; tests `tests/ml/test_score.py`, `tests/analytics/test_model_tools.py`, `tests/agents/test_model_tools_binding.py` |
| **Dependencies** | None new |
| **Exit** | The agent answers model-backed questions with grounding; evaluation report reviewed |
| **Excluded** | Serving, UI |

### CP 3.9 — PyTorch autoencoder comparison (OPTIONAL)

| | |
|---|---|
| **Entry** | CP 3.8 merged **and** you explicitly choose to do it |
| **Scope** | A small dense autoencoder on the same anomaly vectors, CPU only. A three-way comparison with robust-z and Isolation Forest under the identical frozen protocol |
| **Files** | `ml/autoencoder.py`, model card, `tests/ml/test_autoencoder.py` |
| **Dependencies** | `torch` (CPU) |
| **Exit** | Comparison reported; the scoring output is added only if you approve |
| **Excluded** | LSTM, GPU-specific code |

---

## 6. Mandatory vs optional, at a glance

**Mandatory**
- **Documentation:** 3.0.
- **KPIs:** 3.1, 3.2.
- **Tools, grounding and marts:** 3.3.
- **Agent v0.1:** 3.4.
- **Features:** 3.5.
- **Models:**
  - anomaly detection: robust-z vs Isolation Forest;
  - segmentation: RFM rules vs K-Means;
  - forecasting: seasonal naive vs XGBoost;
  - inactivity risk: rule / logistic vs XGBoost.
- **Scoring and evaluation:** 3.8.

**Optional:** the PyTorch autoencoder (3.9).

**Removed:** LSTM, ML for expense anomalies, per-product forecasting, the SQL fallback.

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

## 8. Summary of principles and decisions

- **Order:** KPIs (3.1–3.2), then tools and grounding (3.3), then Agent v0.1 (3.4), then features (3.5), then models
  (3.6–3.7), then scoring and model tools (3.8), then the optional autoencoder (3.9).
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
- **Agent v0.1** uses Groq, configurable through environment variables, and its tests run offline. Multi-agent work is
  Stage 4.
- **Infrastructure:** no PostgreSQL or FastAPI in Stage 3, no LSTM, PyTorch optional, Fashion Retail only.
