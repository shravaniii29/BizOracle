<p align="center">
  <img src="frontend/public/brand/bizoracle-logo.png" alt="BizOracle logo" width="96">
</p>

<h1 align="center">BizOracle</h1>

<p align="center">
  <b>An agentic AI business intelligence platform for fashion-retail MSMEs</b><br>
  Verified KPIs, sales forecasting, anomaly detection and an evidence-grounded AI Analyst, in one web app.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black" alt="React 19">
  <img src="https://img.shields.io/badge/Vite-7-646CFF?logo=vite&logoColor=white" alt="Vite 7">
  <img src="https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white" alt="PostgreSQL">
  <img src="https://img.shields.io/badge/LangGraph-1.2-1C3C3C" alt="LangGraph">
  <img src="https://img.shields.io/badge/XGBoost-3.2-EC6B23" alt="XGBoost">
  <img src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white" alt="pytest">
</p>

> **About the data.** BizOracle runs on a **synthetic** fashion-retail dataset (1 Jan – 30 Jun 2026) produced by
> the project's own generator. It is not real business data, and the platform is not deployed or used by real
> businesses. All figures below come from this synthetic dataset.

## Application preview

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/screenshots/landing-hero.png"><img src="docs/screenshots/landing-hero.png" alt="BizOracle landing page hero section" width="100%"></a>
      <p align="center"><b>Landing page</b><br><sub>The product's promise: validated retail data turned into verified insights, with a direct entry to the dashboard.</sub></p>
    </td>
    <td width="50%" valign="top">
      <a href="docs/screenshots/landing-features.png"><img src="docs/screenshots/landing-features.png" alt="BizOracle capabilities section with six feature cards" width="100%"></a>
      <p align="center"><b>Capabilities</b><br><sub>KPI analytics, Isolation Forest anomaly detection, XGBoost forecasting, customer intelligence, period comparisons and the grounded AI Analyst.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/screenshots/landing-how-it-works.png"><img src="docs/screenshots/landing-how-it-works.png" alt="How BizOracle works: four pipeline stages" width="100%"></a>
      <p align="center"><b>How it works</b><br><sub>Four stages: validate business data, compute audited KPIs, investigate with the AI Analyst, then verify and answer.</sub></p>
    </td>
    <td width="50%" valign="top">
      <a href="docs/screenshots/landing-ai-analyst.png"><img src="docs/screenshots/landing-ai-analyst.png" alt="Grounded AI Analyst components and an illustrative answer flow" width="100%"></a>
      <p align="center"><b>Grounded AI Analyst</b><br><sub>The analytics tool layer, LangGraph Analyst and grounding verifier, with an illustrative question-to-verified-answer flow.</sub></p>
    </td>
  </tr>
</table>

<p align="center"><sub>Click any screenshot to view it at full size.</sub></p>

---

## Contents

- [The problem](#the-problem)
- [What BizOracle does](#what-bizoracle-does)
- [Key numbers](#key-numbers)
- [Architecture](#architecture)
- [Data pipeline](#data-pipeline)
- [Analytics layer: KPIs and tools](#analytics-layer-kpis-and-tools)
- [Machine learning](#machine-learning)
- [AI Analyst](#ai-analyst)
- [Backend and database](#backend-and-database)
- [Frontend](#frontend)
- [Technology stack](#technology-stack)
- [Getting started](#getting-started)
- [API reference](#api-reference)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [License](#license)

---

## The problem

Small and medium businesses record sales, inventory, customer, marketing and expense data, but rarely have analysts
to turn it into decisions. The data is also messy: missing values, duplicates, inconsistent formats and outliers.
Standard dashboards show *what* happened, but not *why*, and give little guidance on what to do next.

## What BizOracle does

| Capability | What it gives the business owner |
|---|---|
| **Data-quality pipeline** | Raw data is profiled, checked, cleaned and validated before anything is computed from it. Every correction, flag and quarantined record is logged. |
| **56 verified KPIs** | Revenue, returns, profitability, inventory, products, customers, marketing and expenses, each with one documented definition. |
| **Interactive dashboard** | KPI cards with period comparisons, trends, rankings, inventory alerts and customer, marketing and expense views. |
| **Sales forecasting (XGBoost)** | Daily net sales per category for the 7 days after the data cutoff, backtested against simple baselines. |
| **Anomaly detection (Isolation Forest)** | Unusual business-days, category-days and product-days, each with a plain-language explanation of what deviated and by how much. |
| **AI Analyst (LangGraph + Groq LLM)** | Answers business questions in natural language, using only the 11 analytics tools, and verifies every number before replying. |

## Key numbers

| | |
|---|---|
| Raw records (synthetic) | **255,261** across **7 datasets**: sales, returns, products, customers, inventory, marketing, expenses |
| Records after cleaning | **252,801** (1,965 duplicates removed, 495 quarantined, 9,964 corrections) |
| Catalogue | **405 products** in 7 categories, **12,000 customers**, 181 days |
| KPIs | **56**, each with one documented definition |
| Analytics tools | **11** read-only tools shared by the dashboard API and the AI Analyst |
| Dashboard views | **8** app views plus a public landing page |
| Automated tests | **990+** pytest test functions |

## Architecture

```mermaid
flowchart LR
    subgraph Data["Data layer"]
        G["Synthetic data generator<br/>(7 datasets)"] --> Q["Quality pipeline<br/>profile, detect, clean, validate"]
        Q --> P[("Processed Parquet")]
        P --> M[("Daily marts<br/>business, category, product")]
    end

    subgraph Analytics["Analytics layer"]
        K["KPI engine<br/>56 KPIs"] --> T["11 read-only<br/>analytics tools"]
    end

    subgraph ML["ML layer (offline training)"]
        X["XGBoost forecast"]
        I["Isolation Forest<br/>anomaly models"]
    end

    P --> K
    M --> T
    M --> X
    M --> I

    subgraph API["FastAPI backend"]
        D["Dashboard endpoints"]
        A["AI Analyst<br/>(LangGraph)"]
        S["ML endpoints"]
    end

    T --> D
    T --> A
    X --> S
    I --> S
    A <--> LLM["Groq LLM"]
    A <--> DB[("PostgreSQL<br/>conversations")]

    D --> UI["React + Vite dashboard"]
    A --> UI
    S --> UI
```

**Design principles**

- **One source of truth for numbers.** Every figure on the dashboard and in the Analyst's answers comes from the
  same KPI engine and tools. No page or agent computes metrics on its own.
- **Tools, not SQL.** The AI Analyst can only call the 11 validated analytics tools. It has no SQL or file access.
- **Models trained offline.** Forecasts and anomaly flags are produced by a training command and saved with a
  checksum manifest. The API only reads them, so no page waits on a model.
- **Evaluation data kept separate.** The generator also writes an answer key of the issues it injected. It is
  used only by the evaluation code. The backend, analytics tools, ML models and Analyst never read it, and
  automated tests check that.

## Data pipeline

```mermaid
flowchart LR
    R["Raw CSV<br/>255,261 records"] --> PR["Profiling"]
    PR --> DE["Detection<br/>16,592 findings"]
    DE --> CL["Cleaning<br/>correct, flag,<br/>de-duplicate, quarantine"]
    CL --> VA["Post-cleaning validation<br/>gate: PASS_WITH_WARNINGS"]
    VA --> PQ[("Processed Parquet<br/>252,801 records")]
    PQ --> MA[("Verified daily marts")]
```

1. **Synthetic data generation.** A config-driven generator creates six months of fashion-retail data for 405
   products and 12,000 customers. It deliberately injects realistic data-quality issues (missing values,
   duplicates, inconsistent formats, invalid references and outliers).
2. **Profiling and detection.** Each dataset is profiled and checked against a versioned data contract: schema,
   keys, cross-table references and business rules. The run produced 16,592 findings.
3. **Cleaning.** Rule-based cleaning corrects what it can (9,964 corrections), flags what needs attention, removes
   1,965 duplicates and quarantines 495 records that can't be trusted. Every action is written to a cleaning log.
4. **Validation.** The cleaned data is validated again, including unit reconciliation between sales and inventory
   and money totals. Blocking failures stop the pipeline; other rule violations are reported as warnings.
5. **Marts.** Verified daily marts are built at business, category and product level for the dashboard and the ML
   models. Each mart is tied to the processed data by SHA-256 checksums.

Rules: [`docs/data-quality-rules.md`](docs/data-quality-rules.md),
[`docs/data-cleaning-rules.md`](docs/data-cleaning-rules.md),
[`docs/data-validation-rules.md`](docs/data-validation-rules.md).

## Analytics layer: KPIs and tools

The **KPI engine** (`analytics/`) defines 56 KPIs, grouped into 8 families:

| Family | Examples |
|---|---|
| Revenue and sales | net sales, net realised revenue, orders, average order value, units |
| Returns | refund ratio, returned units, defective-return rate, return-reason mix |
| Profitability | COGS, gross profit, gross margin, operating profit |
| Inventory | stockout rate, items below reorder point, shortage list, days of cover |
| Products and categories | product rankings, underperforming categories |
| Customers | new and active customers, repeat rate, revenue per customer, customer status |
| Marketing | CTR, CPC, attributed CAC, 30-day cohort revenue (labelled acquisition-channel attribution) |
| Expenses | operating expenses, expense change, rising expenses |

Each result carries a deterministic `result_id` and the data fingerprint, so any number can be traced back to the
computation that produced it.

**The 11 analytics tools** are the only way the dashboard API and the AI Analyst read data:

| Tool | Purpose |
|---|---|
| `list_kpis` | The KPI catalogue: definitions, units, dimensions and parameters |
| `get_kpi` | One KPI for a period and filters |
| `get_trend` | A KPI per day, ISO week or month |
| `rank` | Rank products, subcategories or categories by a KPI |
| `compare_periods` | Change between two periods, with exact contributions by dimension |
| `underperforming_categories` | Categories that meet the documented underperformance rule |
| `inventory_status` | Items below reorder point, shortage list, days of cover |
| `customer_activity` | Customer status counts and inactive customers |
| `expense_changes` | Month-over-month expense changes and rising expense categories |
| `marketing_efficiency` | Channel-level marketing metrics |
| `data_quality_context` | Validation gate, warnings and coverage for any dataset and period |

Details: [`docs/stage-3-kpi-catalogue.md`](docs/stage-3-kpi-catalogue.md),
[`docs/metric-definitions.md`](docs/metric-definitions.md), [`docs/stage-3-tools.md`](docs/stage-3-tools.md).

## Machine learning

Both models train offline with one command and read only the verified marts. The data ends on **30 Jun 2026**, so
the forecast covers **1–7 Jul 2026**, the week after the data cutoff. Full method:
[`docs/ml-models.md`](docs/ml-models.md).

### Sales forecasting (XGBoost)

- **Target:** daily net sales (₹) per category, 7 days ahead. The business total is the sum of the 7 categories.
- **Features (17):** calendar (day of week, weekend, day of month), category, net-sales lags at 7, 14, 21 and 28
  days, rolling means and standard deviations, and lagged price and discount rate. Every feature uses data from at
  least 7 days before the forecast date, so nothing leaks from the future.
- **Evaluation:** rolling-origin backtest over the last **8 weeks** (6 May – 30 Jun 2026). Each week is predicted
  by a model trained only on earlier days. Hyperparameters were chosen on the 4 weeks before the backtest.
- **Baselines:** seasonal naive (same weekday last week) and weekday average (same weekday over the previous 4
  weeks).

**Backtest results: business total per day**

| Method | MAE (₹) | RMSE (₹) | R² | WAPE |
|---|---|---|---|---|
| XGBoost | 221,224 | 284,223 | 0.369 | 9.6% |
| Seasonal naive | 242,072 | 299,388 | 0.300 | 10.5% |
| Weekday average (4 weeks) | **206,156** | **272,023** | **0.422** | **9.0%** |

**Backtest results: all category-days**

| Method | MAE (₹) | RMSE (₹) | R² | WAPE |
|---|---|---|---|---|
| XGBoost | 44,532 | 63,819 | 0.859 | 13.5% |
| Seasonal naive | 52,044 | 71,374 | 0.824 | 15.8% |
| Weekday average (4 weeks) | **43,278** | **61,804** | **0.868** | **13.2%** |

XGBoost beats the seasonal-naive baseline, but on this six-month dataset the simple weekday-average baseline is
slightly more accurate. The Forecasting page states this openly instead of hiding it. These are backtest results on
six months of synthetic data and don't establish accuracy for other periods. No prediction intervals are produced.

### Anomaly detection (Isolation Forest)

Three models compare each entity with **its own history**, using robust z-scores (deviation from a trailing median
or same-weekday baseline, scaled by the median absolute deviation):

| Model | Features | Rows scored | Flagged | High | Medium | Low | Seed stability* |
|---|---|---|---|---|---|---|---|
| Business-day | variable cost per order, marketing spend, refund share | 153 | 5 | 4 | 0 | 1 | 0.88 |
| Category-day | net sales, orders, unit price, discount rate, returns, stockout share | 1,071 | 19 | 11 | 1 | 7 | 0.83 |
| Product-day | units sold, inventory–sales gap, receipts, stock vs reorder point, restocked returns | 61,965 | 161 | 7 | 28 | 126 | 0.72 |

\* Mean Jaccard overlap of the flagged sets across 5 random seeds.

- **Detection rule:** a row is reported only if its Isolation Forest score is in the model's top percentile *and*
  at least one feature has |robust z| ≥ 3.
- **Severity:** High (|z| ≥ 5), Medium (≥ 4), Low (≥ 3). Severity measures **statistical deviation**, not confirmed
  business impact. Flags are unsupervised and should be reviewed before acting.
- **Explanations:** each anomaly states the metric, the observed value and its usual value. For example: "Logistics
  + packaging cost per order was ₹697, above the usual ₹87 (trailing 28-day median)".
- **Checks without labels:** sensitivity at ½×, 1×, 2× and 4× the candidate rate, and stability across seeds.

## AI Analyst

The AI Analyst is a **LangGraph** workflow that answers questions such as *"What was net realised revenue in
June 2026?"* or *"Which categories are underperforming?"*.

```mermaid
flowchart LR
    Q["Question"] --> IN["Intake<br/>route and plan"]
    IN -->|ambiguous| CQ["Ask to clarify"]
    IN -->|out of scope| RF["Refuse"]
    IN --> PL["Plan"] --> AC["Act<br/>LLM picks tools"]
    AC --> EX["Execute<br/>11 analytics tools"]
    EX --> AC
    AC --> CO["Compose answer"]
    CO --> VE["Verify<br/>every number grounded"]
    VE -->|verified| OUT["Answer"]
    VE -->|failed| CO
```

- **Evidence-grounded.** Answers have three sections: **Observed** (facts, each citing a tool `result_id`),
  **Hypotheses** and **Recommendations**. A verifier checks that every number in Observed matches a tool result,
  and that causes are never stated as facts. If verification fails twice, a code-formatted answer built only from
  the tool results is returned instead.
- **Controlled access.** The Analyst uses only the 11 analytics tools: no SQL, no file access and no access to the
  evaluation answer key. Questions outside the data window or asking for SQL or files are refused.
- **Bounded cost.** Each question is limited to 6 tool calls, 10 model calls and 120 seconds. A rate governor and
  retry policy keep usage within the Groq free tier.
- **Conversations.** Each user conversation gets its own Analyst instance with short-term memory of its last 5
  turns. Conversations and turns are stored in PostgreSQL.
- **Model.** Groq via `langchain-groq`; the model id is configurable (`LLM_MODEL`), for example
  `openai/gpt-oss-120b`.

Details: [`docs/stage-3-agent.md`](docs/stage-3-agent.md).

## Backend and database

- **FastAPI** application factory (`backend/app/`) with routes for health, dashboard, Analyst and ML.
- **Consistent responses:** every endpoint returns `{"ok": true, "data": …}` or
  `{"ok": false, "error": {type, message, parameter, allowed}}`.
- **Fails safely.** Startup never crashes on missing data, an unreachable database, a missing LLM key or untrained
  models. Each part reports its own state, and only the endpoints that need it answer `503`.
- **Data in memory, application state in PostgreSQL.** The verified dataset and marts are loaded once at startup.
  PostgreSQL (via SQLAlchemy and psycopg) stores only Analyst conversations and turns. Automated tests use SQLite.
- **ML outputs are verified at startup.** The backend checks the SHA-256 of every saved model file and refuses
  outputs trained on different data than the dataset it loaded.

Details: [`docs/backend-api.md`](docs/backend-api.md).

## Frontend

A **React 19 + Vite** single-page app, styled with plain CSS Modules and design tokens, with charts in
**Recharts**. It computes no metrics itself and reads everything from the API.

| Path | View | What it shows |
|---|---|---|
| `/` | Landing page | Product overview with live headline KPIs |
| `/app` | Overview | KPI cards, revenue trend, category mix, alerts, recent Analyst conversations |
| `/app/sales` | Sales & Revenue | Sales trends, top products, returns, expenses |
| `/app/inventory` | Inventory | Items below reorder point, shortages, days of cover, stockout rate |
| `/app/customers` | Customer Insights | Customer status, new and active customers, repeat rate |
| `/app/marketing` | Marketing | Channel metrics and trends |
| `/app/forecasting` | Forecasting | Actual vs backtest vs forecast chart, forecast table, baseline comparison, model card |
| `/app/anomalies` | Anomaly Detection | Severity filters, anomaly list with explanations and context charts |
| `/app/analyst` | AI Analyst | Chat with cited, verified answers and saved conversations |

The layout is responsive from mobile (360 px) to desktop. The ML pages show the data cutoff, a notice that the data
is not current, and clear loading, empty and unavailable states.

## Technology stack

| Layer | Technologies |
|---|---|
| Data engineering | Python 3.11, Pandas, NumPy, PyArrow / Parquet |
| Analytics | Custom KPI engine and tool layer (Python) |
| Machine learning | XGBoost 3.2, scikit-learn 1.9 (Isolation Forest), joblib |
| Agentic AI | LangGraph 1.2, LangChain Core, langchain-groq (Groq LLM API) |
| Backend | FastAPI, Uvicorn, SQLAlchemy 2.1, psycopg 3 |
| Database | PostgreSQL 17 (SQLite for tests) |
| Frontend | React 19, Vite 7, Recharts 3, CSS Modules |
| Testing | pytest |

## Getting started

### Prerequisites

- Python **3.11**
- Node.js **20.19+** or **22.12+**
- PostgreSQL **17** (for saving Analyst conversations)
- A Groq API key (for the AI Analyst only; the dashboard and ML pages work without it)

### 1. Install

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Commands are shown for Windows. On macOS or Linux use `python3.11 -m venv .venv` and `source .venv/bin/activate`.

Edit `.env` and set `DATABASE_URL`, `GROQ_API_KEY` and `LLM_MODEL`. Never commit `.env`. PostgreSQL setup steps are
in [`docs/backend-api.md`](docs/backend-api.md).

### 2. Build the data

The data files are not in the repository, so generate them and run the pipeline:

```bash
python -m pipeline.generate.run --business fashion_retail
python -m pipeline.quality.detect --business fashion_retail
python -m pipeline.quality.clean --business fashion_retail
python -m pipeline.quality.validate --business fashion_retail
python -m analytics.marts --business fashion_retail
```

### 3. Train the ML models

```bash
python -m ml.training.train --business fashion_retail
```

This writes the models, forecasts, anomalies and an evaluation report to `ml/artifacts/fashion_retail/` and
`ml/eval/fashion_retail-report.md`.

### 4. Start the backend

```bash
python -m uvicorn backend.app.main:create_app --factory --reload --port 8000
```

- Health check: http://localhost:8000/api/health
- Interactive API docs: http://localhost:8000/docs

### 5. Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server forwards `/api` to the backend on port 8000.

### Optional: the Analyst from the command line

```bash
python -m agents.analyst "What was net realised revenue in June 2026?"
```

## API reference

All endpoints are read-only `GET` requests unless marked otherwise. Interactive documentation is available at
`/docs` when the backend is running.

| Endpoint | Returns |
|---|---|
| `GET /api/health` | Status of the data, database and Analyst |
| `GET /api/meta` | Business, data window, filter values and the KPI list |
| `GET /api/kpis` | The KPI catalogue |
| `GET /api/kpis/{kpi_id}` | One KPI for a period and filters |
| `GET /api/dashboard/summary` | KPI cards, each compared with the previous period |
| `GET /api/dashboard/trends` | A KPI per day, week or month |
| `GET /api/dashboard/categories` | Category ranking and underperforming categories |
| `GET /api/dashboard/products` | Product ranking (top 1–50) |
| `GET /api/dashboard/customers` | Customer status and customer KPIs |
| `GET /api/dashboard/inventory` | Below reorder, shortage list, days of cover, stockout rate |
| `GET /api/dashboard/returns` | Refund ratio, returned units, defective rate, return reasons |
| `GET /api/dashboard/expenses` | Expense change, rising expenses, expense breakdown |
| `GET /api/dashboard/marketing` | Channel marketing metrics |
| `GET /api/dashboard/data-quality` | Validation gate, warnings and coverage |
| `POST /api/analyst/chat` | Ask the AI Analyst a question |
| `GET /api/analyst/conversations` | The caller's conversations |
| `GET /api/analyst/conversations/{id}` | One conversation with its turns |
| `GET /api/ml/forecast` | Forecast, history, backtest and metrics (`category`, `horizon` 1–7) |
| `GET /api/ml/anomalies` | Anomalies with filters (`start`, `end`, `entity_type`, `category`, `severity`) |
| `GET /api/ml/anomalies/{id}` | One anomaly with its context series |

## Project structure

```
BizOracle/
├── pipeline/
│   ├── generate/        synthetic fashion-retail data generator
│   ├── ingestion/       raw file reading and checksums
│   └── quality/         profiling, detection, cleaning and validation
├── core/                shared metric definitions and paths
├── analytics/           KPI engine, 11 analytics tools, grounding check, daily marts
├── ml/
│   ├── data.py          verified mart loading
│   ├── features.py      forecast and anomaly features
│   ├── forecasting.py   XGBoost model, baselines, backtest
│   ├── anomalies.py     Isolation Forest models, detection rule, explanations
│   ├── training/        training command
│   └── eval/            evaluation report
├── agents/              LangGraph AI Analyst, LLM client, verifier, rate governor, benchmark
├── backend/app/         FastAPI app: routes, services, schemas, database
├── frontend/            React + Vite web app
├── evaluation/          evaluation harness (the only reader of the answer key)
├── tests/               pytest suite
├── docs/                design and reference documentation
└── requirements.txt
```

## Testing

```bash
pytest
```

The suite has 990+ test functions across the pipeline, data quality, analytics, agent, backend and ML code. It runs
offline: the Analyst tests use a scripted model instead of calling Groq, and the ML tests use small synthetic
inputs.

## Limitations

- **Synthetic data.** The results describe six months of generated data, not a real business. The forecast is for
  the week after 30 Jun 2026 and does not describe the present.
- **Forecast accuracy.** On this dataset, the weekday-average baseline is slightly more accurate than XGBoost for
  the business total.
- **Unlabelled anomalies.** Anomaly flags are unsupervised. Some will be ordinary events such as a planned restock,
  so review them before acting.
- **Single business, single process.** The app covers one fashion-retail business and runs as one backend worker.
- **No authentication.** Analyst conversations are separated per browser session, but there is no user login.
- **LLM rate limits.** The Analyst runs on the Groq free tier, which limits how many questions can be answered per
  day.
- **Not deployed.** The project runs locally.

## Documentation

| Document | Contents |
|---|---|
| [`docs/data-quality-rules.md`](docs/data-quality-rules.md) | Data-quality checks and the data contract |
| [`docs/data-cleaning-rules.md`](docs/data-cleaning-rules.md) | Cleaning rules and actions |
| [`docs/data-validation-rules.md`](docs/data-validation-rules.md) | Post-cleaning validation |
| [`docs/metric-definitions.md`](docs/metric-definitions.md) | Core metric definitions |
| [`docs/stage-3-kpi-catalogue.md`](docs/stage-3-kpi-catalogue.md) | The 56 KPIs |
| [`docs/stage-3-tools.md`](docs/stage-3-tools.md) | Analytics tools, grounding check and marts |
| [`docs/stage-3-agent.md`](docs/stage-3-agent.md) | AI Analyst architecture, limits and benchmark |
| [`docs/backend-api.md`](docs/backend-api.md) | Backend setup and API |
| [`docs/ml-models.md`](docs/ml-models.md) | Forecasting and anomaly detection |
| [`frontend/README.md`](frontend/README.md) | Frontend setup and pages |

## License

BizOracle's source code and documentation are released under the [MIT License](LICENSE).

---

<p align="center">Built by <a href="https://github.com/shravaniii29">Shravani Bhole</a> · B.Tech Artificial Intelligence & Data Science</p>
