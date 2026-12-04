# BizOracle

**Agentic AI-Powered Business Intelligence and Decision Support System**

Final-year B.Tech project – Artificial Intelligence & Data Science.

## Problem statement

Small and medium businesses collect sales, inventory, expense and customer data
but rarely have the analysts to turn it into decisions. Their data is also messy:
missing values, duplicates, inconsistent formats and outliers. Standard
dashboards show *what* happened, not *why*, and give no actionable guidance.

## Proposed solution

BizOracle combines a data quality pipeline, predictive ML/DL models and a team of
LangGraph AI agents behind a web application. A business owner can view KPIs,
forecasts and data quality reports, or ask questions in plain language. The agents
investigate using read-only tools over clean data and model outputs, and return
evidence-backed answers and recommendations.

### Datasets

- **Five simulated businesses** – Fashion Retail, Cafe, Electronics Store, Grocery
  Store and E-commerce – produced by a config-driven generator that deliberately
  injects data quality issues and logs each one as ground truth.
- **UCI Online Retail II** – an independent real-world dataset (no ground truth),
  stored locally and not committed to the repository.

## Technology stack

| Layer            | Tools                                          |
|------------------|------------------------------------------------|
| Frontend         | React, Vite, CSS Modules / plain CSS, Recharts (no Bootstrap or Tailwind) |
| Backend          | Python, FastAPI, PostgreSQL, SQLAlchemy        |
| Data engineering | Pandas, NumPy, PyArrow / Parquet               |
| Machine learning | Scikit-learn, XGBoost                          |
| Deep learning    | PyTorch                                        |
| Agentic AI       | LangChain, LangGraph, external LLM API (Gemini / Groq / OpenAI) |
| Testing          | Pytest                                         |

## Architecture

Full diagrams are in [`docs/architecture/`](docs/architecture/):

- [Data & Model Architecture](docs/architecture/data-model-architecture.png)
- [Application & Agent Architecture](docs/architecture/application-agent-architecture.png)

**Data & models.** Sources → ingestion, schema validation, quality assessment,
cleaning and data quality reports → storage (raw archive and processed Parquet;
PostgreSQL arrives in the later serving stage) → analytics layer (deterministic
KPIs and read-only tools) → feature engineering and model training → batch
scoring writes predictions to Parquet (later also PostgreSQL), so dashboards and
agents never wait on a model.

**Application & agents.** The React frontend talks to FastAPI. Dashboard pages
read PostgreSQL directly with no LLM involved. Chat questions go to a LangGraph
**Supervisor**, which routes to one of three specialists – **Analyst** (KPIs,
trends), **Investigator** (root cause) or **Reporter** (recommendations, reports) –
and returns one evidence-backed answer. All specialists share a read-only tool
layer: validated analytics tools (KPIs, trends, rankings, period comparisons),
data quality context and ML output tools. There is no SQL access: agents can
only call these tools, and every number in an answer must match a cited tool
result. The first agent is a single Analyst (Stage 3, Agent v0.1); the
Supervisor, Investigator and Reporter follow in Stage 4.

### Data access boundaries

- `data/ground_truth/` is used **only** by the evaluation harness. It is never
  loaded into PostgreSQL and is never reachable by the agents or the backend.
- Agents have read-only access through the shared tool layer. They cannot modify data.

## Repository structure

```
backend/app/    FastAPI app: routes, services, schemas, db
data/           raw, processed, analytics, external (git-ignored); samples, ground_truth
pipeline/       generate (synthetic data), ingestion, quality
analytics/      KPI engine and read-only analytical tools (the only reader of processed data)
features/       as-of-date feature builders for the ML models
ml/             models, training, eval, artifacts (git-ignored)
agents/         graph (LangGraph), tools, prompts, eval
tests/          Pytest suite
docs/           architecture diagrams and documentation
frontend/       React + Vite app (created during the frontend phase)
```

## Planned features

- Data quality assessment with before/after reports.
- Revenue forecasting (XGBoost vs a seasonal-naive baseline), inactivity-risk
  prediction (XGBoost vs a recency rule and logistic regression), anomaly
  detection (Isolation Forest vs a robust z-score baseline), customer
  segmentation (K-Means vs RFM rules), and an optional small PyTorch
  autoencoder compared against the anomaly baselines.
- LangGraph agents (the Analyst first; then Supervisor, Investigator and
  Reporter) producing evidence-backed, grounded answers.
- Dashboard, business workspace, AI analyst chat, predictions, data quality and
  reports pages.
- Evaluation: data quality detection rate, forecast MAE, inactivity-risk PR-AUC / F1, anomaly
  precision/recall/F1, and agent root-cause accuracy on a 30–40 question benchmark.

## Development roadmap

### Stages 1–2 – done

- Synthetic Fashion Retail data generator with injected issues and a ground-truth log
- Data quality profiling, detection, cleaning and post-cleaning validation

### Stage 3 – Business Intelligence Foundation (current)

Follows [`docs/stage-3-roadmap.md`](docs/stage-3-roadmap.md):

- KPI engine and validated, read-only analytics tools
- Agent v0.1: one LangGraph **Business Analyst Agent** over those tools
- Feature builders and baseline ML models with batch scoring

### Stage 4

- Multi-agent team: Supervisor, Investigator and Reporter

### Later (order to be decided)

- Serving stage (S1): FastAPI backend with PostgreSQL and SQLAlchemy, see [`docs/backend-api.md`](docs/backend-api.md)
- React frontend
- Remaining four businesses and UCI Online Retail II
- Final evaluation, results and report

## Setup (Windows)

Requires **Python 3.11**.

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Once the initial tests have been created, run the test suite with:

```bash
pytest
```

### Backend API

Install PostgreSQL 17 and set `DATABASE_URL` in `.env` (step-by-step instructions in
[`docs/backend-api.md`](docs/backend-api.md)), then start the API from the project folder:

```bash
python -m uvicorn backend.app.main:create_app --factory --reload --port 8000
```

Health check: http://localhost:8000/api/health. Interactive API documentation: http://localhost:8000/docs.

Frontend setup instructions will be added during the frontend phase.

## Status

Project foundation in place. v0.1 (Fashion Retail) is next.
