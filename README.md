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
| Frontend         | React, Vite, CSS / Bootstrap, Recharts         |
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
cleaning and data quality reports → storage (raw archive, PostgreSQL, Parquet)
→ feature engineering and model training → batch scoring writes predictions into
PostgreSQL, so dashboards never wait on a model.

**Application & agents.** The React frontend talks to FastAPI. Dashboard pages
read PostgreSQL directly with no LLM involved. Chat questions go to a LangGraph
**Supervisor**, which routes to one of three specialists – **Analyst** (KPIs,
trends), **Investigator** (root cause) or **Reporter** (recommendations, reports) –
and returns one evidence-backed answer. All specialists share a read-only tool
layer: parameterised queries, data quality tools, ML tools, and a guarded
SELECT-only SQL fallback.

### Data access boundaries

- `data/ground_truth/` is used **only** by the evaluation harness. It is never
  loaded into PostgreSQL and is never reachable by the agents or the backend.
- Agents have read-only access through the shared tool layer. They cannot modify data.

## Repository structure

```
backend/app/    FastAPI app: routes, services, schemas, db
data/           raw, processed, external (git-ignored); samples, ground_truth
pipeline/       generate (synthetic data), ingestion, quality
ml/             models, training, eval, artifacts (git-ignored)
agents/         graph (LangGraph), tools, prompts, eval
tests/          Pytest suite
docs/           architecture diagrams and documentation
frontend/       React + Vite app (created during the frontend phase)
```

## Planned features

- Data quality assessment with before/after reports.
- Revenue forecasting (XGBoost), churn prediction (XGBoost / Random Forest),
  anomaly detection (Isolation Forest), customer segmentation (K-Means on RFM),
  and PyTorch LSTM / autoencoder models compared against these baselines.
- Four LangGraph agents producing evidence-backed recommendations.
- Dashboard, business workspace, AI analyst chat, predictions, data quality and
  reports pages.
- Evaluation: data quality detection rate, forecast MAE, churn F1, anomaly
  precision/recall/F1, and agent root-cause accuracy on a 30–40 question benchmark.

## Development roadmap

### v0.1 – Fashion Retail proof of concept (current milestone)

- Synthetic Fashion Retail data generator with injected issues and a ground-truth log
- Data quality assessment, cleaning and data quality report
- PostgreSQL integration for clean tables and data quality reports
- Parameterised, read-only query tools
- One LangGraph **Business Analyst Agent** answering KPI and trend questions

### Later milestones

- Remaining four businesses and UCI Online Retail II
- ML and DL models with batch scoring
- Full agent team: Supervisor, Investigator and Reporter, plus data quality,
  ML and guarded SQL tools
- FastAPI analytics and chat APIs with the React frontend
- Evaluation harness, results and final report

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

Frontend setup instructions will be added during the frontend phase.

## Status

Project foundation in place. v0.1 (Fashion Retail) is next.
