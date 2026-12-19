# BizOracle — model inventory

Every machine-learning model in the current application (Fashion Retail). All four come from one training run
(`python -m ml.training.train --business fashion_retail`) and are listed with their SHA-256 in
`ml/artifacts/fashion_retail/manifest.json`. The artifacts are git-ignored; retraining replaces them.

| Model | What it does | Artifact | Used by | Status |
|---|---|---|---|---|
| XGBoost forecaster | Daily net sales (₹) per category, 7 days after the data cutoff; business total = sum of the 7 categories | `forecast/model.json` (+ `output.json`, `evaluation.json`, `model_card.json`) | Forecasting page, `GET /api/ml/forecast` | Active |
| Isolation Forest — business-day | One row per day: variable cost (logistics + packaging) per order, marketing spend, refunds ÷ net sales | `anomalies/business_iforest.joblib` | Anomaly Detection page, `GET /api/ml/anomalies` | Active |
| Isolation Forest — category-day | One row per category per day: net sales, orders, average unit price, discount rate, returned units, share of products out of stock | `anomalies/category_iforest.joblib` | Anomaly Detection page, `GET /api/ml/anomalies` | Active |
| Isolation Forest — product-day | One row per product per day: units sold, inventory–sales unit gap, units received, closing stock ÷ reorder point, restocked returns; stockout flag as a model input | `anomalies/product_iforest.joblib` | Anomaly Detection page, `GET /api/ml/anomalies` | Active |

Each Isolation Forest flags a row only when its score is in the model's top percentile (business 3 %, category
2 %, product 0.5 % of scored rows) **and** at least one feature has |robust z| ≥ 3. The first 28 days are history
only and are not scored.

## Not models in this sense

- **AI Analyst** (`agents/`): a LangGraph workflow around a hosted LLM (Groq). It is not trained here; it is measured
  by its own question benchmark (`python -m agents.benchmark`), not by the model evaluations in this folder.
- **Baselines** (seasonal naive, 4-week weekday average): simple rules computed inside the forecast backtest for
  comparison, not saved models.

## Not built

No K-Means, logistic-regression, PyTorch or other models exist in the code. They appeared in early plans and were
dropped before implementation (`ml/models/` is empty). There are no experimental, deprecated or trained-but-unused
models to evaluate.

## Evaluations in this folder

| Model | Evaluation | Command |
|---|---|---|
| XGBoost forecaster | Independent recomputation of the rolling-origin backtest (MAE, RMSE, R², WAPE, bias, MAPE when valid) vs both baselines, from the saved predictions | `python -m evaluation.forecasting.evaluate --business fashion_retail` |
| Isolation Forests | Not yet implemented (needs the answer-key matching rules first) | — |
