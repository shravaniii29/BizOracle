# ML models: sales forecasting and anomaly detection

BizOracle trains two kinds of model on the verified Fashion Retail data (1 Jan – 30 Jun 2026):

- **XGBoost** forecasts daily net sales per category for the 7 days after the data cutoff.
- **Isolation Forest** flags unusual business-days, category-days and product-days.

Both are trained offline by one command. The backend serves the saved outputs, and the dashboard shows them on
the **Forecasting** and **Anomaly Detection** pages.

## Data and the data cutoff

- **Inputs:** the three verified daily marts (`data/analytics/fashion_retail/marts/`: business-day, category-day,
  product-day) and the processed expenses. They are read through the analytics layer:
  - `analytics.data.load_dataset` verifies the processed tables;
  - the marts are accepted only if their manifest matches that verified fingerprint and each file's SHA-256
    (`ml/data.py`).
  - Nothing is re-aggregated.
- **Data cutoff:** the data ends on 30 Jun 2026. The forecast covers **1–7 Jul 2026, the week after the
  cutoff**, not the current week.
  - The API and pages show the cutoff and how many days ago it was.
  - Nothing describes current business performance.
- **Answer key:** the ML code never reads the evaluation answer key or the files that created it. A test checks
  that the `ml/` code never names them, and the session-wide test guard refuses any such read.

## Forecasting (XGBoost)

| | |
|---|---|
| Target | `net_sales` (₹, gross sales − discounts) per category per day; the business total is the sum of the 7 categories |
| Horizon | 7 days, direct: every feature for date *d* uses data from *d − 7* or earlier |
| Model | one XGBoost regressor (native API) across all categories, `reg:squarederror`, single-threaded, seed 0 |

**Features (17):**
- calendar: day of week, weekend flag, day of month;
- category (one-hot);
- net sales 7, 14, 21 and 28 days earlier, and their mean (the same-weekday average);
- 7- and 28-day mean and standard deviation, ending 7 days earlier;
- average unit price and discount rate from 7 days earlier.

**Not used:**
- same-day values such as orders and units, which would leak the answer;
- month, because six months cannot teach a yearly pattern;
- festival or holiday flags, which are unverified for this dataset.

**Evaluation (rolling origin):**
1. **Backtest:** the last 8 weeks (6 May – 30 Jun) are predicted one 7-day block at a time. Each block is
   predicted by a model trained only on the days before it, so the training window expands.
2. **Tuning:** hyperparameters (depth 2–4, learning rate 0.05/0.1, 150/300 trees) are chosen once, by mean MAE
   on the 4 weeks before the backtest.
3. **Baselines:**
   - seasonal naive: the same weekday last week;
   - weekday average: the same weekday over the previous 4 weeks.
4. **Metrics:** MAE, RMSE, R² and WAPE (Σ|error| ÷ Σ|actual|), for every category-day, each category and the
   business total per day.
   - Category-day R² includes the differences between categories; the business-total R² is the stricter
     measure.
5. **Final model:** trained on all usable days to produce the July forecast.

Results are reported as they come out, including when a baseline beats XGBoost: the Forecasting page says so in
words. **No prediction intervals** are produced, because 181 days of data do not support them; the backtest error
is shown next to the forecast instead.

## Anomaly detection (Isolation Forest)

Each model compares an entity only with **its own history** before the day being scored. Every metric becomes a
robust z-score:

> (value − baseline) ÷ spread

- **Baseline:** a trailing 28-day median, a trailing mean for counts, or the same-weekday median of the previous
  4 weeks for sales.
- **Spread:** 1.4826 × the trailing median absolute deviation.
- **Floor on the spread:** a flat history cannot make every change look infinite. Counts use √(mean + 1).
- **Warm-up:** the first 28 days are history only, so scoring starts on 29 Jan.

| Model | Rows scored | Features |
|---|---|---|
| Business-day | ~153 | logistics + packaging cost per order, marketing spend, refunds ÷ net sales |
| Category-day | ~1,071 | net sales, orders (same-weekday median), average unit price, discount rate, returned units (against the expected count from the trailing return rate), share of products out of stock |
| Product-day | ~62,000 | units sold, inventory-vs-sales unit gap (only if it is ever non-zero), units received (on receipt days, against earlier receipts), closing stock ÷ reorder point, restocked returns (against the expected count); stockout flag as a model input |

**Inventory notes:**
- Inventory `units_returned` counts only restockable returns, on the return date; defective returns are never
  restocked.
- Closing = opening + received + returned − sold holds on every inventory row, so a stock-flow mismatch feature
  would always be zero and is not used.

**Sparse products and zero-sales days:**
- Count features use the √(mean + 1) spread floor. A zero day for a product averaging 2 units is normal
  (z ≈ −1.2); for one averaging 20 it is not (z ≈ −4.4).
- On a stockout day, low sales are not treated as a demand drop (the units z-score is set to 0).
- Missing inventory rows are neutral, and never a flag reason.
- Returns are compared with the count expected from the product's own trailing return rate, so one return is not
  an anomaly.

### Detection rule

| Step | Rule |
|---|---|
| 1. Candidate | The Isolation Forest score is in the model's top percentile: business 3 %, category 2 %, product 0.5 % of scored rows. Scores have no units and are only comparable within one model. |
| 2. Evidence | At least one feature has \|robust z\| ≥ 3. A candidate without one is not reported; it is counted in the evaluation as "without evidence". |
| 3. Severity | Absolute, on the largest \|robust z\|: **High ≥ 5, Medium ≥ 4, Low ≥ 3**. Levels are never forced; a model may report no High anomaly. |

**Severity measures statistical deviation from the entity's own history.** It is not a confirmed problem and
not a measure of financial or business impact. Isolation Forest scores are unsupervised; there are no verified
labels.

Each anomaly carries:
- the entity type and id, category and date;
- the top metric with its observed and reference values (no reference is given without enough history);
- every evidence feature with its z-score;
- the Isolation Forest score and its percentile, and the severity;
- a plain-language explanation;
- a 22-day context series.

**Evaluation (no labels used):**
- score quantiles;
- candidate and flag counts, including candidates without evidence and evidence without a high score;
- sensitivity at ½×, 1×, 2× and 4× the candidate rate (counts, severity mix and overlap);
- stability across 5 random seeds (pairwise Jaccard of the flagged sets);
- the five highest-scoring examples per model.

## Code and artifacts

```
ml/data.py               verified marts + daily variable expenses
ml/features.py           forecast features (7-day shift rule) and anomaly z-score features
ml/forecasting.py        XGBoost wrapper, baselines, metrics, tuning, rolling backtest, forecast
ml/anomalies.py          Isolation Forest fit/score, detection rule, explanations, evaluation
ml/training/train.py     trains both, writes artifacts and the report
ml/eval/<business>-report.md                         the evaluation in plain words (regenerated)
ml/artifacts/<business>/forecast/                    model.json, model_card.json, evaluation.json, output.json
ml/artifacts/<business>/anomalies/                   <type>_iforest.joblib, model_card.json, evaluation.json, anomalies.json
ml/artifacts/<business>/manifest.json                SHA-256 of every file, data fingerprint, cutoff
```

- New artifacts are written to a temporary folder and swapped in only when training succeeded. The previous set
  is kept as `<business>.previous`.
- Artifacts are git-ignored (`ml/artifacts/*`); the report is a small text file.

## API (read-only)

| Endpoint | Returns |
|---|---|
| `GET /api/ml/forecast?category=&horizon=1-7&history_days=7-181` | forecast after the cutoff, history, backtest predictions, metrics for all three methods, best method, model information, data-cutoff notice |
| `GET /api/ml/anomalies?start=&end=&entity_type=&category=&severity=&limit=&offset=` | anomalies sorted by severity then \|z\|, counts by severity and level, model rule, disclaimer |
| `GET /api/ml/anomalies/{id}` | one anomaly with its context series |

- **Startup:** the backend reads the artifact set once at startup. It checks every file's SHA-256 and refuses a
  set trained on different data than the dataset it loaded.
- **When unavailable:** the endpoints answer `503 model_unavailable`, with the reason. The rest of the API is
  unaffected.
- **Conventions:** responses use the S1 envelope and error conventions (422 for bad parameters, 404 for an
  unknown anomaly).

## Retraining

From the project folder, after the marts are current (`python -m analytics.marts --business fashion_retail
--check`):

```
.venv\Scripts\python.exe -m ml.training.train --business fashion_retail
```

Then restart the backend. Training is single-threaded and takes a few minutes at most.

## Limitations

- **Data length:** six months of data with one cutoff. The backtest shows behaviour on May–June 2026 only and does
  not establish accuracy for other periods or seasons. Yearly seasonality and festivals are not modelled.
- **Forecast scope:** the forecast is for the week after 30 Jun 2026. With no newer data it cannot describe
  today.
- **No intervals:** the forecast has no prediction intervals.
- **Unlabelled anomalies:** anomaly flags are unsupervised and unverified. Some flags will be ordinary events
  (for example a planned restock or a promotion), so review them before acting.
- **Return timing:** returns are counted on the return date, so return-based features compare against same-day
  sales, which is an approximation.
- **Expense coverage:** expense anomalies cover only daily variable costs (logistics and packaging). Monthly fixed
  costs are not daily signals.
