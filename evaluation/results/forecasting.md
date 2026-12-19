# Forecast evaluation — fashion_retail

Generated 2026-12-19 13:49 UTC by `python -m evaluation.forecasting.evaluate --business fashion_retail`. Recomputed from the saved backtest predictions; nothing was retrained.

## Model and data

| | |
|---|---|
| Model | XGBoost, `forecast-2026-12-05-6878883d` (trained 2026-12-05T17:52:40+00:00) |
| Target | daily net_sales (₹) per category; business total = sum of 7 categories |
| Data window / cutoff | 2026-01-01 to 2026-06-30 / 2026-06-30 |
| Data fingerprint | `6878883d7ff8127f…` |
| Backtest | 8 rolling-origin folds of 7 days, 2026-05-06 to 2026-06-30 |
| Evaluated rows | 392 category-days; 56 business-days |

## Integrity and leakage checks (all passed)

- SHA-256 of `forecast/output.json`, `forecast/evaluation.json` and `forecast/model.json` match `manifest.json`.
- Every fold's origin is the day before its first predicted date; folds are consecutive, non-overlapping and in time order; no predicted date is after the data cutoff.
- By design (`ml/features.py`), every feature for date d uses data from d−7 or earlier, and each fold's model is trained only on days before the fold (`ml/forecasting.py`). This script checks the stored structure; it does not re-run training.
- Days missing a category in the backtest: 0. Backtest actuals that disagree with the stored history: 0.

## Business total per day

| Method | n | MAE | RMSE | R² | WAPE | Bias (mean) | Bias (% of actual) | MAPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 56 | ₹221,224 | ₹284,223 | 0.369 | 9.6% | +₹68,759 | +3.0% | 10.0% |
| Seasonal naive (same weekday last week) | 56 | ₹242,072 | ₹299,388 | 0.300 | 10.5% | +₹10,180 | +0.4% | 10.8% |
| **Weekday average (same weekday, previous 4 weeks)** | 56 | ₹206,156 | ₹272,023 | 0.422 | 9.0% | +₹56,684 | +2.5% | 9.3% |

Lowest MAE in bold: Weekday average (same weekday, previous 4 weeks).

At business-total level, XGBoost beats seasonal naive (9.6% vs 10.5% WAPE) and does not beat weekday average (9.6% vs 9.0% WAPE).

## All category-days

| Method | n | MAE | RMSE | R² | WAPE | Bias (mean) | Bias (% of actual) | MAPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 392 | ₹44,532 | ₹63,819 | 0.859 | 13.5% | +₹9,823 | +3.0% | 14.5% |
| Seasonal naive (same weekday last week) | 392 | ₹52,044 | ₹71,374 | 0.824 | 15.8% | +₹1,454 | +0.4% | 16.7% |
| **Weekday average (same weekday, previous 4 weeks)** | 392 | ₹43,278 | ₹61,804 | 0.868 | 13.2% | +₹8,098 | +2.5% | 14.2% |

Lowest MAE in bold: Weekday average (same weekday, previous 4 weeks).

At category-day level, XGBoost beats seasonal naive (13.5% vs 15.8% WAPE) and does not beat weekday average (13.5% vs 13.2% WAPE).

## WAPE by category

| Category | XGBoost | Seasonal naive | Weekday average | Lowest |
|---|---:|---:|---:|---|
| Accessories | 10.9% | 13.9% | 10.8% | Weekday average |
| Activewear | 18.5% | 22.8% | 18.5% | Weekday average |
| Denim | 15.8% | 16.1% | 14.6% | Weekday average |
| Dresses | 14.4% | 16.5% | 13.7% | Weekday average |
| Ethnic Wear | 13.2% | 17.4% | 12.9% | Weekday average |
| Footwear | 11.4% | 13.5% | 11.2% | Weekday average |
| Tops | 11.2% | 12.3% | 11.8% | XGBoost |

## Agreement with the training report

MAE, RMSE, R² and WAPE for every method, level and category agree with `forecast/evaluation.json` within rounding (MAE/RMSE ±₹1, R²/WAPE ±0.0001).

## Limitations

- Six months of synthetic data with one cutoff: the backtest covers the last 8 weeks only and does not establish accuracy for other periods or seasons; yearly seasonality and festivals are not modelled.
- Each fold is one 7-day block, so the 8 folds are a small sample; differences of a fraction of a percentage point between methods are not strong evidence.
- No prediction intervals; error is reported as backtest error instead.
- Bias and MAPE are computed here; they were not part of the training report.

## Reproducibility

- Artifacts: `ml/artifacts/fashion_retail`
- `forecast/output.json` SHA-256 `6e2dd97fdc6ae2d08008d8ac32c33d6062b361707cde46a7184c3865a898cfff`
- `forecast/evaluation.json` SHA-256 `047e8837bc4dc6ab766c9194e8c896e040e297866f931c12d3d8f7b479bee9ca`
- `forecast/model.json` SHA-256 `6b04ed296b9db4429b6dcd32a64411ec4ac9d0fbf90ba3ad3e6eaf94bdeb5b6c`
- Python 3.11.0; standard library only.
