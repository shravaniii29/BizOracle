# BizOracle ML evaluation — fashion_retail

Generated 2026-12-05T17:52:40+00:00. Data window 2026-01-01 to 2026-06-30 (data cutoff 2026-06-30). Data fingerprint `6878883d7ff8127f…`.

## Forecast (XGBoost, daily net sales per category, 7 days ahead)

Backtest blocks: 2026-05-06–2026-05-12, 2026-05-13–2026-05-19, 2026-05-20–2026-05-26, 2026-05-27–2026-06-02, 2026-06-03–2026-06-09, 2026-06-10–2026-06-16, 2026-06-17–2026-06-23, 2026-06-24–2026-06-30. Chosen parameters (on the 4 weeks before the backtest): `{'max_depth': 4, 'eta': 0.05, 'num_boost_round': 150}`.

**Business total per day**

| Method | MAE (₹) | RMSE (₹) | R² | WAPE |
|---|---|---|---|---|
| XGBoost | 221,224 | 284,223 | 0.369 | 9.6% |
| Seasonal naive | 242,072 | 299,388 | 0.300 | 10.5% |
| Weekday average (4 weeks) | 206,156 | 272,023 | 0.422 | 9.0% |

**All category-days**

| Method | MAE (₹) | RMSE (₹) | R² | WAPE |
|---|---|---|---|---|
| XGBoost | 44,532 | 63,819 | 0.859 | 13.5% |
| Seasonal naive | 52,044 | 71,374 | 0.824 | 15.8% |
| Weekday average (4 weeks) | 43,278 | 61,804 | 0.868 | 13.2% |

Lowest business-total MAE: **weekday average**. These are backtest results on six months of data; they do not establish accuracy for other periods.

Forecast dates: 2026-07-01 to 2026-07-07, the week after the data cutoff. No prediction intervals are given.

## Anomaly detection (Isolation Forest)

Unsupervised scores, not verified labels. Severity measures statistical deviation (|robust z| ≥ 5 high, ≥ 4 medium, ≥ 3 low), not business impact.

| Model | Rows scored | Candidates | Without evidence | Flagged | High | Medium | Low | Seed stability (mean Jaccard) |
|---|---|---|---|---|---|---|---|---|
| business-day | 153 | 5 | 0 | 5 | 4 | 0 | 1 | 0.88 |
| category-day | 1,071 | 22 | 3 | 19 | 11 | 1 | 7 | 0.83 |
| product-day | 61,965 | 310 | 149 | 161 | 7 | 28 | 126 | 0.72 |

### Sensitivity (flagged rows by candidate rate)

- business-day: 1.5% → 3 (overlap 0.60), 3% → 5 (overlap 1.00), 6% → 5 (overlap 1.00), 12% → 6 (overlap 0.83)
- category-day: 1% → 11 (overlap 0.58), 2% → 19 (overlap 1.00), 4% → 29 (overlap 0.66), 8% → 41 (overlap 0.46)
- product-day: 0.25% → 84 (overlap 0.52), 0.5% → 161 (overlap 1.00), 1% → 277 (overlap 0.58), 2% → 426 (overlap 0.38)

### Most anomalous examples per model

**business-day**
- 2026-03-11 · high · score 0.722 · Business: Logistics + packaging cost per order was ₹340, above the usual ₹87 (trailing 28-day median; robust z +15.6); Refunds as a share of net sales was 15.7%, above the usual 9.7% (trailing 28-day median; robust z +3.0).
- 2026-04-09 · high · score 0.683 · Business: Logistics + packaging cost per order was ₹697, above the usual ₹87 (trailing 28-day median; robust z +53.7).
- 2026-04-24 · high · score 0.657 · Business: Logistics + packaging cost per order was ₹392, above the usual ₹94 (trailing 28-day median; robust z +21.1).
- 2026-05-04 · low · score 0.641 · Business: Logistics + packaging cost per order was ₹139, above the usual ₹90 (trailing 28-day median; robust z +3.3).
- 2026-05-23 · high · score 0.625 · Business: Logistics + packaging cost per order was ₹224, above the usual ₹89 (trailing 28-day median; robust z +7.6).

**category-day**
- 2026-05-14 · high · score 0.727 · Category Denim: Share of the category's products out of stock was 8.0%, above the usual 0.0% (trailing 28-day median; robust z +8.0); Orders was 62, below the usual 119.5 (same-weekday median of the previous 4 weeks; robust z -3.2); Net sales was ₹2.13 L, below the usual ₹4.54 L (same-weekday median of the previous 4 weeks; robust z -3.1).
- 2026-06-27 · low · score 0.682 · Category Accessories: Share of the category's products out of stock was 3.3%, above the usual 0.0% (trailing 28-day median; robust z +3.3).
- 2026-05-13 · high · score 0.681 · Category Denim: Share of the category's products out of stock was 6.0%, above the usual 0.0% (trailing 28-day median; robust z +6.0).
- 2026-05-07 · medium · score 0.664 · Category Dresses: Average unit price was ₹3,934, above the usual ₹3,512 (trailing 28-day median; robust z +4.3); Orders was 78, below the usual 145.5 (same-weekday median of the previous 4 weeks; robust z -3.4).
- 2026-05-15 · high · score 0.625 · Category Denim: Share of the category's products out of stock was 6.0%, above the usual 0.0% (trailing 28-day median; robust z +6.0).

**product-day**
- 2026-06-22 · high · score 0.718 · Product P0172 (Denim): Closing stock relative to the reorder point was 0.17×, below the usual 1.67× (trailing 28-day median; robust z -6.1). The product was out of stock that day, so low sales are not treated as a demand drop.
- 2026-05-12 · low · score 0.718 · Product P0161 (Denim): Restocked returns was 6, above the usual 0.7 (expected from the trailing 28-day return rate; robust z +3.0). The product was out of stock that day, so low sales are not treated as a demand drop.
- 2026-04-03 · low · score 0.704 · Product P0167 (Denim): Units sold was 8, above the usual 2.4 (trailing 28-day average; robust z +3.0).
- 2026-03-28 · low · score 0.703 · Product P0247 (Ethnic Wear): Closing stock relative to the reorder point was 0.25×, below the usual 1.50× (trailing 28-day median; robust z -3.4). The product was out of stock that day, so low sales are not treated as a demand drop.
- 2026-03-07 · low · score 0.699 · Product P0197 (Denim): Inventory units sold minus units in sales records was 3, above the usual 0 (trailing 28-day median; robust z +3.0).

Inventory/sales unit gap: 302 of 73,305 product-days differ.

