# BizOracle metric definitions

These definitions apply everywhere BizOracle reports revenue: the evaluation
answer key, the Stage 3 analytics package, the AI agent's tools and, later, the
dashboard. The reference
implementation is `core/metrics.py`; any SQL or API version must give the same
results on the same data.

## Revenue

| Metric | Definition |
|---|---|
| `gross_sales` | Sum of `unit_price × quantity` for sales whose `order_date` is in the period |
| `discounts` | Sum of `discount_amount` for those sales |
| `net_sales` | `gross_sales − discounts` (equal to the sum of `net_amount`) |
| `refunds` | Sum of `refund_amount` for returns whose `return_date` is in the period, including refunds for sales from earlier periods |
| `net_realised_revenue` | `net_sales − refunds`. **The primary revenue metric.** |

## Reporting convention for refunds

- Sales count in the period of their **order date**.
- Refunds count in the period of their **return date**, which is when the refund
  was processed.
- So a period's net realised revenue **includes refunds for sales made in
  earlier periods**. It also **excludes refunds that will only be processed later**
  for sales made in the period.
- Because of this, net realised revenue for a short period can be negative if
  many returns arrive.
- Category, product and channel figures assign each refund to the category,
  product and channel of the sale it reverses. They still use the return date
  for timing.

Example from the generated Fashion Retail data (seed 42): 889 of the 4,403 refunds
processed in May–June 2026 relate to sales made before May.

## Other metrics

| Metric | Definition |
|---|---|
| `orders` | Number of distinct `order_id` values among sales in the period |
| `units` | Sum of `quantity` among sales in the period. Returns are not subtracted. |
| `avg_unit_price` | `gross_sales / units`: the average price per unit before discounts |
| Stockout day | A product-day whose `closing_stock` is 0 |

## How consistency is kept

- **Stages 1–2:** the answer key is built with `core/metrics.py`. Tests compare
  it with an independent recalculation and with hand-worked examples.
- **Stage 3:** the `analytics/` package wraps `core/metrics.py` and never
  redefines revenue. Parity tests check it gives the same figures for every
  month, category and channel. The agent's tools call the analytics package, so
  they report the same figures.
- **Serving stage (later):** dashboard SQL queries get a parity test. It must give
  the same figures as `core/metrics.py` on the same data.
