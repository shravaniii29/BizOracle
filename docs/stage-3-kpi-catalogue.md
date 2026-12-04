# BizOracle — Stage 3 KPI catalogue (Fashion Retail)

**Status: APPROVED (3 December 2026). This is the binding Stage 3 specification**, together with `stage-3-roadmap.md`.
Changes need explicit approval.

**Changes after approval are recorded in §15 (change log)** and are not made by editing the sections above. Where §15
removes a KPI or amends a tool, §15 takes precedence over the original row, which stays for the record. The one
exception is an entry that says a section was updated in place (C-14, C-15); that entry records the previous text.

**How it is used:** this is the single specification for `analytics/catalogue.py`, the KPI functions, the tools and
the tests.

**Revenue:** revenue definitions are owned by `core/metrics.py`. The KPIs marked **(core)** wrap it unchanged. Every
other KPI is defined here.

---

## 1. Conventions (apply to every KPI)

| Topic | Rule |
|---|---|
| **Data** | Processed records only (`data/processed/<b>/`). Quarantined and removed-duplicate records are **excluded**, and every result reports what was excluded in its scope (§3) |
| **Window** | 2026-01-01 to 2026-06-30 (from `core.businesses`). Any period outside it is rejected |
| **Timing** | Sales by `order_date`. Refunds and returns by `return_date`, unless a KPI is marked *cohort*. Expenses by `expense_date`, marketing by `spend_date`, inventory by `snapshot_date` |
| **Refund attribution** | Each refund takes the product, category, subcategory, channel, payment method and customer of the sale it reverses. Its timing stays the return date (the existing convention) |
| **Periods** | Inclusive `[start, end]`. Granularity: `day`, `week` (ISO, Monday start) or `month`. A period is **complete** when it lies wholly inside the window. Weeks 2026-W01 and 2026-W27 are partial |
| **Last complete month** | The latest calendar month wholly inside the window: **June 2026** |
| **Return maturity (D-6)** | A *cohort* return KPI for a period is computable only if every sale in it is at least 30 days old at the data end: the period ends on or before **2026-05-31** (31 May + 30 days = 30 June). Otherwise the result is `not_mature` |
| **Cohort window (D-3, R-7)** | A marketing cohort window is the signup day plus the next 29 days (30 days inclusive). It is complete for signups on or before **2026-06-01** |
| **Growth** | (X_t − X_{t−1}) / X_{t−1}, only when both periods are complete. Null with reason `base_zero` when X_{t−1} = 0, or `incomplete_period` |
| **Rounding** | Money is stored to the paisa and displayed to 2 decimals. Rates are stored as fractions and displayed as percentages to 1 decimal. Counts are integers. Rounding happens only at display, never in intermediate sums |
| **Currency** | INR (₹) |
| **Never** | Add gross sales to `net_amount`; take refunds from anywhere but `returns`; subtract returns from units; use inventory `units_sold` for revenue; count marketing inside opex (they're separate tables) |

---

## 2. Result objects

Every KPI function returns one of three result objects:
- `KPIResult`: a single value.
- `SeriesResult`: values over time.
- `RankingResult`: values by dimension, ordered.

Common fields:

| Field | Content |
|---|---|
| `result_id` | Deterministic: `kpi:` + the first 16 hex digits of SHA-256 over the canonical JSON of {kpi_id, params, data_fingerprint} |
| `kpi_id`, `name`, `formula`, `unit` | From the catalogue |
| `period` | Start, end, granularity, `complete` |
| `filters` | Normalised filters as applied |
| `value` / `values` | Number(s). Null with a `status` |
| `status` | `ok`, `not_mature`, `insufficient_data`, `undefined` (with `reason`), `incomplete_period` |
| `counts` | Rows and entities used (for example orders, lines, customers) |
| `coverage` | See §3 |
| `labels` | For example `["acquisition-channel attribution, not ROAS"]` |
| `data_fingerprint` | SHA-256 values of the processed inputs (taken from `validation_summary.json`) and the contract version |

---

## 3. Coverage and exclusions

Each result's `coverage` reports, **for its own scope** (period and filters):

- **Excluded quarantined records and amount**: the count and the sum of the readable relevant amount. For example,
  sales net amount in the period, with the date taken from the raw value where it can be read.
- **Records with an ambiguous date**, counted separately when no date can be assigned. Example note: "307 quarantined
  sales have an ambiguous date and cannot be placed in a period: ₹931,844.35 across the window".
- **Removed exact duplicates**: count only (these are copies, not lost revenue).
- **Approved empty values used or excluded:**
  - empty `customer_id`: included in revenue, excluded from customer KPIs;
  - empty `payment_method`: reported as `unknown`;
  - empty `subcategory`: reported as `unknown`;
  - empty `vendor`: has no effect on totals.
- **Flags in scope:** for example "includes 4 expense outliers (flagged, kept in totals)".

---

## 4. Revenue and sales — tables: sales, returns, products

| KPI ID | Formula | Unit | Dimensions | Notes |
|---|---|---|---|---|
| `gross_sales` (core) | Σ unit_price × quantity | ₹ | category, subcategory, product, channel, payment_method | |
| `discounts` (core) | Σ discount_amount | ₹ | as above | |
| `net_sales` (core) | Σ net_amount | ₹ | as above | Equals gross_sales − discounts |
| `refunds` (core) | Σ refund_amount, by return_date | ₹ | as above (attributed) | Includes refunds for sales from earlier periods |
| **`net_realised_revenue`** (core) | net_sales − refunds | ₹ | as above | **The primary revenue metric.** Can be negative for short periods |
| `orders` (core) | distinct order_id | count | as above | An order spanning categories counts in each, so per-category orders don't add up to the total (documented in the result) |
| `units` (core) | Σ quantity | count | as above | Returns are not subtracted |
| `avg_unit_price` (core) | gross_sales / units | ₹ | as above | Before discounts |
| `discount_rate` | discounts / gross_sales | fraction | as above | Undefined when gross_sales = 0 |
| `aov` | net_sales / orders | ₹ | channel, payment_method, category* | *Per category: category net_sales / orders containing the category |
| `units_per_order` | units / orders | ratio | channel | |
| `avg_selling_price` | net_sales / units | ₹ | as above | After discounts |
| `revenue_growth` | growth of `net_realised_revenue` (or of any revenue KPI passed in) | fraction | as above | Complete periods only |
| `revenue_share` | X(member) / X(all members, same other filters) | fraction | category, subcategory, product, channel | Shares sum to 1 (a test checks this) |
| `top_products` | ranking by net_realised_revenue (or units or net_sales) | ranking | — | `top_n` ≤ 50 |

---

## 5. Returns — tables: returns, sales, products

| KPI ID | Formula | Unit | Notes |
|---|---|---|---|
| `refund_ratio` | refunds (by return_date) / net_sales (by order_date), same period | fraction | Cash view, consistent with net realised revenue |
| `returned_units` | Σ returns.quantity, by return_date | count | |
| `cohort_return_rate` | returned units **of sales with order_date in the cohort period** (any return up to the data end) / units sold in the cohort period | fraction | *Cohort.* `not_mature` unless the cohort ends ≤ 2026-05-31 |
| `return_reason_mix` | share of returned units by reason, by return_date | fractions | Sums to 1 |
| `defective_rate` | defective returned units of the cohort / units sold in the cohort | fraction | *Cohort*, with maturity as above |
| `restockable_returned_units` | Σ quantity of returns whose reason ≠ defective, by return_date | count | V6. Equals inventory `units_returned` for processed records |

---

## 6. Profitability — adds products.unit_cost, expenses, marketing

| KPI ID | Formula | Unit | Notes |
|---|---|---|---|
| `cogs` | Σ sales.quantity × products.unit_cost, by order_date | ₹ | Assumes the **current unit cost applies all period** (there is no cost history). Every result carries this label |
| `gross_profit` | net_sales − cogs | ₹ | |
| `gross_margin` | gross_profit / net_sales | fraction | |
| `restocked_cost` | Σ restockable returned units × unit_cost, by return_date | ₹ | D-4 / V6 |
| `realised_gross_profit` | net_realised_revenue − cogs + restocked_cost | ₹ | Defective returns stay a loss |
| `realised_gross_margin` | realised_gross_profit / net_realised_revenue | fraction | Undefined when the denominator ≤ 0 |
| `opex` | Σ expenses.amount, by expense_date | ₹ | Seven categories. Outliers included (flagged) |
| `marketing_spend` | Σ marketing.spend, by spend_date | ₹ | |
| `operating_profit` | realised_gross_profit − opex − marketing_spend | ₹ | **Whole months only**: rent, salaries, software and utilities are monthly entries. Other periods return `undefined: month_granularity_required` |

---

## 7. Inventory — tables: inventory, products, sales

| KPI ID | Formula | Unit | Notes |
|---|---|---|---|
| `stockout_days` | count of product-days with closing_stock = 0 | count | Dimensions: category, product |
| `stockout_rate` | stockout_days / product-days in scope | fraction | |
| `below_reorder` | products whose closing_stock on `as_of` ≤ reorder_point | list + count | Takes `as_of` |
| `days_of_cover` | closing_stock(as_of) / mean daily units_sold over the 28 days ending on as_of | days | `undefined: no_recent_demand` when the mean is 0. Needs as_of ≥ window start + 27 days |
| `shortage_list` | products with below_reorder **or** days_of_cover < *T* **or** a stockout in the last 7 days | ranking | *T* = 7 days (approved default, R-8) |
| `sell_through` | Σ units_sold / (opening_stock on the period's first day + Σ units_received) | fraction | Per product or category |
| `inventory_value` | Σ closing_stock(as_of) × unit_cost | ₹ | |
| `inventory_turnover` | cogs(period) / mean daily inventory_value over the period | ratio | |

---

## 8. Products and categories: the underperforming rule (D-5)

`underperforming_categories(as_of = data end)` returns, **for every category**, its counts, rates, the months used and
one status: `underperforming`, `ok` or `insufficient_data`. It runs two tests.

**Growth test**
- Months: the last complete month **M** (June) against M−1 (May).
- Category growth g_c = growth of category net_realised_revenue. Business growth g_B is the same for the whole
  business.
- Fails if g_c ≤ g_B − 0.10, i.e. 10 percentage points or more below.
- Needs at least 30 orders containing the category in **both** months; otherwise this test is `insufficient_data`.

**Return-rate test**
- Month: the latest **mature** month **R** (May, R-1).
- Category cohort return rate r_c against the business rate r_B for the same month.
- Fails if r_c ≥ r_B + 0.03, i.e. 3 percentage points or more above.
- Needs at least 30 orders in R; per the wording "both comparison periods", the business-wide figure for R is also
  checked. Otherwise this test is `insufficient_data`.

**Status**
- `underperforming` if either test fails.
- `insufficient_data` if neither test fails and at least one test is `insufficient_data`.
- `ok` otherwise.

**Always shown:** g_c, g_B, r_c, r_B, order counts per month, the months used, and which test(s) failed.

---

## 9. Customers — tables: sales, returns, customers

Customer KPIs use identified customers only. The 766 processed sales lines with an empty `customer_id` are excluded,
and the coverage section says so.

| KPI ID | Formula | Unit | Notes |
|---|---|---|---|
| `active_customers` | distinct customer_id with ≥ 1 order in the period | count | |
| `new_customers` | customers with signup_date in the period | count | Dimension: acquisition_channel |
| `repeat_rate` | customers with ≥ 2 distinct orders in the period / active_customers | fraction | |
| `recency_days` | as_of − date of the last order on or before as_of | days | Per customer |
| `customer_status` | `active_recent` (recency < 60), `inactive` (recency ≥ 60, i.e. no order in the 60 days up to as_of, D-2), `no_purchase_in_window` (no order in the window up to as_of, R-6) | label | Needs as_of ≥ 2026-03-01, so that the 60-day look-back (as_of − 59 to as_of) lies inside the window; earlier dates are rejected |
| `inactive_customers` | count and list of `inactive` | count / list | |
| `revenue_per_customer` | net_realised_revenue of identified customers / active_customers | ₹ | Refunds attributed to the sale's customer |
| `top_decile_share` | net_realised_revenue share of the top 10% of active customers | fraction | |

---

## 10. Marketing — tables: marketing, customers, sales, returns

Every attributed result carries the label **"acquisition-channel attribution, not ROAS (no campaign-to-sale or
click-to-sale linkage)"**.

**Channel mapping (D-3)**

| Marketing channel | Acquisition channel |
|---|---|
| paid_social | instagram |
| search_ads | google_search |
| email | email |
| influencer | influencer |
| *(organic, no spend)* | store_walk_in, referral |

| KPI ID | Formula | Unit | Notes |
|---|---|---|---|
| `spend`, `impressions`, `clicks` | Σ by spend_date | ₹ / count | Dimension: marketing channel |
| `ctr` | clicks / impressions | fraction | |
| `cpc` | spend / clicks | ₹ | |
| `cpm` | spend / impressions × 1,000 | ₹ | |
| `attributed_new_customers` | new_customers with the mapped acquisition channel, signup in the period | count | Organic channels are reported separately |
| `attributed_cac` | spend(channel, period) / attributed_new_customers(channel, period) | ₹ | Undefined when there are no new customers |
| `cohort_revenue_30d` | for customers acquired via the channel with signup in the period: Σ net_sales of their orders dated within 30 days of signup (signup day plus the next 29 days), minus refunds of those orders processed within the same 30 days | ₹ | Only signups **≤ 2026-06-01** count (R-7). Coverage states the excluded signups from 2026-06-02 onwards |
| `cohort_revenue_per_acquired` | cohort_revenue_30d / cohort size | ₹ | |
| `attributed_return_on_spend` | cohort_revenue_30d / spend(channel, same signup period) | ratio | **Labelled attribution, never ROAS** |

---

## 11. Expenses — tables: expenses, sales, returns

| KPI ID | Formula | Unit | Notes |
|---|---|---|---|
| `expense_by_category` | Σ amount by category and month | ₹ | |
| `expense_change` | MoM change, and change vs the mean of the previous 3 complete months, by category | ₹, fraction | The trailing comparison exists from April onwards |
| `rising_expenses` | categories whose MoM change is at least +10% **and** at least ₹10,000 | ranking | Thresholds approved (R-8) |
| `expense_to_revenue` | opex / net_realised_revenue | fraction | Monthly |

---

## 12. Tool contract (CP 3.3)

> **Amended by §15.** `marketing_efficiency` returns CTR, CPC, attributed CAC and 30-day cohort revenue per channel,
> with no CPM and no return on spend (C-7). `as_of` defaults to 2026-06-30 (C-8). The tool signatures, shared
> validation and grounding rules below were updated in place (C-14, C-15). Where this section and §15 differ, §15
> applies.

All tools are read-only, take only parameters that pass validation, and return the result objects in §2 as JSON.
Shared validation:
- `kpi_id` must be in the catalogue; `dimension` must be one that the KPI accepts.
- Dates must be inside the window, with start ≤ end.
- `granularity` is one of day, week or month.
- `top_n` is between 1 and 50.
- Filter keys must be ones the KPI accepts, and filter values must exist in the contract vocabularies or the processed
  keys.
- `params` may contain only parameters the KPI defines (§2–§11), with values that pass its validation. Unknown
  parameters are refused; omitted ones take the catalogue default.

| Tool | Parameters | Returns |
|---|---|---|
| `list_kpis()` | — | Catalogue entries (id, name, formula, unit, kind, dimensions, parameters with their choices, defaults and required status, `as_of`, `month_only`, `min_history_days`) |
| `get_kpi(kpi_id, start, end, filters={}, params={})` | | KPIResult (or the KPI's RankingResult) |
| `get_trend(kpi_id, start, end, granularity, filters={}, params={})` | | SeriesResult, with partial periods flagged. As-of KPIs and ranking KPIs are refused |
| `rank(kpi_id, dimension, start, end, top_n=10, order="desc", filters={}, params={})` | | RankingResult |
| `compare_periods(kpi_id, period_a, period_b, by=None, filters={})` | | Change, plus contributions by `by`. `by` is accepted for additive KPIs only; contributions are rounded to paisa (counts exact) and a rounding line makes them sum exactly to the change |
| `underperforming_categories()` | | §8 result |
| `inventory_status(as_of, filters={})` | | below_reorder, shortage_list, days_of_cover |
| `customer_activity(as_of)` | | Status counts, inactive list (capped, with total) |
| `expense_changes(month)` | | expense_change, rising_expenses |
| `marketing_efficiency(start, end)` | | CTR, CPC, CPM, attributed CAC and return per channel, with labels |
| `data_quality_context(dataset=None, start=None, end=None)` | | Validation gate and warnings, quarantine and duplicate coverage, approved empty values |
| *(CP 3.8)* `get_anomalies`, `get_segments`, `get_forecast`, `get_inactivity_risk` | | Read the scored outputs only |

**Grounding (`check_grounding(text, results)`).** Every numeric token in the text must match a value in a cited result.
The results passed to the check are the cited results; a result ID in the text that is not among them makes the answer
not grounded.
- A value matches **after formatting**: money to 2 decimals (with or without a ₹ sign), or rounded to ₹ thousands,
  lakh or crore when the text says so; rates to 1 decimal place as percentages; counts exactly; ratios to 2 decimals;
  days as an integer when the value is a whole number of days, otherwise to 1 decimal. No other rounding is accepted:
  for example, money rounded to whole rupees does not match.
- Dates, period labels, `top_n` ordinals, list markers, result IDs, entity IDs and bare years inside the dataset window
  are exempt.
- The check returns the unmatched tokens and, for each matched token, the result ID and field it matched. An answer
  with any unmatched token is not grounded.
- **Scope of the check.** It verifies only that each number is supported by a value in the supplied results. It does
  not establish that the sentence is semantically correct, or that a cited result is relevant to the claim it
  supports. Choosing the right results is enforced separately (CP 3.4), using the result IDs and match details the
  check returns.

---

## 13. Parameters (approved defaults, R-8)

| Parameter | Default | Used by |
|---|---|---|
| Days-of-cover shortage threshold *T* | 7 days | `shortage_list` |
| Days-of-cover demand window | 28 days | `days_of_cover` |
| Rising expense thresholds | +10% and ₹10,000 | `rising_expenses` |
| Ranking cap | 50 | all rankings |
| Inactive list cap in tool output | 100 (the total is always given) | `customer_activity` |

---

## 14. Reference values

CP 3.1 and CP 3.2 will fill this section with the full-size seed-42 values of the main KPIs (computed once, reviewed by
you, then fixed as slow-test expectations), for example:
- net realised revenue by month;
- the underperformer table;
- the inactive customer count as of 30 June.

**Early reference points** (processed data, workspace copy):
- net sales over the window: ₹439,318,238.30;
- refund ratio: about 8.8%;
- stockout product-days: 280 of 73,305;
- customers with no order since 30 April: 2,101;
- customers who never ordered in the window: 1,261.

---

## 15. Change log

Approved changes to this catalogue, in order. The definitions above are left as approved; each entry says what changes
and why. Implementations, tools and tests follow this section.

**Revision of 3 December 2026 (approved; roadmap R-19)**

| # | Change | KPI | Reason |
|---|---|---|---|
| C-1 | **Removed** | `top_decile_share` (§9) | Little value for the agent or the dashboard; `revenue_per_customer` and the customer statuses answer the business questions |
| C-2 | **Removed** | `cpm` (§10) | Impressions-based cost adds little to CTR and CPC for four channels; not used by the agent or dashboard |
| C-3 | **Removed** | `sell_through` (§7) | Overlaps with days of cover and stockouts, which are the operational signals; its opening-stock denominator depends on the period start chosen |
| C-4 | **Removed** | `inventory_turnover` (§7) | Rests on the "current unit cost applies all period" assumption twice (COGS and inventory value), so it is the least trustworthy inventory figure |
| C-5 | **Removed** | `cohort_revenue_per_acquired` (§10) | Redundant: `cohort_revenue_30d` and the cohort size are both reported, so the ratio is visible without a separate KPI |
| C-6 | **Removed** | `attributed_return_on_spend` (§10) | A revenue-over-spend ratio reads as ROAS even with a label. There is no campaign-to-sale or click-to-sale link, so it is removed to avoid implying one. `attributed_cac` and `cohort_revenue_30d` stay, with the acquisition-channel attribution label (D-3, R-7) |
| C-7 | **Amended tool** | `marketing_efficiency` (§12) | Returns CTR, CPC, attributed CAC and 30-day cohort revenue per channel, with labels. It no longer returns CPM or a return on spend (C-2, C-6) |
| C-8 | **Clarified** | every `as_of` KPI and tool | The default `as_of` is the dataset as-of date, 2026-06-30, the end of the business window (roadmap R-18). It is a property of the dataset, not the current date |
| C-9 | **Clarified dimensions** | `stockout_days`, `stockout_rate`, `below_reorder`, `days_of_cover`, `shortage_list`, `inventory_value` (§7) | All six inventory KPIs accept the dimensions **category** and **product** (filter keys `category`, `product_id`). §7 lists them only for `stockout_days`; the others had no dimensions listed, while the §12 tool `inventory_status(as_of, filters={})` takes filters. Approved for CP 3.2a (Q-1) |
| C-10 | **Clarified scope** | `days_of_cover` (§7) | For one product (a `product_id` filter), the value is that product's cover, exactly the formula above. For any wider scope (the whole business or a category), it is the **aggregate cover**: total closing_stock(as_of) of the products in scope ÷ (total units_sold of those products over the 28 days ending on as_of ÷ 28). It is not an average of the products' individual covers, and the result says which of the two it is. `shortage_list` always uses each product's individual cover. Approved for CP 3.2a (Q-2) |
| C-11 | **Clarified dimensions** | `spend`, `impressions`, `clicks`, `ctr`, `cpc`, `attributed_new_customers`, `attributed_cac`, `cohort_revenue_30d` (§10) | All eight marketing KPIs accept one dimension, the **marketing channel** (filter key `marketing_channel`), restricted to the four paid channels: paid_social, search_ads, email, influencer. §10 lists it only for `spend`, `impressions` and `clicks`. For the attributed KPIs the channel is mapped to its acquisition channel through D-3. Unfiltered `attributed_cac` is **blended across the paid channels**: total paid spend ÷ total attributed new customers, never an average of the per-channel CACs. The organic acquisition channels (store_walk_in, referral) cannot be selected with this filter; unfiltered `attributed_new_customers` and `cohort_revenue_30d` report them separately, and they have no CAC. Approved for CP 3.2b (Q-1, Q-2, Q-3) |
| C-12 | **Clarified dimensions** | `cogs`, `gross_profit`, `gross_margin`, `restocked_cost`, `realised_gross_profit`, `realised_gross_margin` (§6) | These six sales-side KPIs accept the dimensions **category** and **product** (filter keys `category`, `product_id`); their revenue, refunds, units and restocked returns follow the original sale's product. `opex`, `marketing_spend` and `operating_profit` accept **no** dimensions: there is no approved rule for allocating these costs to categories or products. §6 lists no dimensions. Approved for CP 3.2b (Q-4) |
| C-13 | **Clarified undefined case** | `expense_to_revenue` (§11) | Undefined, with reason `net_realised_revenue_not_positive`, when net_realised_revenue is zero or negative: the same rule §6 gives `realised_gross_margin`. §11 does not state the case. Approved for CP 3.2b (Q-7) |

**Revision for CP 3.3 (approved, 3 December 2026)**

| # | Change | Item | Reason |
|---|---|---|---|
| C-14 | **Amended tools; §12 updated in place** | `list_kpis`, `get_kpi`, `get_trend`, `rank`, `compare_periods`; §12 shared validation | `list_kpis` returns, for each KPI, its kind, its parameters with their choices, defaults and required status, and its `as_of`, `month_only` and `min_history_days` settings, so a caller can build valid `params`. `get_kpi`, `get_trend` and `rank` take optional `params={}`, validated against the KPI's own parameters (T-1). `compare_periods` takes optional `filters={}` (T-2) and accepts `by` for additive KPIs only, with paisa rounding and a rounding line so contributions sum exactly to the change (T-5). `get_trend` refuses as-of KPIs (T-3) and ranking KPIs. A `dimension` must be one the KPI accepts (C-9, C-11, C-12). Previous §12 text: `list_kpis()` returned "Catalogue entries (id, name, formula, unit, dimensions, required parameters)"; `get_kpi(kpi_id, start, end, filters={})`; `get_trend(kpi_id, start, end, granularity, filters={})`; `rank(kpi_id, dimension, start, end, top_n=10, order="desc", filters={})`; `compare_periods(kpi_id, period_a, period_b, by=None)`; shared validation "`kpi_id` and `dimension` must be in the catalogue" and "Filter values must exist in the contract vocabularies or the processed keys" |
| C-15 | **Clarified grounding; §12 updated in place** | `check_grounding` | Money without a ₹ sign matches at 2 decimals (G-1); whole-rupee rounding does not match (G-2); days match as an integer when whole, otherwise to 1 decimal, and ratios to 2 decimals (G-3); the supplied results are the citation set (G-4); bare years inside the window are exempt (G-5); the check reports the result ID and field of each match, and states that it does not establish semantic correctness or relevance. Previous §12 text: "money to 2 decimals, or rounded to ₹ thousands, lakh or crore when the text says so; rates to 1 decimal place as percentages; counts exactly"; "Dates, period labels and `top_n` ordinals are exempt"; "The check returns the unmatched tokens. An answer with any unmatched token is not grounded." |

**Pending, not part of this revision:** the negative-growth-base extension (P-9, `base_negative`) proposed in CP 3.1
is kept in a separate document diff until it is approved. When approved it will be added here as the next entry.
