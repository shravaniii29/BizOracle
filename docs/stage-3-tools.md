# BizOracle — Stage 3 analytics tools, grounding check and marts (CP 3.3)

Reference for `analytics/tools.py`, `analytics/grounding.py` and `analytics/marts.py`. The binding specification is
`stage-3-kpi-catalogue.md` §12 (as amended by §15: C-7, C-8, C-14, C-15); this page documents the implemented
interface. Every number comes from the catalogue KPIs: the tools define no KPI and open no file.

## 1. Calling the tools

- **Direct functions**: `get_kpi(ds, ...)`, `rank(ds, ...)` and so on take a verified `AnalyticsDataset`
  (`analytics.data.load_dataset`). An invalid request raises `ToolRequestError` (a subclass of the catalogue's
  `InvalidRequestError`), `UnknownKPIError` or `PeriodError`. Nothing is reinterpreted or silently defaulted.
- **Dispatcher**: `call_tool(ds, name, arguments)` checks the arguments against the tool's schema (`list_tools()`),
  then runs the tool. It never raises for a caller mistake; any other exception is a bug and propagates.

Success envelope:

```json
{"ok": true, "tool": "get_kpi", "tool_id": "tool:<16 hex>", "request": {...normalised...},
 "result": {...}, "result_ids": ["kpi:<16 hex>", ...], "data_fingerprint": "<digest>"}
```

Error:

```json
{"ok": false, "tool": "rank", "error": {"type": "invalid_parameter", "message": "...", "parameter": "dimension",
 "allowed": ["category", "product_id"]}}
```

| Error type | When |
|---|---|
| `unknown_tool` | No tool of that name |
| `unknown_kpi` | KPI id not in the catalogue, including every removed KPI (C-1 to C-6) |
| `unexpected_parameter` | An argument the tool does not take |
| `missing_parameter` | A required argument is missing (or `start` without `end`) |
| `invalid_parameter` | Wrong type, malformed or out-of-window date, start after end, unknown dimension, filter key or value, KPI parameter, `top_n` outside 1–50 |
| `refused` | Valid input the catalogue does not allow: an as-of KPI with a range or too little history, a month-only KPI with another period, a ranking KPI where a single value is needed, `by` on a non-additive KPI |

## 2. Periods and IDs

- `start` and `end` are ISO dates inside the window (2026-01-01 to 2026-06-30). They are given their canonical form:
  one day → a day period; an exact calendar month → that month (`2026-05`); an exact ISO week, Monday to Sunday →
  that week (`2026-W19`); anything else → an explicit range. The dates are exactly the dates given; the label lets a
  month asked as dates give the same result and `result_id` as the month, and lets growth KPIs find their previous
  period.
- As-of KPIs take `start == end` (the as-of date). `as_of` defaults to 2026-06-30, the dataset as-of date (C-8).
- `compare_periods` periods: `YYYY-MM`, `YYYY-Www`, `YYYY-MM-DD` or `YYYY-MM-DD..YYYY-MM-DD`.
- **IDs**: KPI results keep their `kpi:` IDs; the same request as a direct `compute` call gives the same ID. Each
  envelope has a `tool:` ID, `"tool:" + sha256(canonical JSON of {tool, normalised request, data fingerprint
  digest})[:16]`, and lists the `kpi:` IDs of every result inside it. Equivalent requests (for example filters in
  another order) give the same IDs. A ranking built by `rank` has its own `kpi:` ID (its parameters include
  `"tool": "rank"`), so it never collides with a plain KPI result.

## 3. The tools

| Tool | Parameters | Returns |
|---|---|---|
| `list_kpis()` | — | For each KPI: id, name, formula, unit, kind, family, dimensions, parameters with their choices, defaults and required status (and integer range), `as_of`, `month_only`, `min_history_days`, labels |
| `get_kpi` | `kpi_id, start, end, filters={}, params={}` | The KPI's result object (KPIResult, or RankingResult for ranking KPIs), identical to `compute` |
| `get_trend` | `kpi_id, start, end, granularity, filters={}, params={}` | SeriesResult per day, ISO week or month; partial buckets flagged (`complete: false`); per-bucket status kept. Core and derived revenue KPIs and `refund_ratio` use the existing series; other KPIs use one `compute` per bucket and each point carries its `result_id`. As-of and ranking KPIs are refused (T-3) |
| `rank` | `kpi_id, dimension, start, end, top_n=10, order="desc", filters={}, params={}` | RankingResult: rank, member, value; ties by member name. Members whose value is undefined are listed in `details.undefined_members`, not ranked. Only members that can match the other filters are considered (for example products of the filtered category). The dimension must be one the KPI accepts, and cannot also be a filter |
| `compare_periods` | `kpi_id, period_a, period_b, by=None, filters={}` | Both values, the change (b − a; money to the paisa, counts exact, rates as a difference of fractions), the percent change by the growth rules (`base_zero`, `base_negative`; not given for rate KPIs, whose change is read in percentage points), the two full results, and contributions (below). Uses the KPI's default parameters; KPIs with a required parameter are refused |
| `underperforming_categories()` | — | The §8 table as of the data end |
| `inventory_status` | `as_of=2026-06-30, filters={}` (category, product_id) | `below_reorder`, `shortage_list`, `days_of_cover` |
| `customer_activity` | `as_of=2026-06-30` | `customer_status`, `inactive_customers` (list capped at 100), status counts, inactive total |
| `expense_changes` | `month` (`YYYY-MM`, wholly inside the window) | `expense_change`, `rising_expenses` |
| `marketing_efficiency` | `start, end` | CTR, CPC, attributed CAC and 30-day cohort revenue, overall and per marketing channel, labelled **acquisition-channel attribution**. No CPM and no return on spend (C-7): there is no campaign-to-sale or click-to-sale link |
| `data_quality_context` | `dataset=None, start=None, end=None` | Validation gate, warning count, failed counts by severity, per-check results, and the coverage block (quarantined, undated quarantined, removed duplicates, approved empty values, flags) for one dataset or all, over the period (default: the window) |

**Contributions (`compare_periods` with `by`, T-5).** Only for additive KPIs: gross_sales, discounts, net_sales,
refunds, net_realised_revenue, units, returned_units, restockable_returned_units, stockout_days, cogs, restocked_cost,
gross_profit, realised_gross_profit, spend, impressions, clicks, opex, marketing_spend (and only along a dimension the
KPI accepts). Ratios, averages, orders and customer counts are refused with `by`, because an order or customer can
belong to several members. Members are the dimension's vocabulary (including `unknown` for an approved empty value).
Member values are rounded to the paisa (counts exact) and a `rounding` line makes the member changes sum **exactly** to
the change. A difference larger than one paisa per member would mean the members do not cover the total; the tool then
raises an internal error instead of answering.

**Performance (T-4).** A tool costs what its `compute` calls cost. Core revenue KPIs are ranked and split on member
partitions in one pass; every other KPI is computed once per member. Ranking or splitting a cost KPI by product is
slow: about a minute for `cogs` over 405 products on the full data. `marketing_efficiency` makes 20 KPI calls (about
8 seconds on the full data).

## 4. Grounding check

`check_grounding(text, results)` returns a report; `grounded` is true only when every numeric token matches and every
`kpi:`/`tool:` ID in the text is one of the supplied results.

**The supplied results are the citation set (G-4).** A number found only in a result that was not supplied is
unmatched. An ID in the text that is not supplied is an unknown citation.

**Formats.**

| Kind | Matches |
|---|---|
| Money | Exactly 2 decimals, with or without ₹ / Rs / Rs. / INR (G-1). A value with no paisa may also be written without decimals with a currency marker (that is exact, not rounding). Or scaled with thousand/k, lakh/L, crore/Cr, rounded to the 0–2 decimals the token shows. Whole-rupee rounding of a value that has paisa does not match (G-2). Western (1,234,567.89) and Indian (12,34,567.89) grouping |
| Rate | value × 100 to exactly 1 decimal, with `%`, `percent`, `pp` or `percentage points` |
| Count | The exact integer |
| Days | The integer when the value is a whole number of days (`45`, not `45.0`); otherwise exactly 1 decimal (`12.3`, not `12` or `12.30`) (G-3) |
| Ratio | Exactly 2 decimals |

An unsigned token may match a negative value ("fell 5.2%"); an explicit `-` or `+` must match the value's sign.
Unsupported scales (million, bn) and malformed grouping are unmatched and say why. A percentage never matches money,
and money never matches a rate: every numeric field of every result has a kind (from the unit, the ranking metric, or
the field name), and a test fails if any field has none. A difference that the text works out itself (for example
"up 3.2 pp" from two cited rates) is unmatched unless a supplied result holds it.

**Exempt** (removed before checking): result IDs, entity IDs (`P0161`, `C000016`), ISO dates and date ranges,
`YYYY-MM`, ISO weeks, written dates, quarter labels, ordinals (`1st`), `top N`, list markers at the start of a line, and
bare years inside the window of the cited results (G-5). A known limit of G-5: a count that equals a window year
(for example "2026 orders") is treated as a year.

**Report**: for each token its text, span, kind, status and matches (result ID, field path such as `value`,
`rows[3].value` or `result.contributions.members[0].change`, and kind); `unmatched`; `unknown_citations`;
`results_used` (per supplied result, the tokens it supported); `results_unused`; `exempt`.

**Scope of the check.** `check_grounding` verifies **numerical support only**: each number equals, after the formats
above, a value in one of the supplied results. It does **not** establish that the sentence is semantically correct —
a matched number may be attached to the wrong metric, period, member or direction ("refunds rose to ₹X" passes if ₹X
appears anywhere in the cited results) — nor that a cited result is relevant to the claim it supports. `grounded:
true` means "no unsupported number", not "correct answer". Choosing the right results is enforced in CP 3.4, using the
result IDs, field paths and per-result usage that the report returns.

## 5. Marts

`python -m analytics.marts --business fashion_retail [--data-dir D] [--overwrite | --check]`

Writes `data/analytics/<business>/marts/` (git-ignored): `business_day`, `category_day` and `product_day` (Parquet;
the test format in tests) and `manifest.json`. There is no output-path option. Exit codes: 0 published (or current), 1
refused or stale, 2 usage error.

| Mart | Rows | Columns (each a catalogue KPI value for the day, or a processed inventory field) |
|---|---|---|
| business_day | one per day (181) | the 8 core KPIs; returned_units, restockable_returned_units, cogs, restocked_cost, realised_gross_profit, stockout_days, opex, marketing_spend, impressions, clicks, new_customers |
| category_day | one per category per day (1,267) | the 8 core KPIs with the category filter; returned_units, restockable_returned_units, stockout_days (no cost columns, M-2) |
| product_day | one per product per day (73,305) | gross_sales, discounts, net_sales, refunds, net_realised_revenue, orders, units from core.metrics on the product's rows (M-1); returned_units; opening_stock, units_received, units_sold, units_returned, closing_stock, reorder_point, is_stockout (verbatim; empty when the product-day has no processed inventory row); below_reorder (closing_stock ≤ reorder_point) |

Before publishing, the build checks that the count columns (returned units, restockable returned units, stockout
days) equal direct KPI calls on every business day and on 30 fixed category-days, that category-day sums equal business-day, product-day sums equal category-day,
200 product-days (a fixed, hash-chosen sample) equal direct calls, and window totals equal the window KPIs; money is
compared to the paisa, allowing core's rounding of each part. Any failure refuses, and nothing is published. The input
fingerprints are checked at load and again just before publishing. Publishing is staged (a subclass of the Stage 2
`StagedOutputs`): an existing folder is replaced only with `--overwrite`, a leftover staging or backup folder stops
the run, and a failed replace restores the previous marts. The manifest has no timestamps: the same inputs in the same
environment give byte-identical files. `--check` compares the manifest with the current verified inputs and the
files' SHA-256 (it reads no Parquet).

**Resources.** The build runs in one process on one thread: the command line limits OpenBLAS, OpenMP, MKL, numexpr
and pyarrow to one thread each (an explicit `*_NUM_THREADS` setting is kept). The three count columns are computed in
one pass each over the scope the KPIs use, instead of thousands of filtered KPI calls. The product-day loop gives core
only the columns it reads and writes into fixed-size arrays. Progress lines (`[marts] ...`) go to stderr. Measured on
the full data in the development workspace: about 6 minutes and about 220 MB peak memory for the whole command, most
of the time in the product-day revenue (one core call per active product-day, M-1). Do not run it while the test
suite is running.
