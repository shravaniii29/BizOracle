# BizOracle post-cleaning validation (Stage 2.4)

Stage 2.4 checks that the cleaned data is consistent within each table and across tables before it is
loaded anywhere. Validation is **read-only**: it reports problems and never changes the processed
data, quarantine, cleaning log, detection findings or raw files.

The checks are in `pipeline/quality/validate_rules.py` (catalogue, severities, Fashion Retail settings,
pure check functions) and the engine in `pipeline/quality/validate.py`. The data contract is unchanged
(version 1.2.0); validation settings live in `validate_rules.SETTINGS`.

```
python -m pipeline.quality.validate --business fashion_retail [--csv] [--overwrite]
```

Exit codes: `0` PASS or PASS_WITH_WARNINGS, `3` FAIL, `1` input or run error.

## Inputs and refusals

Validation reads:

- the processed and quarantine tables in `data/processed/<business>/`;
- `cleaning_log` and `cleaning_summary.json` in `data/quality_reports/<business>/cleaning/`;
- the raw CSVs, streamed in chunks, for the totals reconciliation.

The processed tables are read whole; they are small (about 5 MB of Parquet at full size). The detection
findings file is checksummed, not read.

Validation refuses to start (`ValidationInputError`, nothing written) when:

- a cleaning output or raw file is missing;
- the cleaning summary (or the detection it used) was produced under a contract version other than the
  current one (1.2.0);
- a raw file, or the findings file, no longer has the SHA-256 recorded in the cleaning summary;
- the processed or quarantine row counts differ from the cleaning summary.

The SHA-256 of every input is recorded in the summary and checked again before publishing. If any input
changed during the run, it stops with `ValidationIntegrityError` and publishes nothing.

## Outputs

All outputs go to `data/quality_reports/<business>/validation/`. They are staged and published in one
step, so after a failure the previous outputs, or nothing, remain.

| File | Content |
|---|---|
| `validation_results.parquet` | One row per finding (`--csv` adds a CSV copy) |
| `validation_summary.json` | Gate, counts per check, reconciliations, inventory gaps, postponed checks, input checksums |

Each row of `validation_results` has these columns:

| Column | Content |
|---|---|
| `result_id` | Deterministic ID (format below) |
| `check_id` | The check that produced the row |
| `severity` | `blocking`, `warning` or `info` |
| `dataset` | Table the row belongs to |
| `source_row` | Raw row number; null for aggregate results |
| `record_key` | Record key; null for aggregate results |
| `related_dataset`, `related_source_row` | The other record involved, where there is one |
| `observed`, `expected`, `detail` | What was found and what was expected |

`result_id` takes two forms:

- `{check_id}:{dataset}:r{source_row:010d}[:{part}]` for a record;
- `{check_id}:{dataset}:{part}` for an aggregate result, such as `VAL_TOTALS:expenses:amount`.

Aggregate results (`VAL_SCHEMA`, `VAL_COUNTS`, `VAL_TOTAL_*`, `VAL_TOTALS`) have no `source_row` or
`record_key`. They name the dataset and, where useful, the `related_dataset`, and put the figures in
`observed`, `expected` and `detail`.

The summary also contains:

- `checks`: for each check, its severity, checked, failed and not-checkable counts;
- `unit_reconciliation` (sales and returns);
- `totals_reconciliation`, one row per metric, with the correction effect by decision;
- `inventory_gaps`: classes and units;
- `postponed_checks`: the checks Stage 2.2 postponed and their result now;
- `inputs_sha256`.

## Gate

| Gate | When |
|---|---|
| **FAIL** | At least one blocking check fails |
| **PASS_WITH_WARNINGS** | No blocking failure, but at least one warning |
| **PASS** | No failures |

Rows with severity `info` (inventory gaps explained by quarantined records) never affect the gate.

## Checks

| Check | Severity | What it checks |
|---|---|---|
| `VAL_SCHEMA` | blocking | Processed and quarantine files have exactly the expected columns, order and types |
| `VAL_COUNTS` | blocking | Every raw record is processed, quarantined or removed (cleaning log) exactly once |
| `VAL_KEY_UNIQUE` | blocking | No duplicate key in a processed table |
| `VAL_FK` | blocking | Every mandatory link resolves to a processed parent. Empty links are allowed only for approved columns (D5) |
| `VAL_TOTAL_SALES_UNITS` | blocking | Σ inventory `units_sold` = Σ processed sales `quantity` + Σ quarantined sales `quantity` |
| `VAL_TOTAL_RETURN_UNITS` | blocking | Σ inventory `units_returned` = Σ restockable returns, processed + quarantined (V6) |
| `VAL_TOTALS` | blocking | For each metric: processed + quarantined + removed = raw + correction effect (below) |
| `VAL_APPROVED_EMPTY` | warning | Approved empty values (D5/D6): sales `customer_id`, `payment_method`; product `subcategory`; expense `vendor` |
| `VAL_LINE_ARITHMETIC` | warning | quantity × unit_price − discount_amount = net_amount (±₹0.01) |
| `VAL_PRICE_VS_LIST` | warning | unit_price / list_price within 0.5–2.0 |
| `VAL_ORDER_SAME_DATE` | warning | All lines of an order have the same date as its first line |
| `VAL_REFUND_MATCHES_SALE` | warning | refund = sale net × returned / sold, rounded to 2 decimals (±₹0.01) |
| `VAL_RETURN_QTY_NOT_ABOVE_SALE` | warning | Total returned per sale ≤ quantity sold. Equal is allowed. Reported once per sale |
| `VAL_RETURN_AFTER_SALE` | warning | return_date ≥ order_date. The same day is allowed |
| `VAL_INVENTORY_BALANCE` | warning | opening + received + returned − sold = closing |
| `VAL_INVENTORY_CARRY_FORWARD` | warning | opening = previous day's closing. Only consecutive days are compared |
| `VAL_STOCKOUT_FLAG` | warning | is_stockout is true exactly when closing is 0 |
| `VAL_INVENTORY_VS_SALES_DAY` | warning / info | Per product and day: inventory `units_sold` against processed sales quantity |
| `VAL_INVENTORY_VS_RETURNS_DAY` | warning / info | Per product and day: inventory `units_returned` against processed restockable returns |
| `VAL_COST_BELOW_PRICE` | warning | unit_cost < list_price |
| `VAL_SUBCATEGORY_IN_CATEGORY` | warning | subcategory belongs to the category. Empty subcategories are skipped (D6) |
| `VAL_CLICKS_LE_IMPRESSIONS` | warning | clicks ≤ impressions |
| `VAL_CHANNEL_MATCHES_CAMPAIGN` | warning | campaign starts with `{channel}_` |
| `VAL_DATE_WINDOW` | warning | Dates fall inside the business window (signup dates: not after its end) |
| `VAL_EXPENSE_TYPICAL` | warning | Amount within 5× of the category median. `other` and categories with fewer than 5 values are not checked |

**Duplicate keys.** A duplicated processed key is reported by `VAL_KEY_UNIQUE` (blocking), so the gate is FAIL.
The other checks still complete: where they look up a parent record (for example the sale of a return, or the
list price of a product), they use the first processed record with that key, meaning the lowest `source_row`.

## Totals reconciliation and its sign convention

For every metric (sales `quantity`, `unit_price`, `discount_amount`, `net_amount`; returns `quantity`,
`refund_amount`; expenses `amount`; marketing `spend`):

```
processed + quarantined + removed = raw + correction effect
```

- **raw:** the sum of every readable raw value in the column.
- **processed:** the sum of the processed values.
- **quarantined, removed:** the sums of the raw values of quarantined records and of removed exact copies.
  Each raw record is in exactly one of processed, quarantined or removed, so nothing is counted twice.
- **unreadable raw values** are left out of every term.
- **correction effect = corrected value − original value**, summed over the cleaning log's corrections,
  reported separately:
  - **D1** (`CLN_QTY_FROM_ARITHMETIC`): a quantity of −2 corrected to 2 adds +4; 143 corrected to 1 adds −142.
  - **D2** (`CLN_PRICE_X100`): 114,900.00 corrected to 1,149.00 adds −113,751.00.
  - **D3** (`CLN_REFUND_SIGN`): −999.00 corrected to 999.00 adds +1,998.00.
  - **Conversions** (numbers written as text) are listed too. Their effect is always 0, because the value
    doesn't change, only how it is written.

Unit metrics must match exactly. Money metrics must match within ₹0.01 (V1).

## Inventory reconciliation (V2, V6)

The inventory logic is as follows:

- `units_sold` is the units sold that day by order date.
- `units_returned` counts only returns that go back into stock, on the return date.
- **Defective returns are never restocked (V6).** The non-restockable reasons are listed in
  `validate_rules.SETTINGS`. Defective and restockable returns are kept apart throughout.

**Aggregate checks (blocking).** The quarantined records are counted in these, because inventory recorded
those units even though cleaning quarantined the records:

- inventory units sold = processed + quarantined sales quantity;
- inventory units returned = processed + quarantined restockable return quantity.

**Per product and day (warning or info).** Every difference is classified:

| Class | Meaning | Severity |
|---|---|---|
| `explained` | Inventory is higher, and the quarantined quantity allocated to that day (below) equals the gap exactly | info |
| `unexplained` | Inventory is higher, and the allocated quarantined quantity is smaller than the gap, or there is none. For example, a quarantined orphan return whose product is unknown | warning |
| `inventory lower` | Inventory is below the processed figure, or there is no inventory row for a product and day that has sales or returns | warning |

**How quarantined quantity is allocated.** This is done separately for each product.

- Each quarantined record of that product (for returns, restockable records only) can be placed on one of its
  possible dates: one date if it was readable, or either reading of an ambiguous date.
- A record is placed only where its quantity fits the gap still open on that day.
- A record is never placed on more than one day, so it is never counted twice.
- Among the allowed placements, validation chooses the one that explains the most gaps exactly, then the one that
  places the most quantity. Ties go to the earlier date, so the result is deterministic.
- Products with more than 10 quarantined records use a simple greedy placement instead: records with one possible
  date go first, then the earliest date that fits.

This allocation only classifies gaps. No record is changed and no quarantined date is recovered.

Inventory is never used to change or recover any record, including quarantined sales dates.

## Approved decisions

| | Decision |
|---|---|
| V1 | Money tolerance ₹0.01; unit counts must match exactly |
| V2 | Inventory is reconciled with processed sales and returns, following the inventory logic above |
| V3 | Approved D5/D6 empty values are warnings |
| V4 | Keys, links, schema and aggregate totals are blocking; other record-level rules are warnings |
| V5 | The `fillna(False)` warning fix in `detect_references.py` is a separate checkpoint (not in this stage) |
| V6 | Defective returns are never restocked |
