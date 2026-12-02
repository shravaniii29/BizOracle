# BizOracle data quality rules (detection)

Stage 2.2 **detects** problems only. Nothing is cleaned, corrected or removed.
Rules are defined in `pipeline/quality/contracts.py` (shared rules) and
`pipeline/quality/config/fashion_retail.py` (Fashion Retail tables and rules),
and implemented in `pipeline/quality/detect_*.py`.

Run: `python -m pipeline.quality.detect --business fashion_retail [--chunk-size 50000] [--csv] [--overwrite]`
Output: `data/quality_reports/fashion_retail/detection/` (`findings.parquet`, `detection_summary.json`,
optional `findings.csv`). Raw files are only read; the evaluation answer key is never accessed.

**Malformed records.** The raw reader (`pipeline/ingestion/raw_reader.py`) refuses any file with a record
whose number of fields differs from the header, for every read path (whole file, chunked, chunk iterator;
so also profiling and every later stage). pandas would otherwise silently shift values (an extra field in
the first record makes it use the first column as an index), drop them (an extra field later) or fill them
with blanks (missing fields). The error (`MalformedRecordsError`) names the file and the `source_row`
numbers; nothing at all is read from such a file. A file that is not valid CSV (an unclosed quote) is
refused too (`UnreadableCsvError`). Detection runs the same check for every file before writing anything
and lists all malformed files at once.

## Issue categories and quality dimensions

| Category | Counts against |
|---|---|
| `missing_value` | Completeness |
| `invalid_format`, `outlier`, unknown category value | Validity |
| category spelling variant, `inconsistent_values` | Consistency |
| `duplicate_record` | Uniqueness |
| `invalid_reference` (optional link), `orphan_record` (mandatory link) | Referential integrity |

Outliers have a subtype: `business_rule` (a declared limit is broken) or `statistical`
(unusual compared with similar records).

## Severity

- **critical**: broken mandatory link, missing key, conflicting duplicate keys, wrong `business_id`,
  required column missing from the file.
- **high**: invalid identifiers, impossible dates, out-of-range numbers, financial and stock
  inconsistencies, exact duplicates (they inflate revenue), unknown category values.
- **medium**: convertible non-standard formats, ambiguous dates, category spelling variants, unusual
  expenses, missing required non-financial values.
- **low**: unexpected extra columns.

## Generic rules (all datasets, driven by the contract)

| Rule | Category | Level | Severity | Fires when |
|---|---|---|---|---|
| DS_MISSING_COLUMN | invalid_format | dataset | critical | a contract column is missing from the file; rules needing it are skipped |
| DS_UNEXPECTED_COLUMN | invalid_format | dataset | low | the file has a column not in the contract |
| GEN_BUSINESS_ID | invalid_format | record | critical | `business_id` is not the business being processed |
| GEN_KEY_MISSING | missing_value | record | critical | part of the record key is empty |
| GEN_MISSING_REQUIRED | missing_value | cell | high for date, amount, number, true/false and reference columns; otherwise medium | a required value is empty or only spaces |
| GEN_ID_FORMAT | invalid_format | cell | high | an identifier does not fully match its declared format (never trimmed) |
| GEN_DATE_NONSTANDARD | invalid_format | cell | medium | a readable date is not `YYYY-MM-DD` |
| GEN_DATE_AMBIGUOUS | invalid_format | cell | medium | a numeric date is valid day-first and month-first with different results |
| GEN_DATE_INVALID | invalid_format | cell | high | not a recognisable date, or an impossible one |
| GEN_DATE_OUTSIDE_WINDOW | outlier (business_rule) | cell | high | a valid date breaks its column's window rule |
| GEN_NUMBER_NONSTANDARD | invalid_format | cell | medium | a number stored as text that can be converted (`₹1,299.00`, `Rs. 39,634`) |
| GEN_NUMBER_INVALID | invalid_format | cell | high | not a number; a fraction in a whole-number column |
| GEN_BOOLEAN_INVALID | invalid_format | cell | high | not true/false (any capitals) |
| GEN_CATEGORY_VARIANT | inconsistent_category | cell | medium | same as a standard value apart from spaces/capitals, or an approved alias |
| GEN_CATEGORY_UNKNOWN | inconsistent_category | cell | high | not in the vocabulary or its aliases |
| GEN_RANGE | outlier (business_rule) | cell | high | outside the contract minimum/maximum |
| GEN_DUPLICATE_EXACT | duplicate_record | record | high | same key and identical content as an earlier record |
| GEN_DUPLICATE_CONFLICT | duplicate_record | record | critical | same key, different content (differing columns listed) |
| GEN_ORPHAN | orphan_record | record | critical | a mandatory link points to a record that does not exist |
| GEN_INVALID_REFERENCE | invalid_reference | cell | medium | an optional link points to a record that does not exist |

## Fashion Retail rules

| Rule | Dataset | Category | Severity | Logic |
|---|---|---|---|---|
| PRD_COST_BELOW_PRICE | products | inconsistent_values | high | `unit_cost` ≥ `list_price` |
| PRD_SUBCATEGORY_IN_CATEGORY | products | inconsistent_values | medium | the (standardised) subcategory belongs to another category |
| SAL_LINE_ARITHMETIC | sales | inconsistent_values | high | \|quantity × unit_price − discount_amount − net_amount\| > ₹0.01 |
| SAL_PRICE_VS_LIST | sales | outlier (business_rule) | high | unit_price ÷ product list_price outside 0.5–2.0; postponed when the product's list_price has its own finding |
| SAL_ORDER_SAME_DATE | sales | inconsistent_values | medium | lines of one order have different readable dates (all lines flagged) |
| RET_AFTER_SALE | returns | inconsistent_values | high | `return_date < order_date` (same-day returns allowed) |
| RET_TOTAL_QTY_NOT_ABOVE_SALE | returns | inconsistent_values | high | running total of a sale's returns, in (return_date, source_row) order, exceeds the sold quantity; the returns that push it over are flagged |
| RET_REFUND_MATCHES_SALE | returns | inconsistent_values | high | refund ≠ sale net_amount × returned ÷ sold quantity |
| INV_BALANCE | inventory | inconsistent_values | high | `opening + received + returned − sold ≠ closing` |
| INV_STOCKOUT_FLAG | inventory | inconsistent_values | medium | `is_stockout` disagrees with `closing_stock = 0` |
| INV_CARRY_FORWARD | inventory | inconsistent_values | high | same product, consecutive calendar days: `opening(d+1) ≠ closing(d)`; not checkable across a day with several snapshots of the product |
| EXP_AMOUNT_TYPICAL | expenses | outlier (statistical) | medium | amount > 5× or < 1/5 of its category median; flag only, kept in totals |
| MKT_CLICKS_LE_IMPRESSIONS | marketing | inconsistent_values | high | clicks > impressions |
| MKT_CHANNEL_MATCHES_CAMPAIGN | marketing | inconsistent_values | medium | the campaign name does not start with the standardised channel |

## Decisions and thresholds

- **Required/optional:** everything is required except `customers.city` and `customers.age_band`.
  Empty optional values produce no finding.
- **Relationships:** all four are mandatory (sales → customers, sales → products, returns → sales,
  inventory → products). Matching always uses `business_id` + id.
- **Categories:** exact match after trimming spaces and ignoring capitals; otherwise only explicit
  aliases (Bombay → Mumbai, Bangalore → Bengaluru; New Delhi stays separate). No fuzzy matching.
- **ID formats** (verified against the generator and every raw value): `P\d{4,}`, `FR-[A-Z]{3}-\d{4,}`,
  `C\d{6,}`, `S\d{7,}`, `O\d{7,}`, `R\d{6,}`, `E\d{5,}`, `M\d{5,}`.
- **Date window:** from `core.businesses` (2026-01-01 to 2026-06-30). Signup dates may predate it but not
  follow it.
- **Thresholds** (config): max 10 units per sales line; price ratio 0.5–2.0; expense ratio 5 with at least
  5 valid values per category, "other" excluded; money tolerance ₹0.01; day/month agreement 0.95 (reported only).

### Why the price ratio is 0.5–2.0

The generator's legitimate prices are the list price or a 15% rise rounded to a price ending in 99, giving
ratios of 1.00–1.25; discounts are a separate field and never change `unit_price`. In the raw data, the
153,054 arithmetically valid sales have ratios of 1.00–1.18, and none falls outside the range, while the
decimal-shift errors have ratios of about 100. Limitations: the list price is a catalogue snapshot,
clearance sales below half price would be flagged, and errors inside the range (e.g. ×1.5) are not caught
by this rule.

### Expense outliers

The median uses primary records only (no duplicate copies) with the correct business, a recognised
category, and a readable amount > 0. Categories with fewer than 5 such values are not checked and are
listed in the summary. Flagged expenses stay in the data and in totals.

## Numbers and identifiers

Whole values only: a pattern must match the entire value, so no character is ignored. Only ASCII digits 0–9 are digits: values such as `١٢٣` or full-width `１２` are invalid, and
identifier patterns (`\d`) accept 0–9 only. Plain numbers (`1299.00`, `-5`) are standard; text numbers
with spaces, `₹`, `Rs.`/`Rs` or `INR` (any capitals) and thousands separators are non-standard and
converted, but only when the separators form valid groups: Western `1,234,567` or Indian `12,34,567`.
`1,2,3`, `100,`, `1.000,50`, `1e5`, `+5`, `.5` and similar are invalid, never guessed.

**Whitespace (one rule for dates and numbers).** Spaces, tabs or other horizontal spaces around the value:
non-standard but readable (reported, with the standard form as expected value). A line break anywhere in
the value (before, after or inside; any character `str.splitlines` treats as a line break): invalid, never
read. Only whitespace: empty. Identifiers and booleans are never trimmed, so any surrounding whitespace
makes them invalid. Category labels follow the approved `normalise_label` rule.

**Profiling reads values the same way.** The profiler uses the same parsers (`parse_column`, `value_shapes`)
as detection, and each numeric and date column profile includes `detection_reading`: how many values
detection reads as standard, non-standard, ambiguous (dates) or invalid. The profile counts every record,
detection only primary records, so the two differ exactly by the values on duplicate copies.

## Dates

Numeric dates (`dd/mm/yyyy` style with `/` or `-`) are read both day-first and month-first:
none valid → GEN_DATE_INVALID; one valid, or both giving the same date → GEN_DATE_NONSTANDARD with the
ISO date as the expected value; two different valid dates → GEN_DATE_AMBIGUOUS with **no** expected value.
Day/month evidence is reported in the summary only and never used. Ambiguous dates make date comparisons
(window, return after sale, order dates, carry-forward) not checkable for that record. A date with
surrounding spaces keeps its reading (e.g. ` 05/03/2026 ` is still ambiguous); with a line break it is
invalid (see "Whitespace").

## Avoiding double counting

- **Primary record:** the earliest `source_row` for each `business_id` + key. Copies get only a duplicate
  finding.
- **Exact vs conflicting copies:** decided by comparing the original text of every column of the copy with
  the primary record (one extra pass over the file at the end of the table). A matching 64-bit content
  fingerprint only marks a candidate; if the text differs despite a matching fingerprint, the copy is a
  conflicting duplicate and the collision is noted in the summary.
- **Not checkable:** a rule whose inputs are empty, unreadable or ambiguous is not evaluated; the summary
  counts these records per rule and reason.
- **Secondary findings:** if a rule fails because of another finding on the record (a range breach, a price
  far from list price, a wrong business_id), it records `root_cause_finding_id` and `is_primary = false`.
  Summary counts by category, severity and rule include primary findings only.
- **Postponed:** refund and return-quantity checks are postponed to post-cleaning validation (2.4) when the
  sale itself has problems on quantity, price, discount or net amount.
- **Inventory carry-forward:** compares only primary records with a readable date, a known product and
  readable stock; gaps between dates are skipped and counted. If one product has several primary
  snapshots on the same day (possible when the date is written in two forms, so the raw keys differ), the
  order between them is unknown: the comparisons into and out of that day are skipped and counted.
- **Not checkable vs passed:** every record a rule could not evaluate is counted in the summary
  (`not_checkable`, with the reason, or `postponed_to_post_cleaning_validation`). This includes links that
  are malformed or empty (`GEN_ORPHAN`), a parent table that could not be indexed, and price checks without
  a usable product, unit price or list price. The price check is postponed when the product's
  `list_price` has its own finding, so the sale is not blamed for the product's error.

## Finding IDs and order

`{dataset}:{scope}:{rule_id}:{column or -}`, where scope is `r` + 10-digit `source_row`, or `d` for
dataset-level findings (keyed by column name). Each rule makes at most one finding per record and column, so
IDs are unique and independent of chunk size; the run stops if a duplicate ID ever appears. Findings are
ordered by dataset (contract order), then `source_row`, contract column position and rule, with
dataset-level findings first and, within a record, record-level findings before cell findings.

## Memory

Measured on this checkpoint (see the test report for the method). What is bounded, and by what:

| Part | Bounded by | Notes |
|---|---|---|
| One chunk being read, checked and its findings sorted | `chunk_size` (default 50,000) | the main peak of a run |
| End-of-table findings | `chunk_size` while produced; `batch_rows` (default 10,000) while stored and merged | frames are cut to `batch_rows` before buffering; no frame larger than `batch_rows` is buffered, written, read or appended during storage and merging |
| Sorted run files | fewer than 8 per merge level (log₈ levels) | merged level by level, like an external sort |
| Files open | one per merge source while merging | closed when the merge ends, also when it fails |

What still grows with the data (unavoidable for these rules, compact values only):

- the values end-of-table rules need as a whole: order dates (order id, day), inventory stock values, expense
  amounts with their raw text, return quantities;
- parent indexes for linked tables (products, customers, sales): key, source_row and typed values;
- the duplicate tracker: one entry per distinct key, plus one per copy; while copies are verified, the text
  of a primary record is held only until its last copy has been compared.

All of these are released when they are no longer needed (the tracker and collections at the end of each
table). On the full Fashion Retail data a whole run peaked at about 220 MB resident memory with
`chunk_size` 50,000 and about 175 MB with 7,919 or 1,000 (Python and pandas alone use about 66 MB).
