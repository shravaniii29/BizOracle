# BizOracle data cleaning rules (Stage 2.3)

Stage 2.3 **cleans** the raw data using the findings of Stage 2.2 detection. Every change is driven by a
detection finding and is recorded in the cleaning log with that finding's `finding_id`. Quality scoring is
a separate stage and is not part of cleaning.

Where things live:

- `pipeline/quality/clean_rules.py`: the rule catalogue, how every detection rule is handled, and the pure
  correction functions.
- `pipeline/quality/config/fashion_retail.py` (`CLEANING`): the approved switches.
- `pipeline/quality/clean_log.py`: the output schemas and batch writers.
- `pipeline/quality/clean.py`: the engine and the command line.

Run (after detection):

```
python -m pipeline.quality.detect --business fashion_retail --overwrite
python -m pipeline.quality.clean  --business fashion_retail [--chunk-size 50000] [--csv] [--overwrite]
```

**Contract version 1.2.0.** Adding the cleaning section raised the contract version from 1.1.0 to 1.2.0.
Cleaning refuses findings produced under another contract version, so detection must be re-run once (with
`--overwrite`) after installing this stage. The detection rules and thresholds themselves are unchanged.

## Inputs and refusals

Cleaning reads `data/raw/<business>/*.csv` and `data/quality_reports/<business>/detection/`
(`findings.parquet` and `detection_summary.json`). It refuses to start (`CleaningInputError`, nothing
written) when:

- the detection outputs are missing;
- the detection summary was produced for another business or under another contract version;
- the SHA-256 of a raw file differs from the one detection recorded (the raw data changed since detection);
- a raw file has malformed records (the raw reader's check from Stage 2.2);
- a required column is missing from a raw file (`DS_MISSING_COLUMN`);
- outputs already exist and `--overwrite` was not given (`FileExistsError`).

Raw files are only read. Their SHA-256 values are checked again after each table and at the end. A change
during the run aborts it (`CleaningIntegrityError`) and nothing is published. The evaluation answer key is
never accessed.

## Outputs

| Path | Content |
|---|---|
| `data/processed/<business>/<table>.parquet` | Kept records, typed, with `source_row`, `business_id`, `dq_status` and `dq_flags` |
| `data/processed/<business>/quarantine/<table>.parquet` | Quarantined records with their **raw** values, plus `quarantine_reasons` and `finding_ids` |
| `data/quality_reports/<business>/cleaning/cleaning_log.parquet` | One entry per correction, flag, quarantined record or removed copy |
| `data/quality_reports/<business>/cleaning/cleaning_summary.json` | Exact counts, inputs (SHA-256 values) and settings |

With `--csv`, a CSV copy is written next to each Parquet file, with dates written as `YYYY-MM-DD`.
Profiling and detection outputs are not touched.

**Processed records**
- They keep `business_id` and `source_row`. `source_row` is the raw record number, counting from 1 with
  the header excluded.
- Types follow the contract:
  - dates: `datetime64[ns]`;
  - money and decimals: `float64`;
  - integers: nullable `Int64`;
  - booleans: nullable `boolean`;
  - everything else: text, with empty values as null.
- `dq_status` is one of `clean`, `corrected`, `flagged` or `corrected_flagged`. A conversion counts as a
  correction.
- `dq_flags` lists the flagging cleaning rules, separated by `;` and sorted. It is empty when there are none.

**Quarantined records** keep every raw value exactly as read, with no partial corrections. They include
every raw column, including extra columns that are not in the contract. `quarantine_reasons` lists the
cleaning rules, and `finding_ids` lists *all* the record's detection findings. A record quarantined only by
cascade has no finding of its own.

**Cleaning log columns**
- `log_id`, `dataset`, `business_id`, `source_row`, `record_key`, `column`;
- `action`: `corrected`, `flagged`, `quarantined` or `removed_duplicate`;
- `cleaning_rule`, `detection_rule`, `finding_ids`;
- `original_value`, `corrected_value`, `reason`, `evidence`.

`log_id` is deterministic: `{dataset}:r{source_row:010d}:{cleaning_rule}:{detection_rule or -}:{column or -}`.
Dataset-level entries use `{dataset}:d:...`. The detection rule is part of the id because one record can
have two findings with the same cleaning rule and column.

Each detection `finding_id` appears in exactly one log entry. A correction that resolves several findings
lists them all; for example, D1 lists both the range finding and the line-arithmetic finding. Identifier
and free-text values are shown as `<hidden>`. Category, date and number values are shown, so the original
value of an emptied unknown category stays in the log (D10).

## Decision per record

Each raw record gets exactly one outcome:

1. **Removed:** an exact copy of an earlier record (`GEN_DUPLICATE_EXACT`). The earliest record, the
   primary, is kept and processed normally.
2. **Quarantined:** any quarantine reason applies. The whole raw record goes to quarantine, with one log
   entry that lists all its findings and reasons.
3. **Kept:** everything else, after conversions and approved corrections, with flags.

Order inside a record:
1. Quarantine reasons. If one applies, nothing is corrected.
2. Conversions (dates, numbers, categories).
3. Value corrections, in this order: D2, D1, D3. D3 uses the sale as corrected.
4. Flags.

A correction uses a supporting field only if that field is **clean**. Clean means:
- the field is readable;
- it has no other open finding.

A conversion, or a correction already applied, counts as clean. Line-arithmetic and refund-match findings
that are being resolved do not count against a field.

## Approved decisions

| | Decision | Cleaning rule |
|---|---|---|
| D1 | Out-of-range sales `quantity` set to `(net + discount) / unit_price` when all of these hold: the result is a whole number from 1 to 10; the arithmetic then holds to ₹0.01; `unit_price`, `discount_amount` and `net_amount` are clean. For a negative quantity, the result must also equal its absolute value | `CLN_QTY_FROM_ARITHMETIC` |
| D2 | `unit_price` divided by 100 when both hold: the result is within 0.5–2.0 × the product's (clean) list price, **and** the line arithmetic then holds to ₹0.01. Quantity, discount and net must be clean | `CLN_PRICE_X100` |
| D3 | Negative `refund_amount` made positive only when its absolute value equals the expected refund, `sale net / sale quantity × returned quantity` (rounded to 2 decimals). The sale must be kept, and its quantity and net must be clean, as corrected | `CLN_REFUND_SIGN` |
| D4 | Ambiguous sales `order_date` resolved when the other kept lines of the same `order_id` agree on exactly one readable date, and that date is one of its two readings. Otherwise the record is quarantined | `CLN_DATE_SIBLING` / `CLN_DATE_UNRESOLVED` |
| D5 | Missing `sales.customer_id` kept empty and flagged | `CLN_MISSING_KEEP` |
| D6 | Missing `payment_method`, product `subcategory` and expense `vendor` kept empty and flagged; **never inferred** | `CLN_MISSING_KEEP` |
| D7 | Records whose mandatory parent is quarantined are quarantined (returns of quarantined sales) | `CLN_PARENT_QUARANTINED` |
| D8 | `dq_status` and `dq_flags` added to processed records | — |
| D9 | Every record of a key with conflicting duplicates is quarantined: the primary and every differing copy | `CLN_DUP_CONFLICT` |
| D10 | Unknown category value: the field is emptied and flagged, and the original value is kept in the log | `CLN_CATEGORY_UNKNOWN` |

These earlier decisions are still in force:
- Bombay → Mumbai and Bangalore → Bengaluru; New Delhi stays separate from Delhi.
- No fuzzy matching.
- Expense outliers are flagged and kept in totals.
- Same-day returns are allowed.
- The price ratio range is 0.5–2.0.

D4 applies to sales only; return dates are never resolved from other records. Planning for D4 is a
separate pass over the sales file before the main pass. Day/month evidence counts are never used.

## Handling of every detection rule

| Detection rule | Handling |
|---|---|
| `DS_MISSING_COLUMN` | Refuse to clean |
| `DS_UNEXPECTED_COLUMN` | Dataset flag (`CLN_DATASET`). The column is not carried to processed data but is kept in quarantine |
| `GEN_BUSINESS_ID` | Quarantine (`CLN_BUSINESS_ID`) |
| `GEN_KEY_MISSING` | Quarantine (`CLN_MISSING_OTHER`) |
| `GEN_MISSING_REQUIRED` | Approved columns: keep empty and flag (`CLN_MISSING_KEEP`). Otherwise quarantine (`CLN_MISSING_OTHER`) |
| `GEN_ID_FORMAT` | Key or mandatory link: quarantine. Otherwise flag, value kept (`CLN_ID_FORMAT`) |
| `GEN_DATE_NONSTANDARD` | Convert (`CLN_DATE_ISO`) |
| `GEN_DATE_AMBIGUOUS` | D4 for sales `order_date`. Otherwise quarantine (`CLN_DATE_UNRESOLVED`) |
| `GEN_DATE_INVALID` | Required: quarantine. Optional: empty and flag (`CLN_DATE_INVALID`) |
| `GEN_DATE_OUTSIDE_WINDOW` | Flag, value kept (`CLN_FLAG_ONLY`) |
| `GEN_NUMBER_NONSTANDARD` | Convert (`CLN_NUMBER`) |
| `GEN_NUMBER_INVALID` | Required: quarantine. Optional: empty and flag (`CLN_NUMBER_INVALID`) |
| `GEN_BOOLEAN_INVALID` | Required: quarantine. Optional: empty and flag (`CLN_BOOLEAN_INVALID`) |
| `GEN_CATEGORY_VARIANT` | Convert to the standard label (`CLN_CATEGORY`) |
| `GEN_CATEGORY_UNKNOWN` | D10 (`CLN_CATEGORY_UNKNOWN`) |
| `GEN_RANGE` | D1 for sales `quantity` and D3 for `refund_amount`, where they apply. Otherwise quarantine (`CLN_RANGE_OTHER`) |
| `GEN_DUPLICATE_EXACT` | Remove the copy (`CLN_DUP_EXACT`) |
| `GEN_DUPLICATE_CONFLICT` | D9 (`CLN_DUP_CONFLICT`) |
| `GEN_ORPHAN` | Quarantine (`CLN_ORPHAN`) |
| `GEN_INVALID_REFERENCE` | Optional link emptied and flagged (`CLN_INVALID_REF`) |
| `SAL_LINE_ARITHMETIC` | Resolved by D1 or D2 where the arithmetic then holds. Otherwise quarantine (`CLN_ARITH_OTHER`) |
| `SAL_PRICE_VS_LIST` | Resolved by D2. Otherwise flag (`CLN_PRICE_OTHER`) |
| `RET_REFUND_MATCHES_SALE` | Resolved by D3. Otherwise flag (`CLN_FLAG_ONLY`) |
| `SAL_ORDER_SAME_DATE`, `RET_AFTER_SALE`, `RET_TOTAL_QTY_NOT_ABOVE_SALE`, `INV_BALANCE`, `INV_STOCKOUT_FLAG`, `INV_CARRY_FORWARD`, `PRD_COST_BELOW_PRICE`, `PRD_SUBCATEGORY_IN_CATEGORY`, `EXP_AMOUNT_TYPICAL`, `MKT_CLICKS_LE_IMPRESSIONS`, `MKT_CHANNEL_MATCHES_CAMPAIGN` | Flag, value kept (`CLN_FLAG_ONLY`). These are re-checked in post-cleaning validation (Stage 2.4) |

Two gap-filling choices had no explicit decision, so both take the conservative option:
- `GEN_DATE_OUTSIDE_WINDOW` is flagged rather than quarantined.
- `CLN_BOOLEAN_INVALID` follows the same required/optional rule as invalid dates and numbers.

A test (`check_coverage`) fails if a detection rule is added without a cleaning handling.

## Guarantees

- **Accounting.** For every table, processed + quarantined + removed = raw records, as recorded by
  detection. This is checked at the end of every run; a mismatch aborts the run.
- **Each finding handled once.** Every `finding_id` appears in exactly one log entry. Handling a finding
  twice, or leaving one unhandled, raises an error. The number of logged findings must equal the number of
  detected findings for each table.
- **Relationships.** Every mandatory link of a kept record resolves to a kept parent. An empty link is
  allowed only for an approved column (D5). This is checked during the run; a failure raises
  `CleaningIntegrityError`.
- **Raw data untouched.** SHA-256 values are checked before, during and after the run.
- **All-or-nothing publishing.** Outputs are staged and published to both targets (processed data and the
  cleaning report folder) in one step. On any failure, the previous outputs remain, or nothing on a first
  run, and no staging folder is left behind.
- **Deterministic and chunk-size independent.** Results are identical for any `--chunk-size`.

## Memory

Raw files are streamed in chunks, and every output is written one batch per chunk. Only the following grow
with the data:
- the compact findings of the table being cleaned;
- for referenced tables, the kept parent records' keys, numeric values and clean-flags (used for the
  integrity check and for D2/D3);
- the keys of quarantined parent records (used for D7);
- for D4, at most two dates per order from the planning pass.

At full size (255,261 raw records, seed 42), cleaning takes about 10 seconds. The tracemalloc peak is
about 95 MB at chunk size 50,000 and 54 MB at chunk size 5,000. Peak process memory (RSS) is about
209 MB at 50,000, 168 MB at 7,919 and 156 MB at 1,000.
