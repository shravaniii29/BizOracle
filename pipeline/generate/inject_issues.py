"""Add realistic data quality problems to clean tables and record each one.

Supported issue types (``IssueSpec.type``) and their ``params``:
- missing_value:          (none) value replaced with an empty cell
- format_inconsistency:   kind="date", formats=[strftime patterns]
                          kind="currency", template="₹{:,.2f}"
- category_inconsistency: transforms=["lower","upper","title","pad","alias"], aliases={...}
- outlier:                kind="replace", range=[low, high]  or  kind="multiply", factor=N
- invalid_value:          kind="negate"
- orphan_reference:       references="table.column" (replaced with a well-formed id that does not exist)
- duplicate_record:       exact copies of whole rows, inserted at random positions

Within one column, each row receives at most one issue, so every injected
problem can be counted exactly. No marker column is added: the raw files must
not reveal which rows were changed.
"""

from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

from pipeline.generate.specs import IssueSpec

KEY_COLUMNS = {
    "products": "product_id",
    "customers": "customer_id",
    "sales": "sale_id",
    "returns": "return_id",
    "expenses": "expense_id",
    "marketing": "spend_id",
}

_TRANSFORMS = {
    "lower": str.lower,
    "upper": str.upper,
    "title": str.title,
    "pad": lambda value: f" {value} ",
}


def _variants(value: str, transforms: list[str], aliases: dict) -> list[str]:
    """All distinct spellings of ``value`` that differ from it."""
    candidates = []
    for name in transforms:
        if name == "alias":
            candidate = aliases.get(value)
        else:
            candidate = _TRANSFORMS[name](value)
        if candidate is not None and candidate != value and candidate not in candidates:
            candidates.append(candidate)
    return candidates


def inject_issues(clean_tables: dict[str, pd.DataFrame], issues: tuple[IssueSpec, ...],
                  rng: np.random.Generator) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    tables = {name: df.copy() for name, df in clean_tables.items()}
    used = defaultdict(set)      # (table, column) -> row positions already changed
    records = []

    ordered = [i for i in issues if i.type != "duplicate_record"] + \
              [i for i in issues if i.type == "duplicate_record"]

    for spec in ordered:
        if spec.table not in KEY_COLUMNS:
            raise ValueError(f"Issue {spec.issue_id}: table '{spec.table}' has no single key column")
        df = tables[spec.table]
        key = KEY_COLUMNS[spec.table]
        n_target = max(1, round(spec.rate * len(df)))

        if spec.type == "duplicate_record":
            positions = np.sort(rng.choice(len(df), size=n_target, replace=False))
            copies = df.iloc[positions]
            order_key = np.concatenate([np.arange(len(df), dtype=float),
                                        rng.uniform(0, len(df), len(copies))])
            combined = pd.concat([df, copies], ignore_index=True)
            tables[spec.table] = combined.iloc[np.argsort(order_key, kind="stable")].reset_index(drop=True)
            records.append(_record(spec, copies[key].tolist(), {"extra_rows": len(copies)}))
            continue

        column = spec.column
        if df[column].dtype != object:
            df[column] = df[column].astype(object)
        values = df[column]
        free = np.array([p for p in range(len(df))
                         if p not in used[(spec.table, column)] and pd.notna(values.iat[p])])
        if spec.type == "category_inconsistency":
            # Only rows whose value actually has a different variant are eligible.
            free = np.array([p for p in free if _variants(str(values.iat[p]), spec.params["transforms"],
                                                          spec.params.get("aliases", {}))])
        n = min(n_target, len(free))
        positions = np.sort(rng.choice(free, size=n, replace=False)) if n else np.array([], dtype=int)
        details: dict = {}

        new_values = []
        if spec.type == "missing_value":
            new_values = [None] * n
        elif spec.type == "format_inconsistency" and spec.params["kind"] == "date":
            formats = spec.params["formats"]
            counts = defaultdict(int)
            for p in positions:
                fmt = formats[int(rng.integers(0, len(formats)))]
                counts[fmt] += 1
                new_values.append(datetime.strptime(values.iat[p], "%Y-%m-%d").strftime(fmt))
            details["formats_used"] = dict(sorted(counts.items()))
        elif spec.type == "format_inconsistency" and spec.params["kind"] == "currency":
            template = spec.params["template"]
            new_values = [template.format(float(values.iat[p])) for p in positions]
            details["template"] = template
        elif spec.type == "category_inconsistency":
            variants = defaultdict(set)
            for p in positions:
                original = str(values.iat[p])
                options = _variants(original, spec.params["transforms"], spec.params.get("aliases", {}))
                changed = options[int(rng.integers(0, len(options)))]
                variants[original].add(changed)
                new_values.append(changed)
            details["variants"] = {k: sorted(v) for k, v in sorted(variants.items())}
        elif spec.type == "outlier" and spec.params["kind"] == "replace":
            low, high = spec.params["range"]
            new_values = [int(rng.integers(low, high + 1)) for _ in positions]
            details["range"] = [low, high]
        elif spec.type == "outlier" and spec.params["kind"] == "multiply":
            factor = spec.params["factor"]
            new_values = [round(float(values.iat[p]) * factor, 2) for p in positions]
            details["factor"] = factor
        elif spec.type == "invalid_value" and spec.params["kind"] == "negate":
            new_values = [-values.iat[p] for p in positions]
            details["kind"] = "negative value"
        elif spec.type == "orphan_reference":
            # Same format as real ids (e.g. S0154321), numbered just beyond the highest real
            # id, like a sale that was later deleted. Only a reference check can find them.
            ref_table, ref_column = spec.params["references"].split(".")
            existing = tables[ref_table][ref_column].astype(str)
            sample = existing.iat[0]
            prefix = sample.rstrip("0123456789")
            width = len(sample) - len(prefix)
            highest = int(existing.str[len(prefix):].astype(int).max())
            numbers = np.sort(rng.choice(np.arange(highest + 1, highest + 1 + 20 * max(n, 1)),
                                         size=n, replace=False))
            new_values = [f"{prefix}{int(number):0{width}d}" for number in numbers]
            details["references"] = spec.params["references"]
        else:
            raise ValueError(f"Issue {spec.issue_id}: unsupported type/params {spec.type} {spec.params}")

        for p, value in zip(positions, new_values):
            df.iat[p, df.columns.get_loc(column)] = value
        used[(spec.table, column)].update(int(p) for p in positions)
        records.append(_record(spec, df[key].iloc[positions].tolist(), details))

    return tables, records


def _record(spec: IssueSpec, keys: list, details: dict) -> dict:
    return {
        "issue_id": spec.issue_id,
        "type": spec.type,
        "table": spec.table,
        "column": spec.column,
        "count": len(keys),
        "record_keys": [str(k) for k in keys],
        "details": details,
    }


def to_csv_ready(df: pd.DataFrame) -> pd.DataFrame:
    """Format floats stored in text columns the same way as numeric columns (2 decimals)."""
    out = df.copy()
    for column in out.columns:
        if out[column].dtype == object:
            out[column] = [f"{v:.2f}" if isinstance(v, float) and not np.isnan(v) else v
                           for v in out[column]]
    return out
