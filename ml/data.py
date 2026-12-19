"""ML inputs: the verified daily marts and the processed expenses.

Reuses the analytics layer instead of re-aggregating anything:
- analytics.data.load_dataset verifies the processed tables (fingerprint and validation gate);
- the marts are accepted only if their manifest matches that verified fingerprint and each file's SHA-256
  (the same checks as analytics.marts.check_marts, without loading the dataset twice).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from analytics.data import SPEND_TABLES, load_dataset
from analytics.marts import MANIFEST, MART_NAMES, MART_VERSION, marts_dir
from core.paths import DATA_DIR
from pipeline.ingestion.raw_reader import file_sha256

# Daily variable costs that scale with order volume (fixed monthly costs such as rent are not daily signals).
VARIABLE_EXPENSE_CATEGORIES = ("logistics", "packaging")


class MLInputError(RuntimeError):
    """The marts are missing or do not match the verified processed data."""


@dataclass(frozen=True)
class MLInputs:
    business_id: str
    window: tuple                    # (start, end) as ISO dates
    data_fingerprint: str            # the verified processed-data digest the marts were built from
    business_day: pd.DataFrame
    category_day: pd.DataFrame
    product_day: pd.DataFrame
    variable_expenses: pd.DataFrame  # date, variable_expense (logistics + packaging per day)


def read_marts(business_id: str, fingerprint_digest: str, data_dir: Path = DATA_DIR) -> dict:
    """The three marts as DataFrames, after checking the manifest against the verified fingerprint and SHA-256."""
    folder = marts_dir(business_id, Path(data_dir))
    manifest_path = folder / MANIFEST
    if not manifest_path.is_file():
        raise MLInputError(f"no mart manifest at {manifest_path}; build the marts first (python -m analytics.marts)")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    if manifest.get("mart_version") != MART_VERSION:
        problems.append(f"mart version {manifest.get('mart_version')} differs from {MART_VERSION}")
    if (manifest.get("data_fingerprint") or {}).get("digest") != fingerprint_digest:
        problems.append("the processed data changed since the marts were built")
    frames = {}
    for name in MART_NAMES:
        entry = (manifest.get("files") or {}).get(name)
        if not entry:
            problems.append(f"{name} is not in the manifest")
            continue
        path = folder / entry["file"]
        if not path.is_file():
            problems.append(f"{path.name} is missing")
        elif file_sha256(path) != entry["sha256"]:
            problems.append(f"{path.name} changed since it was built")
        else:
            frames[name] = pd.read_parquet(path)
    if problems:
        raise MLInputError("; ".join(problems))
    for frame in frames.values():
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    return frames


def daily_variable_expenses(expenses: pd.DataFrame, start, end) -> pd.DataFrame:
    """Logistics + packaging per calendar day of the window (0 on a day with no such expense)."""
    dates = pd.to_datetime(expenses[SPEND_TABLES["expenses"]], errors="coerce").dt.normalize()
    category = expenses["category"].astype("string").str.lower()
    amount = pd.to_numeric(expenses["amount"], errors="coerce")
    mask = category.isin(VARIABLE_EXPENSE_CATEGORIES) & dates.notna() & amount.notna()
    daily = amount[mask].groupby(dates[mask]).sum()
    days = pd.date_range(start, end, freq="D")
    return pd.DataFrame({"date": days, "variable_expense": daily.reindex(days, fill_value=0.0).to_numpy()})


def load_inputs(business_id: str, data_dir: Path = DATA_DIR) -> MLInputs:
    """Verified dataset → verified marts + daily variable expenses."""
    ds = load_dataset(business_id, Path(data_dir))
    digest = ds.fingerprint["digest"]
    marts = read_marts(business_id, digest, data_dir)
    start, end = (str(d)[:10] for d in ds.window)
    return MLInputs(business_id=business_id, window=(start, end), data_fingerprint=digest,
                    business_day=marts["business_day"], category_day=marts["category_day"],
                    product_day=marts["product_day"],
                    variable_expenses=daily_variable_expenses(ds.table("expenses"), start, end))
