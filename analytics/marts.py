"""Persisted daily marts (CP 3.3): business-day, category-day and product-day, with a fingerprint manifest and
staged, all-or-nothing publishing.

Usage (from the project root, after validation):
    python -m analytics.marts --business fashion_retail              # build (refuses if marts exist)
    python -m analytics.marts --business fashion_retail --overwrite  # rebuild and replace
    python -m analytics.marts --business fashion_retail --check      # are the marts current for today's inputs?

Output: data/analytics/<business>/marts/ with business_day, category_day and product_day tables (Parquet; the test
format in tests) and manifest.json. There is no output-path option. The folder is git-ignored.

Every mart column is a catalogue KPI value for that day (and category or product), computed through the analytics
layer, or a processed inventory field copied as it is:
- business_day (one row per day): the 8 core KPIs (core.metrics per day bucket); cogs, restocked_cost,
  realised_gross_profit, opex, marketing_spend, impressions, clicks and new_customers through
  analytics.catalogue.compute (cogs and restocked_cost are read from the components of the realised_gross_profit
  result: the three KPIs share one components function, §6); returned_units, restockable_returned_units and
  stockout_days from count_columns (below);
- category_day (one row per category per day): the 8 core KPIs with the category filter, and the three count
  columns. No cost columns (decision M-2);
- product_day (one row per product per day): gross_sales, discounts, net_sales, refunds, net_realised_revenue, orders
  and units from core.metrics on that product's rows (decision M-1: core only; product-days with no sale and no
  return get core's own result for an empty partition), returned_units (the returned_units scope: returns of the
  product's sales by return_date), the processed inventory fields of that product-day, and below_reorder
  (closing_stock <= reorder_point, catalogue §7). A product-day with no processed inventory row has empty
  inventory fields.

Resource use (CP 3.3 performance revision): the build is single-process and single-threaded, and limits the native
thread pools (OpenBLAS, OpenMP, MKL, numexpr, pyarrow) to one thread. The three count columns are computed in one
pass each over the scope the KPIs use (count_columns), instead of one KPI call per day and category: a filtered KPI
call rebuilds its coverage block from the full tables, which made about 4,000 such calls the dominant cost. The
product-day loop gives core only the columns it reads, does every per-row lookup once as an integer array and
writes into fixed-size column arrays. Temporary data is released between phases; progress goes to stderr.

Before anything is published the build checks (MartReconciliationError otherwise, nothing published):
0. the count columns equal direct KPI calls on every business day and on a fixed sample of 30 category-days;
1. category_day summed over categories equals business_day for every additive column and day;
2. product_day summed per (date, category) equals category_day for the additive revenue columns and returned units;
3. a deterministic sample of 200 product-days equals direct calls with the product_id filter (core_values, the
   function every core KPI returns, for the revenue columns; compute for returned_units);
4. window totals of business_day equal the window-level KPIs.
Money is compared to the paisa, allowing core's own per-call rounding (half a paisa per part); counts exactly.

Fingerprints: load_dataset refuses data that failed validation, another contract version or changed files; just
before publishing, verify_inputs_unchanged checks again. The manifest (no timestamps) records the mart version, the
dataset fingerprint, each file's SHA-256, rows and column types, the reconciliation results, and the pandas/pyarrow
versions: the same inputs in the same environment give byte-identical files.

Publishing reuses pipeline.quality.outputs.StagedOutputs (commit, rollback, cleanup) through a subclass whose only
target is data/analytics/<business>/marts/ (decision M-4: the Stage 2 module is unchanged).

Reads only through analytics.data. Never reads Parquet (the manifest check hashes files and reads the manifest JSON).
Exit codes: 0 success (or marts current); 1 refused or stale; 2 usage error.
"""

import os

# Bounded resources (before numpy loads): the build is single-threaded work, so native thread pools only add memory
# and contention. Takes effect when the marts command line starts a fresh process; an explicit setting is kept.
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402  (after the thread limits on purpose)
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from analytics import periods as P
from analytics.catalogue import compute
from analytics.data import AnalyticsInputError, load_dataset, returns_in_scope, verify_inputs_unchanged
from analytics.kpis import CORE_KPIS, _core, core_by_bucket, core_values
from analytics.kpis.inventory import _inventory
from analytics.kpis.returns import _non_restockable
from analytics.report import print_json
from core.paths import DATA_DIR
from pipeline.ingestion.raw_reader import file_sha256
from pipeline.quality import clean_log as L
from pipeline.quality.outputs import (STAGING_TAG, InterruptedRunFound, OutputReplaceError, StagedOutputs,
                                      UnsafeOutputPath, _is_run_folder, _sibling)

MART_VERSION = "1.0.0"
MART_NAMES = ("business_day", "category_day", "product_day")
MANIFEST = "manifest.json"
EXIT_OK, EXIT_REFUSED = 0, 1
SAMPLE_SIZE = 200
PAISA = Decimal("0.01")

MONEY_CORE = ("gross_sales", "discounts", "net_sales", "refunds", "net_realised_revenue")
BUSINESS_EXTRA = ("returned_units", "restockable_returned_units", "cogs", "restocked_cost", "realised_gross_profit",
                  "stockout_days", "opex", "marketing_spend", "impressions", "clicks", "new_customers")
PROFIT_TRIPLE = ("cogs", "restocked_cost", "realised_gross_profit")   # the KPIs' shared components (§6)
CATEGORY_EXTRA = ("returned_units", "restockable_returned_units", "stockout_days")
PRODUCT_CORE = MONEY_CORE + ("orders", "units")
COUNT_COLUMNS = ("returned_units", "restockable_returned_units", "stockout_days")   # one pass each (count_columns)
COUNT_SAMPLE_SIZE = 30                     # category-days checked against direct KPI calls
# The columns core.metrics.revenue_metrics reads; product-day core calls get only these (same values, less copying)
CORE_SALES_COLUMNS = ("business_id", "sale_id", "order_id", "order_date", "product_id", "quantity", "unit_price",
                      "discount_amount", "net_amount", "channel")
CORE_RETURN_COLUMNS = ("business_id", "sale_id", "return_date", "refund_amount")
INVENTORY_FIELDS = ("opening_stock", "units_received", "units_sold", "units_returned", "closing_stock",
                    "reorder_point", "is_stockout")

F, I, NI, S, B, D = L.FLOAT, L.INT, L.NULLABLE_INT, L.STRING, L.BOOLEAN, L.DATE
MONEY_COLUMNS = {"gross_sales", "discounts", "net_sales", "refunds", "net_realised_revenue", "avg_unit_price", "cogs",
                 "restocked_cost", "realised_gross_profit", "opex", "marketing_spend"}


def _types(columns) -> dict:
    out = {}
    for column in columns:
        if column == "date":
            out[column] = D
        elif column in ("category", "subcategory", "product_id"):
            out[column] = S
        elif column in MONEY_COLUMNS:
            out[column] = F
        elif column == "is_stockout" or column == "below_reorder":
            out[column] = B
        elif column in INVENTORY_FIELDS:
            out[column] = NI
        else:
            out[column] = I
    return out


SCHEMAS = {
    "business_day": _types(("date",) + CORE_KPIS + BUSINESS_EXTRA),
    "category_day": _types(("date", "category") + CORE_KPIS + CATEGORY_EXTRA),
    "product_day": _types(("date", "product_id", "category", "subcategory") + PRODUCT_CORE + ("returned_units",)
                          + INVENTORY_FIELDS + ("below_reorder",)),
}
# Columns that add up across categories (orders do not: an order can span categories) and across products
ADDITIVE_CATEGORY = MONEY_CORE + ("units", "returned_units", "restockable_returned_units", "stockout_days")
ADDITIVE_PRODUCT = MONEY_CORE + ("units", "returned_units")


class MartReconciliationError(RuntimeError):
    """A mart does not reconcile with the others or with direct KPI calls; nothing was published."""


# ---------- locations and staged publishing ----------

def analytics_root(business_id: str, data_dir: Path = DATA_DIR) -> Path:
    return Path(data_dir) / "analytics" / business_id


def marts_dir(business_id: str, data_dir: Path = DATA_DIR) -> Path:
    return analytics_root(business_id, data_dir) / "marts"


@dataclass
class MartStagedOutputs(StagedOutputs):
    """StagedOutputs with one target, data/analytics/<business>/marts/. commit, rollback and cleanup are inherited
    unchanged; only the target and the leftover check differ."""

    def __post_init__(self):
        self.run_id = self.run_id or uuid.uuid4().hex[:12]
        target = marts_dir(self.business_id, self.data_dir)
        root = analytics_root(self.business_id, self.data_dir).resolve()
        if self.targets and [Path(t).resolve() for t in self.targets] != [target.resolve()]:
            raise UnsafeOutputPath(f"marts are written only to {target}")
        resolved = target.resolve()
        if resolved.parent != root:
            raise UnsafeOutputPath(f"{target} resolves outside {root}")
        self.targets = (resolved,)
        self.staging = (_sibling(resolved, STAGING_TAG, self.run_id),)
        self.committed = False

    @property
    def marts(self) -> Path:
        return self.staging[0]

    @property
    def processed(self):
        raise AttributeError("MartStagedOutputs has no processed folder")

    @property
    def reports(self):
        raise AttributeError("MartStagedOutputs has no reports folder")

    def leftovers(self) -> list:
        target = self.targets[0]
        found = []
        for folder, prefix in ((target.parent, f".{target.name}"), (target, ".")):
            if folder.is_dir():
                found += [p for p in folder.iterdir() if p.is_dir() and p.name.startswith(prefix)
                          and _is_run_folder(p)]
        return sorted(found)

    def __enter__(self) -> "MartStagedOutputs":
        leftovers = self.leftovers()
        if leftovers:
            raise InterruptedRunFound(
                "Folders from an earlier, interrupted mart build were found. Nothing was changed. Check them (a "
                "backup folder holds the previous marts) and remove or restore them by hand before running again: "
                f"{[str(p) for p in leftovers]}")
        target = self.targets[0]
        if target.exists() and any(target.iterdir()) and not self.overwrite:
            raise FileExistsError(f"Marts already exist: {target}. Use --overwrite to replace them.")
        self.staging[0].mkdir(parents=True, exist_ok=False)
        return self


# ---------- building ----------

def _window_days(ds) -> list:
    return P.buckets(P.make_range(ds.window[0], ds.window[1], ds.window), P.DAY, ds.window)


def _value(ds, kpi_id, period, filters=None):
    return compute(ds, kpi_id, period, filters or {}).value


def release_memory() -> None:
    """Collect garbage and hand pyarrow's cached buffers back to the operating system (when pyarrow is loaded)."""
    gc.collect()
    pyarrow = sys.modules.get("pyarrow")
    if pyarrow is not None:
        pyarrow.default_memory_pool().release_unused()


def _progress(message: str) -> None:
    print(f"[marts] {message}", file=sys.stderr, flush=True)


def count_columns(ds) -> dict:
    """returned_units, restockable_returned_units and stockout_days per day, and per (day, category), in one pass
    each over the scope the KPIs themselves use: returns by return_date with their sale's attributes
    (returns_in_scope), restockable = reason not non-restockable (the KPI's own rule), stockout product-days =
    processed inventory with closing_stock = 0 (the inventory KPIs' own table). Rows with no category count in the
    business totals only, exactly as a category filter excludes them. Checked against direct KPI calls in
    verify_count_columns."""
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    returns = returns_in_scope(ds, window, {})[["return_date", "category", "reason", "quantity"]]
    returns = returns.assign(day=pd.to_datetime(returns["return_date"]).dt.normalize(),
                             restockable=~returns["reason"].isin(_non_restockable(ds)))
    returns = returns.assign(restockable_quantity=returns["quantity"].where(returns["restockable"], 0))
    inventory = _inventory(ds, {})
    inventory = inventory[(inventory["snapshot_date"] >= pd.Timestamp(window.start))
                          & (inventory["snapshot_date"] <= pd.Timestamp(window.end))]
    inventory = inventory.assign(day=inventory["snapshot_date"].dt.normalize(),
                                 stockout=(inventory["closing_stock"] == 0).astype("int64"))[["day", "category",
                                                                                              "stockout"]]
    out = {}
    for level, keys in (("business", ["day"]), ("category", ["day", "category"])):
        out[level] = {
            "returned_units": returns.groupby(keys)["quantity"].sum(),
            "restockable_returned_units": returns.groupby(keys)["restockable_quantity"].sum(),
            "stockout_days": inventory.groupby(keys)["stockout"].sum(),
        }
    del returns, inventory
    return out


def _count(series, key) -> int:
    value = series.get(key, 0)
    return 0 if pd.isna(value) else int(value)


def build_business_day(ds, counts=None) -> pd.DataFrame:
    counts = (counts or count_columns(ds))["business"]
    days = _window_days(ds)
    cores = core_by_bucket(ds, days, {})
    rows = []
    for day, core in zip(days, cores):
        key = pd.Timestamp(day.start)
        row = {"date": day.start}
        row.update({k: core[k] for k in CORE_KPIS})
        profit = compute(ds, "realised_gross_profit", day, {})
        for k in BUSINESS_EXTRA:
            if k in PROFIT_TRIPLE:          # one profitability call: cogs and restocked_cost are its components
                row[k] = profit.value if k == "realised_gross_profit" else profit.details[k]
            elif k in COUNT_COLUMNS:
                row[k] = _count(counts[k], key)
            else:
                row[k] = _value(ds, k, day)
        rows.append(row)
    return pd.DataFrame(rows, columns=list(SCHEMAS["business_day"]))


def build_category_day(ds, counts=None) -> pd.DataFrame:
    counts = (counts or count_columns(ds))["category"]
    days = _window_days(ds)
    rows = []
    for category in ds.vocabularies["category"]:
        for day, core in zip(days, core_by_bucket(ds, days, {"category": category})):
            key = (pd.Timestamp(day.start), category)
            row = {"date": day.start, "category": category}
            row.update({k: core[k] for k in CORE_KPIS})
            row.update({k: _count(counts[k], key) for k in CATEGORY_EXTRA})
            rows.append(row)
    frame = pd.DataFrame(rows, columns=list(SCHEMAS["category_day"]))
    return frame.sort_values(["date", "category"], kind="mergesort").reset_index(drop=True)


def _product_partitions(ds):
    """Positions of each product's sales and of the returns of those sales (the core_by_member partition)."""
    sales, returns = ds.table("sales"), ds.table("returns")
    product_of_row = ds.sale_attributes["product_id"].astype(object).to_numpy()
    product_of_sale = dict(zip(ds.sale_attributes["sale_id"], product_of_row))
    return_products = returns["sale_id"].map(product_of_sale).astype(object).to_numpy()
    sale_positions = pd.Series(np.arange(len(sales))).groupby(product_of_row).indices
    return_positions = pd.Series(np.arange(len(returns))).groupby(return_products).indices
    return sale_positions, return_positions


def build_product_day(ds) -> pd.DataFrame:
    """Revenue from core.metrics per active product-day (M-1); inactive product-days take core's result for an
    empty partition. Bounded memory: core sees only the columns it reads, every per-row lookup is done once as an
    integer array, and results go straight into fixed-size column arrays (no per-row Python objects)."""
    days = _window_days(ds)
    sales = ds.table("sales")[[c for c in CORE_SALES_COLUMNS if c in ds.table("sales").columns]]
    returns = ds.table("returns")[[c for c in CORE_RETURN_COLUMNS if c in ds.table("returns").columns]]
    products = ds.table("products").sort_values("product_id", kind="mergesort")
    product_ids = products["product_id"].astype(str).tolist()
    n_days, n_products = len(days), len(product_ids)
    sale_positions, return_positions = _product_partitions(ds)
    empty = _core(ds, sales.iloc[0:0], returns.iloc[0:0], days[0], {})
    columns = {k: np.full(n_days * n_products, empty[k], dtype="float64" if k in MONEY_COLUMNS else "int64")
               for k in PRODUCT_CORE}
    day_index = {np.datetime64(d.start, "D"): i for i, d in enumerate(days)}
    order_day = pd.to_datetime(sales["order_date"]).to_numpy().astype("datetime64[D]")
    return_day = pd.to_datetime(returns["return_date"]).to_numpy().astype("datetime64[D]")
    position_of_sale = pd.Series(np.arange(len(sales)), index=sales["sale_id"].to_numpy())
    position_of_sale = position_of_sale[~position_of_sale.index.duplicated()]
    sale_of_return = position_of_sale.reindex(returns["sale_id"].to_numpy()).fillna(-1).astype("int64").to_numpy()
    for p_index, product_id in enumerate(product_ids):
        s_pos = np.asarray(sale_positions.get(product_id, []), dtype="int64")
        r_pos = np.asarray(return_positions.get(product_id, []), dtype="int64")
        if not len(s_pos) and not len(r_pos):
            continue
        s_days, r_days = order_day[s_pos], return_day[r_pos]
        for day_value in np.unique(np.concatenate([s_days, r_days])):
            d_index = day_index.get(day_value)
            if d_index is None:
                continue
            r_keep = r_pos[r_days == day_value]
            reversed_positions = sale_of_return[r_keep]
            reversed_positions = reversed_positions[reversed_positions >= 0]
            s_keep = np.union1d(s_pos[s_days == day_value], np.intersect1d(reversed_positions, s_pos))
            core = _core(ds, sales.iloc[s_keep], returns.iloc[np.sort(r_keep)], days[d_index], {})
            slot = d_index * n_products + p_index
            for k in PRODUCT_CORE:
                columns[k][slot] = core[k]
    del order_day, return_day, position_of_sale, sale_of_return
    grid = pd.DataFrame({"date": np.repeat(np.array([d.start for d in days], dtype="datetime64[ns]"), n_products),
                         "product_id": product_ids * n_days})
    attributes = products.set_index(products["product_id"].astype(str))
    grid["category"] = grid["product_id"].map(attributes["category"])
    subcategory = grid["product_id"].map(attributes["subcategory"])
    grid["subcategory"] = subcategory.where(subcategory.notna(), "unknown")
    for k in PRODUCT_CORE:
        grid[k] = columns.pop(k)
    returned = returns_in_scope(ds, P.make_range(ds.window[0], ds.window[1], ds.window), {})
    returned = (returned.assign(date=pd.to_datetime(returned["return_date"]).dt.normalize())
                .groupby(["date", "product_id"])["quantity"].sum().rename("returned_units").reset_index())
    grid = grid.merge(returned, on=["date", "product_id"], how="left")
    grid["returned_units"] = grid["returned_units"].fillna(0).astype("int64")
    inventory = ds.table("inventory")[["snapshot_date", "product_id", *INVENTORY_FIELDS]]
    inventory = inventory.assign(date=pd.to_datetime(inventory["snapshot_date"]).dt.normalize())
    if inventory.duplicated(["date", "product_id"]).any():
        raise MartReconciliationError("the processed inventory has more than one row for a product-day")
    grid = grid.merge(inventory.drop(columns="snapshot_date"), on=["date", "product_id"], how="left")
    known = grid["closing_stock"].notna() & grid["reorder_point"].notna()
    below = pd.Series(pd.NA, index=grid.index, dtype="boolean")
    below[known] = (grid.loc[known, "closing_stock"] <= grid.loc[known, "reorder_point"]).to_numpy()
    grid["below_reorder"] = below
    return grid[list(SCHEMAS["product_day"])]


def build_marts(ds, progress=None) -> dict:
    """The three marts, conformed to their fixed schemas and sorted. Each is built, conformed and kept on its own;
    temporary data of one phase is released before the next."""
    progress = progress or (lambda message: None)
    out = {}
    counts = count_columns(ds)
    for name, build in (("business_day", lambda: build_business_day(ds, counts)),
                        ("category_day", lambda: build_category_day(ds, counts)),
                        ("product_day", lambda: build_product_day(ds))):
        started = time.perf_counter()
        out[name] = L.conform(build(), SCHEMAS[name])
        release_memory()
        progress(f"{name}: {len(out[name]):,} rows in {time.perf_counter() - started:.0f} s")
    return out


# ---------- reconciliation ----------

def _paisa(value) -> Decimal:
    return Decimal(repr(float(value))).quantize(PAISA, rounding=ROUND_HALF_UP)


def _compare(expected, parts, column: str, where: str) -> Decimal:
    """Exact for counts; for money, the paisa sum of the parts may differ from the total by core's rounding of
    each part (half a paisa each)."""
    if column in MONEY_COLUMNS:
        total, summed = _paisa(expected), sum((_paisa(v) for v in parts), Decimal(0))
        difference = abs(total - summed)
        if difference > Decimal("0.005") * max(len(parts), 1) + Decimal("0.005"):
            raise MartReconciliationError(f"{where}: {column} parts sum to {summed}, expected {total}")
        return difference
    summed = sum(int(v) for v in parts)
    if summed != int(expected):
        raise MartReconciliationError(f"{where}: {column} parts sum to {summed}, expected {int(expected)}")
    return Decimal(0)


def _sample_keys(frame: pd.DataFrame, size: int) -> list:
    keys = [(d.isoformat(), p) for d, p in zip(frame["date"].dt.date, frame["product_id"])]
    ranked = sorted(keys, key=lambda k: hashlib.sha256(f"{k[0]}|{k[1]}".encode()).hexdigest())
    return sorted(ranked[:size])


def verify_count_columns(ds, marts: dict, sample_size: int = COUNT_SAMPLE_SIZE) -> int:
    """The one-pass count columns against direct KPI calls: every business day, and a fixed sample of category-days
    (half chosen among category-days with returns or stockouts, half among all). Returns the number of checks."""
    checked = 0
    for row in marts["business_day"].itertuples(index=False):
        day = P.day(row.date.date(), ds.window)
        for column in COUNT_COLUMNS:
            expected = _value(ds, column, day)
            if int(getattr(row, column)) != int(expected):
                raise MartReconciliationError(f"business_day {day.label}: {column} is {getattr(row, column)}, "
                                              f"a direct KPI call gives {expected}")
            checked += 1
    category = marts["category_day"]
    keys = [(d.isoformat(), c) for d, c in zip(category["date"].dt.date, category["category"])]
    active = set(k for k, r, s in zip(keys, category["returned_units"], category["stockout_days"]) if r or s)
    ranked = sorted(keys, key=lambda k: hashlib.sha256(f"{k[0]}|{k[1]}".encode()).hexdigest())
    chosen = [k for k in ranked if k in active][:sample_size // 2]
    chosen += [k for k in ranked if k not in chosen][:sample_size - len(chosen)]
    indexed = category.set_index([category["date"].dt.date.map(lambda d: d.isoformat()), "category"])
    for day_text, cat in sorted(chosen):
        day = P.day(day_text, ds.window)
        for column in COUNT_COLUMNS:
            expected = _value(ds, column, day, {"category": cat})
            if int(indexed.loc[(day_text, cat), column]) != int(expected):
                raise MartReconciliationError(f"category_day {day_text} {cat}: {column} is "
                                              f"{indexed.loc[(day_text, cat), column]}, a direct KPI call gives "
                                              f"{expected}")
            checked += 1
    return checked


def reconcile(ds, marts: dict, sample_size: int = SAMPLE_SIZE) -> dict:
    count_checks = verify_count_columns(ds, marts)
    business = marts["business_day"].set_index(marts["business_day"]["date"].dt.date)
    category = marts["category_day"]
    product = marts["product_day"]
    worst = Decimal(0)
    for day, group in category.groupby(category["date"].dt.date):
        for column in ADDITIVE_CATEGORY:
            worst = max(worst, _compare(business.loc[day, column], group[column].tolist(), column,
                                        f"category_day vs business_day on {day}"))
    category_index = category.set_index([category["date"].dt.date, "category"])
    for (day, cat), group in product.groupby([product["date"].dt.date, "category"]):
        for column in ADDITIVE_PRODUCT:
            worst = max(worst, _compare(category_index.loc[(day, cat), column], group[column].tolist(), column,
                                        f"product_day vs category_day on {day} for {cat}"))
    keys = _sample_keys(product, sample_size)
    product_index = product.set_index([product["date"].dt.date.map(lambda d: d.isoformat()), "product_id"])
    for day_text, product_id in keys:
        period = P.day(day_text, ds.window)
        row = product_index.loc[(day_text, product_id)]
        direct = core_values(ds, period, {"product_id": product_id})       # what the core KPIs return
        direct["returned_units"] = _value(ds, "returned_units", period, {"product_id": product_id})
        for column in PRODUCT_CORE + ("returned_units",):
            expected = direct[column]
            got = row[column]
            same = (_paisa(expected) == _paisa(got)) if column in MONEY_COLUMNS else int(expected) == int(got)
            if not same:
                raise MartReconciliationError(f"product_day {day_text} {product_id}: {column} is {got}, "
                                              f"a direct KPI call gives {expected}")
    window = P.make_range(ds.window[0], ds.window[1], ds.window)
    for column in ("net_sales", "refunds", "net_realised_revenue", "units", "returned_units"):
        worst = max(worst, _compare(_value(ds, column, window), business[column].tolist(), column,
                                    "business_day window total"))
    return {"count_columns_equal_direct_kpi_calls": count_checks,
            "category_day_sums_equal_business_day": True, "product_day_sums_equal_category_day": True,
            "product_day_sample_equals_direct_kpi_calls": len(keys), "window_totals_equal_kpis": True,
            "largest_money_rounding_difference": float(worst)}


# ---------- writing ----------

def _environment(table_format) -> dict:
    out = {"pandas": pd.__version__, "table_format": table_format.suffix}
    if table_format.suffix == ".parquet":
        import pyarrow
        out["pyarrow"] = pyarrow.__version__
    return out


def write_marts(ds, marts: dict, folder: Path, reconciliation: dict) -> dict:
    table_format = ds.table_format
    files = {}
    for name in MART_NAMES:
        path = folder / f"{name}{table_format.suffix}"
        writer = L.TableWriter(path, table_format, SCHEMAS[name])
        writer.append(marts[name])
        writer.close()
        files[name] = {"file": path.name, "sha256": file_sha256(path), "rows": int(len(marts[name])),
                       "columns": dict(SCHEMAS[name])}
    manifest = {"report_type": "analytics_marts", "mart_version": MART_VERSION, "business_id": ds.business_id,
                "contract_version": ds.contract_version, "validation_gate": ds.gate,
                "window": {"start": ds.window[0].isoformat(), "end": ds.window[1].isoformat()},
                "data_fingerprint": ds.fingerprint, "files": files, "reconciliation": reconciliation,
                "environment": _environment(table_format)}
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                                   encoding="utf-8", newline="\n")
    return manifest


def build_and_publish(business_id: str, data_dir: Path = DATA_DIR, overwrite: bool = False,
                      table_format=None) -> dict:
    """Load (verified), build, reconcile, write to staging, re-verify the inputs, then publish."""
    data_dir = Path(data_dir)
    started = time.perf_counter()
    ds = load_dataset(business_id, data_dir, table_format)
    release_memory()
    _progress(f"data loaded and verified in {time.perf_counter() - started:.0f} s")
    with MartStagedOutputs(business_id, data_dir, overwrite=overwrite) as staged:
        marts = build_marts(ds, _progress)
        started = time.perf_counter()
        reconciliation = reconcile(ds, marts)
        _progress(f"reconciled in {time.perf_counter() - started:.0f} s")
        manifest = write_marts(ds, marts, staged.marts, reconciliation)
        del marts
        release_memory()
        verify_inputs_unchanged(ds, data_dir)
        staged.commit()
    return manifest


def limit_native_threads() -> None:
    """One thread for pyarrow's compute and I/O pools, when pyarrow is installed (the command line only)."""
    try:
        import pyarrow
    except ImportError:
        return
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)


# ---------- checking ----------

def check_marts(business_id: str, data_dir: Path = DATA_DIR, table_format=None) -> dict:
    """current / stale / missing, comparing the manifest with today's verified inputs and the files' SHA-256."""
    data_dir = Path(data_dir)
    folder = marts_dir(business_id, data_dir)
    manifest_path = folder / MANIFEST
    if not manifest_path.is_file():
        return {"status": "missing", "reasons": [f"no manifest at {manifest_path}"]}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ds = load_dataset(business_id, data_dir, table_format)
    reasons = []
    if manifest.get("mart_version") != MART_VERSION:
        reasons.append(f"mart version {manifest.get('mart_version')} differs from {MART_VERSION}")
    if (manifest.get("data_fingerprint") or {}).get("digest") != ds.fingerprint["digest"]:
        reasons.append("the inputs changed since the marts were built (fingerprint differs)")
    for name in MART_NAMES:
        entry = (manifest.get("files") or {}).get(name)
        if not entry:
            reasons.append(f"{name} is not in the manifest")
            continue
        path = folder / entry["file"]
        if not path.is_file():
            reasons.append(f"{path.name} is missing")
        elif file_sha256(path) != entry["sha256"]:
            reasons.append(f"{path.name} changed since it was built (SHA-256 differs)")
    return {"status": "stale" if reasons else "current", "reasons": reasons,
            "data_fingerprint": ds.fingerprint["digest"]}


# ---------- command line ----------

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m analytics.marts",
                                     description="Build or check the daily analytics marts.")
    parser.add_argument("--business", required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true", help="replace existing marts")
    mode.add_argument("--check", action="store_true", help="report whether the marts are current")
    return parser


def main(argv: list[str] | None = None, table_format=None) -> int:
    args = _parser().parse_args(argv)
    limit_native_threads()
    try:
        if args.check:
            report = check_marts(args.business, args.data_dir, table_format)
            print_json(report)
            return EXIT_OK if report["status"] == "current" else EXIT_REFUSED
        manifest = build_and_publish(args.business, args.data_dir, args.overwrite, table_format)
    except (AnalyticsInputError, MartReconciliationError, InterruptedRunFound, FileExistsError, UnsafeOutputPath,
            OutputReplaceError, ValueError) as error:
        print(f"Refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    print_json({"status": "published", "folder": str(marts_dir(args.business, args.data_dir)),
                "data_fingerprint": manifest["data_fingerprint"]["digest"],
                "files": {name: {k: entry[k] for k in ("file", "rows", "sha256")}
                          for name, entry in manifest["files"].items()},
                "reconciliation": manifest["reconciliation"]})
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
