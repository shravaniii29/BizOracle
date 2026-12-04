"""Fixtures for analytics tests.

Every dataset is written to pytest's temporary folders and loaded through the real analytics.data.load_dataset
(test format: PickleTableFormat), so tests use the same verified path as production; there is no unverified way
to build an AnalyticsDataset.

- write_dataset(...): hand-made processed / quarantine tables, a cleaning log and a matching validation summary.
- pipeline_data: one small generated dataset (seed 11, scale 0.1), detected, cleaned and validated once per
  session (test formats); parquet_pipeline_data: the same in Parquet (needs pyarrow). Analytics tests never read
  the answer key.
"""

import json
import shutil

import pandas as pd
import pytest

from pipeline.ingestion.raw_reader import SOURCE_ROW, file_sha256
from pipeline.quality import clean_log as L
from pipeline.quality.config import get_contract

B = "fashion_retail"
CONTRACT = get_contract(B)


def _processed_frame(name: str, rows: list) -> pd.DataFrame:
    table = CONTRACT.table(name)
    columns = L.processed_columns(table)
    frame = pd.DataFrame(rows)
    if len(frame):
        frame.insert(0, "business_id", B) if "business_id" not in frame else None
        if SOURCE_ROW not in frame:
            frame[SOURCE_ROW] = range(1, len(frame) + 1)
        for column, default in ((L.DQ_STATUS, L.CLEAN), (L.DQ_FLAGS, "")):
            if column not in frame:
                frame[column] = default
    return L.conform(frame, columns)


def _quarantine_frame(name: str, rows: list) -> pd.DataFrame:
    header = [spec.name for spec in CONTRACT.table(name).all_columns]
    frame = pd.DataFrame(rows)
    if len(frame):
        if "business_id" not in frame:
            frame["business_id"] = B
        frame[L.QUARANTINE_REASONS] = frame.get(L.QUARANTINE_REASONS, "test")
        frame[L.FINDING_IDS] = frame.get(L.FINDING_IDS, "F")
    return L.conform(frame, L.quarantine_columns(header))


def write_dataset(data_dir, processed: dict, quarantine: dict | None = None, log: list | None = None,
                  gate: str = "PASS_WITH_WARNINGS", contract_version: str = "1.2.0", business_id: str = B,
                  report_type: str = "validation"):
    """Write tables in the cleaning layout (pickle format) and a validation summary whose fingerprints match."""
    fmt = L.PickleTableFormat()
    quarantine = quarantine or {}
    processed_dir = data_dir / "processed" / B
    hashes = {}
    for name in CONTRACT.load_order:
        for kind, folder, frame in (("processed", processed_dir, _processed_frame(name, processed.get(name, []))),
                                    ("quarantine", processed_dir / "quarantine",
                                     _quarantine_frame(name, quarantine.get(name, [])))):
            columns = (L.processed_columns(CONTRACT.table(name)) if kind == "processed"
                       else L.quarantine_columns([s.name for s in CONTRACT.table(name).all_columns]))
            path = folder / f"{name}{fmt.suffix}"
            writer = L.TableWriter(path, fmt, columns)
            writer.append(frame)
            writer.close()
            hashes[f"{kind}/{name}"] = file_sha256(path)
    log_path = data_dir / "quality_reports" / B / "cleaning" / f"cleaning_log{fmt.suffix}"
    writer = L.TableWriter(log_path, fmt, L.LOG_COLUMNS)
    writer.append(pd.DataFrame(log or [], columns=list(L.LOG_COLUMNS)))
    writer.close()
    hashes["cleaning_log"] = file_sha256(log_path)
    summary = {"report_type": report_type, "business_id": business_id, "contract_version": contract_version,
               "gate": gate, "failed_by_severity": {"blocking": 0, "warning": 0}, "inputs_sha256": hashes}
    summary_path = data_dir / "quality_reports" / B / "validation" / "validation_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return data_dir


def product(pid, category, subcategory, cost=100.0, price=1000.0):
    return {"product_id": pid, "sku": f"FR-ABC-{pid[1:]}", "name": pid, "category": category,
            "subcategory": subcategory, "unit_cost": cost, "list_price": price}


def sale(sid, oid, date, pid, qty, price, discount=0.0, channel="store", payment="upi", customer="C000001"):
    return {"sale_id": sid, "order_id": oid, "order_date": date, "customer_id": customer, "product_id": pid,
            "quantity": qty, "unit_price": price, "discount_amount": discount,
            "net_amount": round(qty * price - discount, 2), "channel": channel, "payment_method": payment}


def ret(rid, sid, date, qty, refund, reason="size_issue"):
    return {"return_id": rid, "sale_id": sid, "return_date": date, "quantity": qty, "refund_amount": refund,
            "reason": reason}


def tiny_tables() -> dict:
    """Hand-worked data used across the analytics tests (see test_revenue.py for the expected figures).

    P0001 Dresses / Midi Dress, P0002 Tops / (empty subcategory), P0003 Dresses / Maxi Dress.
    S0000003 (February) is refunded in March: refunds follow the sale's attributes, timing stays the return date.
    """
    return {
        "products": [product("P0001", "Dresses", "Midi Dress"), product("P0002", "Tops", None),
                     product("P0003", "Dresses", "Maxi Dress")],
        "customers": [],
        "sales": [
            sale("S0000001", "O0000001", "2026-03-10", "P0001", 2, 1000.0, 200.0, "store", "upi"),
            sale("S0000002", "O0000001", "2026-03-10", "P0002", 1, 500.0, 0.0, "store", "upi"),
            sale("S0000003", "O0000002", "2026-02-20", "P0001", 1, 1000.0, 0.0, "online", "card"),
            sale("S0000004", "O0000003", "2026-03-15", "P0003", 3, 2000.0, 0.0, "online", None),
            sale("S0000005", "O0000004", "2026-05-05", "P0002", 1, 500.0, 50.0, "online", "cash"),
        ],
        "returns": [
            ret("R000001", "S0000003", "2026-03-02", 1, 1000.0, "defective"),    # February sale, March refund
            ret("R000002", "S0000001", "2026-05-02", 1, 900.0, "size_issue"),    # March sale, May refund
            ret("R000003", "S0000004", "2026-03-20", 1, 2000.0, "changed_mind"),
        ],
    }


def rich_tables() -> dict:
    """tiny_tables plus April sales and a return, a few days of inventory (with stockouts), marketing spend and
    expenses: small, but every additive KPI has non-zero values in March and April (CP 3.3 performance revision:
    used instead of the generated dataset where a test checks a rule, not realism)."""
    tables = tiny_tables()
    tables["sales"] += [
        sale("S0000006", "O0000005", "2026-04-03", "P0001", 1, 1000.0, 100.0, "online", "card"),
        sale("S0000007", "O0000006", "2026-04-08", "P0003", 2, 2000.0, 0.0, "store", "cash"),
        sale("S0000008", "O0000006", "2026-04-08", "P0002", 3, 500.0, 0.0, "store", "cash"),
    ]
    tables["returns"] += [ret("R000004", "S0000007", "2026-04-20", 1, 2000.0, "defective")]
    inventory = []
    for day, stock in (("2026-03-10", (8, 0, 5)), ("2026-03-20", (0, 2, 4)), ("2026-04-03", (6, 0, 0)),
                       ("2026-04-08", (5, 1, 0))):
        for pid, closing in zip(("P0001", "P0002", "P0003"), stock):
            inventory.append({"snapshot_date": day, "product_id": pid, "opening_stock": closing + 1,
                              "units_received": 0, "units_returned": 0, "units_sold": 1, "closing_stock": closing,
                              "reorder_point": 3, "is_stockout": closing == 0})
    tables["inventory"] = inventory
    tables["marketing"] = [
        {"spend_id": f"M{i:04d}", "spend_date": day, "channel": channel, "campaign": f"{channel}_spring",
         "spend": spend, "impressions": impressions, "clicks": clicks}
        for i, (day, channel, spend, impressions, clicks) in enumerate((
            ("2026-03-02", "email", 100.0, 1000, 10), ("2026-03-03", "paid_social", 300.0, 3000, 60),
            ("2026-04-02", "email", 150.0, 1200, 12), ("2026-04-05", "search_ads", 250.0, 2500, 40)), start=1)]
    tables["expenses"] = [
        {"expense_id": f"E{i:05d}", "expense_date": day, "category": category, "vendor": "Vendor", "amount": amount,
         "description": category}
        for i, (day, category, amount) in enumerate((
            ("2026-03-01", "rent", 30000.0), ("2026-03-15", "utilities", 2500.0), ("2026-04-01", "rent", 30000.0),
            ("2026-04-18", "software", 1200.0)), start=1)]
    return tables


@pytest.fixture
def tiny_dir(tmp_path):
    return write_dataset(tmp_path / "data", tiny_tables())


@pytest.fixture
def tiny(tiny_dir):
    from analytics.data import load_dataset
    return load_dataset(B, tiny_dir, L.PickleTableFormat())


@pytest.fixture(scope="session")
def pipeline_data(tmp_path_factory):
    """Generated (seed 11, scale 0.1), detected, cleaned and validated once per session (test formats)."""
    from pipeline.generate.run import generate
    from pipeline.quality.clean import clean_business
    from pipeline.quality.detect import detect_business
    from pipeline.quality.findings import PickleFormat
    from pipeline.quality.validate import validate_business

    root = tmp_path_factory.mktemp("analytics_data")
    generate(B, seed=11, scale=0.1, data_dir=root / "generated", write_samples=False, counterfactual=False)
    data_dir = root / "data"
    (data_dir / "raw").mkdir(parents=True)
    shutil.move(str(root / "generated" / "raw" / B), str(data_dir / "raw" / B))
    detect_business(B, data_dir, part_format=PickleFormat())
    clean_business(B, data_dir, findings_format=PickleFormat(), table_format=L.PickleTableFormat())
    validate_business(B, data_dir, table_format=L.PickleTableFormat())
    return data_dir


PARQUET_PREPARATION = """
import shutil, sys
from pathlib import Path
from pipeline.generate.run import generate
from pipeline.quality.clean import main as clean
from pipeline.quality.detect import main as detect
from pipeline.quality.validate import main as validate
root = Path(sys.argv[1])
generate("fashion_retail", seed=11, scale=0.1, data_dir=root / "generated", write_samples=False, counterfactual=False)
(root / "data" / "raw").mkdir(parents=True)
shutil.move(str(root / "generated" / "raw" / "fashion_retail"), str(root / "data" / "raw" / "fashion_retail"))
d = str(root / "data")
assert detect(["--business", "fashion_retail", "--data-dir", d]) == 0
assert clean(["--business", "fashion_retail", "--data-dir", d]) == 0
assert validate(["--business", "fashion_retail", "--data-dir", d]) == 0
"""


@pytest.fixture(scope="session")
def parquet_pipeline_data(tmp_path_factory):
    """The same small dataset in Parquet, produced by the Stage 2 command lines in a separate process, so this
    process does not hold the pipeline's memory (needs pyarrow)."""
    import subprocess
    import sys

    from core.paths import PROJECT_ROOT

    pytest.importorskip("pyarrow")
    root = tmp_path_factory.mktemp("analytics_parquet")
    out = subprocess.run([sys.executable, "-c", PARQUET_PREPARATION, str(root)], cwd=PROJECT_ROOT,
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-2000:]
    return root / "data"


@pytest.fixture(scope="session")
def pipeline_ds(pipeline_data):
    from analytics.data import load_dataset
    return load_dataset(B, pipeline_data, L.PickleTableFormat())
