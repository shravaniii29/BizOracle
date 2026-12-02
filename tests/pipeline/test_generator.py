"""Generator output: files, volumes, reproducibility, distributions and anomalies."""

import pandas as pd
import pytest

from pipeline.generate.run import generate

EXPECTED_COLUMNS = {
    "products": ["business_id", "product_id", "sku", "name", "category", "subcategory", "unit_cost",
                 "list_price"],
    "customers": ["business_id", "customer_id", "signup_date", "city", "age_band", "loyalty_tier",
                  "acquisition_channel"],
    "sales": ["business_id", "sale_id", "order_id", "order_date", "customer_id", "product_id", "quantity",
              "unit_price", "discount_amount", "net_amount", "channel", "payment_method"],
    "returns": ["business_id", "return_id", "sale_id", "return_date", "quantity", "refund_amount", "reason"],
    "inventory": ["business_id", "snapshot_date", "product_id", "opening_stock", "units_received",
                  "units_returned", "units_sold", "closing_stock", "reorder_point", "is_stockout"],
    "expenses": ["business_id", "expense_id", "expense_date", "category", "vendor", "amount", "description"],
    "marketing": ["business_id", "spend_id", "spend_date", "channel", "campaign", "spend", "impressions",
                  "clicks"],
}


def _with_category(clean):
    sales = clean["sales"].merge(clean["products"][["business_id", "product_id", "category"]],
                                 on=["business_id", "product_id"])
    sales["date"] = pd.to_datetime(sales["order_date"])
    return sales


# ---------- Files and volumes ----------

def test_all_tables_written_with_expected_columns(raw):
    assert set(raw) == set(EXPECTED_COLUMNS)
    for name, columns in EXPECTED_COLUMNS.items():
        assert list(raw[name].columns) == columns, name


def test_row_counts_match_scale(clean, truth, config):
    scale = truth["scale"]
    assert len(clean["products"]) == sum(c.n_products for c in config.categories)
    expected_customers = round(config.n_existing_customers * scale) + round(config.n_new_customers * scale)
    assert len(clean["customers"]) == expected_customers
    assert len(clean["inventory"]) == len(clean["products"]) * 181
    assert len(clean["marketing"]) == len(config.marketing_channels) * 181
    # About 155,000 sales lines at scale 1.0
    assert 0.75 * 155_000 * scale < len(clean["sales"]) < 1.25 * 155_000 * scale
    assert 0.04 < len(clean["returns"]) / len(clean["sales"]) < 0.15


def test_samples_are_small_excerpts(generated):
    assert set(generated.sample_files) == set(EXPECTED_COLUMNS)
    for path in generated.sample_files.values():
        assert len(pd.read_csv(path, dtype=str)) <= 200


# ---------- Reproducibility and safety ----------

def test_same_seed_gives_identical_files(generated, truth, tmp_path):
    again = generate("fashion_retail", seed=truth["seed"], scale=truth["scale"], data_dir=tmp_path)
    assert again.ground_truth == truth  # includes the SHA-256 of every raw file


def test_different_seed_gives_different_data(truth, tmp_path):
    other = generate("fashion_retail", seed=truth["seed"] + 1, scale=truth["scale"], data_dir=tmp_path,
                     write_samples=False, counterfactual=False)
    assert other.ground_truth["raw_files"]["sales.csv"]["sha256"] != truth["raw_files"]["sales.csv"]["sha256"]


def test_existing_raw_data_is_not_overwritten_by_default(tmp_path):
    first = generate("fashion_retail", seed=1, scale=0.05, data_dir=tmp_path,
                     write_samples=False, counterfactual=False)
    before = first.raw_files["sales"].read_bytes()
    with pytest.raises(FileExistsError):
        generate("fashion_retail", seed=2, scale=0.05, data_dir=tmp_path,
                 write_samples=False, counterfactual=False)
    assert first.raw_files["sales"].read_bytes() == before
    generate("fashion_retail", seed=2, scale=0.05, data_dir=tmp_path,
             write_samples=False, counterfactual=False, overwrite=True)
    assert first.raw_files["sales"].read_bytes() != before


def test_invalid_scale_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        generate("fashion_retail", scale=0, data_dir=tmp_path)


# ---------- Realistic distributions (clean data) ----------

def test_weekends_are_busier_than_weekdays(clean):
    sales = _with_category(clean)
    lines_per_day = sales.groupby("date").size()
    weekend = lines_per_day[lines_per_day.index.dayofweek >= 5].mean()
    weekday = lines_per_day[lines_per_day.index.dayofweek < 5].mean()
    assert weekend > 1.15 * weekday


def test_channel_quantity_and_discount_mix(clean):
    sales = _with_category(clean)
    online_share = (sales["channel"] == "online").mean()
    assert 0.30 < online_share < 0.55
    assert 0.75 < (sales["quantity"] == 1).mean() < 0.85
    discounted = sales["discount_amount"] > 0
    assert discounted[sales["date"].dt.month == 1].mean() > discounted[sales["date"].dt.month == 2].mean() + 0.15


def test_category_mix_follows_config_before_anomalies(clean, config):
    sales = _with_category(clean)
    before = sales[sales["date"] < "2026-04-01"]
    shares = before.groupby("category").size() / len(before)
    total = sum(c.demand_share for c in config.categories)
    for category in config.categories:
        assert abs(shares[category.name] - category.demand_share / total) < 0.05, category.name


# ---------- Planted business problems (measured, not forced) ----------

def test_a1_dresses_price_rises_and_units_fall(anomalies):
    measured = anomalies["A1"]["measured"]
    ratio = measured["comparison"]["avg_unit_price"] / measured["baseline"]["avg_unit_price"]
    assert 1.08 < ratio < 1.22
    assert measured["units_change_pct"] < -15
    assert measured["net_realised_revenue_impact_vs_counterfactual"] < 0


def test_unaffected_category_stays_stable(clean, truth):
    sales = _with_category(clean)
    periods = truth["measurement_periods"]
    tops = sales[sales["category"] == "Tops"]
    base = tops[tops["date"].between(*periods["baseline"])]["quantity"].sum()
    comp = tops[tops["date"].between(*periods["comparison"])]["quantity"].sum()
    assert abs(comp / base - 1) < 0.15


def test_a2_denim_stockouts_appear_after_delay(anomalies):
    measured = anomalies["A2"]["measured"]
    base, comp = measured["baseline"], measured["comparison"]
    assert comp["delayed_products_stockout_day_share"] > base["delayed_products_stockout_day_share"] + 0.10
    assert comp["delayed_products_lost_sales_lines"] > base["delayed_products_lost_sales_lines"]
    assert measured["net_realised_revenue_impact_vs_counterfactual"] < 0


def test_a3_paid_social_spend_rises_but_clicks_do_not(anomalies):
    measured = anomalies["A3"]["measured"]
    assert 30 < measured["spend_change_pct"] < 60
    assert abs(measured["clicks_change_pct"]) < 15
    assert measured["cost_per_click_comparison"] > 1.25 * measured["cost_per_click_baseline"]
    assert anomalies["A3"]["causal_role"] == "profit_driver_not_revenue_driver"


# ---------- Full size (run with: pytest -m slow) ----------

@pytest.mark.slow
def test_full_scale_is_about_20_mb(tmp_path):
    result = generate("fashion_retail", data_dir=tmp_path, write_samples=False, counterfactual=False)
    total_mb = sum(info["bytes"] for info in result.ground_truth["raw_files"].values()) / 1e6
    assert 15 < total_mb < 25
