"""Day-by-day simulation of a retail business.

Produces *clean*, internally consistent tables. Data quality issues are added
later by inject_issues.py, so the clean version is always available for
measuring the true effect of the planted business problems.

How one simulated day works:
1. Marketing spend produces impressions and clicks.
2. Expected demand = store traffic + online traffic (+ clicks), adjusted by
   weekday, month, random noise and any active anomaly.
3. Each product's demanded sales lines are drawn from a Poisson distribution.
4. Lines are sold only while stock lasts; the rest are lost sales.
5. Sold lines are grouped into orders, assigned to customers, priced and
   discounted. Some are scheduled to be returned on a later day.
6. Low stock triggers a replenishment order that arrives after a lead time.
Expenses are derived afterwards from the simulated activity.
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from core.businesses import BusinessInfo
from pipeline.generate.anomalies import AnomalyEffects
from pipeline.generate.specs import GeneratorConfig

# Independent random streams, so that changing one part of the simulation
# (for example switching anomalies off) does not reshuffle unrelated parts.
STREAMS = ("catalogue", "customers", "marketing", "demand", "orders", "returns", "inventory", "expenses")


@dataclass
class SimulationResult:
    tables: dict[str, pd.DataFrame]
    lost_lines: pd.DataFrame                     # date, product_id, lost_lines: demand that found no stock.
                                                 # Diagnostics only, never written to raw files.
    delayed_product_ids: dict[str, list[str]]


def _make_rngs(seed: int) -> dict[str, np.random.Generator]:
    children = np.random.SeedSequence(seed).spawn(len(STREAMS))
    return {name: np.random.default_rng(child) for name, child in zip(STREAMS, children)}


def _weighted_choice(rng: np.random.Generator, weights: dict, size: int) -> np.ndarray:
    keys = list(weights)
    probabilities = np.array(list(weights.values()), dtype=float)
    return rng.choice(keys, size=size, p=probabilities / probabilities.sum())


def _round_price(values: np.ndarray) -> np.ndarray:
    """Retail-style prices ending in 99 (1299, 1499, ...)."""
    return np.maximum(np.round(np.asarray(values, dtype=float) / 100) * 100 - 1, 99.0)


def _iso(day_numbers: np.ndarray, start: date) -> np.ndarray:
    return (np.datetime64(start, "D") + day_numbers.astype("timedelta64[D]")).astype(str)


def build_products(config: GeneratorConfig, rng: np.random.Generator):
    rows, popularity, return_rates = [], [], []
    number = 0
    for category in config.categories:
        n = category.n_products
        weights = rng.lognormal(0.0, 0.8, n)
        popularity.extend(weights / weights.sum() * category.demand_share)
        prices = _round_price(rng.uniform(*category.price_range, n))
        cost_ratios = rng.uniform(*category.cost_ratio, n)
        subcategories = rng.choice(category.subcategories, n)
        adjectives = rng.choice(config.product_adjectives, n)
        colours = rng.choice(config.product_colours, n)
        for i in range(n):
            number += 1
            rows.append({
                "product_id": f"P{number:04d}",
                "sku": f"{config.sku_prefix}-{category.name[:3].upper()}-{number:04d}",
                "name": f"{adjectives[i]} {subcategories[i]} - {colours[i]}",
                "category": category.name,
                "subcategory": str(subcategories[i]),
                "unit_cost": round(float(prices[i] * cost_ratios[i]), 2),
                "list_price": float(prices[i]),
            })
            return_rates.append(category.return_rate)
    popularity = np.array(popularity)
    return pd.DataFrame(rows), popularity / popularity.sum(), np.array(return_rates)


def build_customers(config: GeneratorConfig, business: BusinessInfo, rng: np.random.Generator, scale: float):
    n_existing = max(50, round(config.n_existing_customers * scale))
    n_new = max(20, round(config.n_new_customers * scale))
    n_days = (business.end_date - business.start_date).days + 1
    history_days = (business.start_date - config.existing_customer_signup_start).days

    # Signup day numbers relative to the first day of data (negative = before it).
    signup = np.sort(np.concatenate([
        -rng.integers(1, history_days + 1, n_existing),
        rng.integers(0, n_days, n_new),
    ]))
    n = len(signup)
    customers = pd.DataFrame({
        "customer_id": [f"C{i:06d}" for i in range(1, n + 1)],
        "signup_date": _iso(signup, business.start_date),
        "city": _weighted_choice(rng, config.cities, n),
        "age_band": _weighted_choice(rng, config.age_bands, n),
        "loyalty_tier": _weighted_choice(rng, config.loyalty_tiers, n),
        "acquisition_channel": _weighted_choice(rng, config.acquisition_channels, n),
    })
    activity = rng.lognormal(0.0, 1.0, n)
    return customers, signup, activity


def _order_sizes(rng: np.random.Generator, n_lines: int, p: float, max_lines: int) -> np.ndarray:
    sizes = np.minimum(rng.geometric(p, size=n_lines), max_lines)
    totals = np.cumsum(sizes)
    cut = int(np.searchsorted(totals, n_lines))
    sizes = sizes[: cut + 1].copy()
    sizes[-1] -= totals[cut] - n_lines
    return sizes


def simulate(config: GeneratorConfig, business: BusinessInfo, seed: int,
             scale: float = 1.0, apply_anomalies: bool = True) -> SimulationResult:
    if scale <= 0:
        raise ValueError("scale must be positive")
    rngs = _make_rngs(seed)
    start = business.start_date
    n_days = (business.end_date - start).days + 1
    days = [start + timedelta(days=i) for i in range(n_days)]

    products, popularity, return_rates = build_products(config, rngs["catalogue"])
    customers, signup_day, activity = build_customers(config, business, rngs["customers"], scale)
    n_products = len(products)
    list_price = products["list_price"].to_numpy()
    categories = products["category"].to_numpy()
    effects = AnomalyEffects(config.anomalies if apply_anomalies else (), categories, popularity)

    weekday = np.array(config.weekday_multipliers, dtype=float)
    weekday /= weekday.mean()
    qty_values = np.array(list(config.quantity_probabilities), dtype=np.int64)
    qty_p = np.array(list(config.quantity_probabilities.values()), dtype=float)
    qty_p /= qty_p.sum()
    reason_keys = list(config.return_reasons)
    reason_p = np.array(list(config.return_reasons.values()), dtype=float)
    reason_p /= reason_p.sum()
    store_reason_p = reason_p * np.array([r not in config.online_only_return_reasons for r in reason_keys])
    store_reason_p /= store_reason_p.sum()
    restockable_reason = np.array([r not in config.non_restockable_reasons for r in reason_keys])

    # Inventory policy based on expected demand at normal conditions.
    expected_clicks = sum(ch.daily_spend * scale / ch.cpm * 1000 * ch.ctr for ch in config.marketing_channels)
    expected_lines = ((config.base_store_lines_per_day + config.base_online_lines_per_day) * scale
                      + expected_clicks * config.online_lines_per_click)
    expected_units = expected_lines * popularity * float(qty_values @ qty_p)
    reorder_point = np.maximum(np.ceil(expected_units * config.reorder_point_days), 1).astype(np.int64)
    reorder_qty = np.maximum(np.ceil(expected_units * config.reorder_quantity_days), 2).astype(np.int64)
    stock = (np.ceil(expected_units * rngs["inventory"].uniform(*config.initial_stock_days, n_products))
             .astype(np.int64) + 1)

    arrivals: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(n_products, dtype=np.int64))
    restocked_returns: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(n_products, dtype=np.int64))
    on_order = np.zeros(n_products, dtype=bool)

    sales_parts, return_parts, inventory_parts, marketing_rows, lost_parts = [], [], [], [], []
    online_units_by_day = np.zeros(n_days)
    orders_by_day = np.zeros(n_days)
    next_sale, next_order = 1, 1

    for di, day in enumerate(days):
        # 1. Marketing
        clicks_today = 0
        for channel in config.marketing_channels:
            rng = rngs["marketing"]
            spend = channel.daily_spend * scale * rng.lognormal(0.0, 0.12) * effects.spend_multiplier(channel.name, day)
            impressions = int(round(spend / channel.cpm * 1000 * rng.lognormal(0.0, 0.05)))
            ctr = min(channel.ctr * effects.ctr_multiplier(channel.name, day), 1.0)
            clicks = int(rng.binomial(impressions, ctr))
            theme = channel.campaign_themes[(day.month - 1) % len(channel.campaign_themes)]
            marketing_rows.append((day.isoformat(), channel.name,
                                   f"{channel.name}_{day.strftime('%b').lower()}_{theme}",
                                   round(spend, 2), impressions, clicks))
            clicks_today += clicks

        # 2-3. Demand
        rng = rngs["demand"]
        seasonal = (weekday[day.weekday()] * config.month_multipliers.get(day.month, 1.0)
                    * rng.lognormal(0.0, config.daily_noise_sd))
        store_expected = config.base_store_lines_per_day * scale * seasonal
        online_expected = (config.base_online_lines_per_day * scale * seasonal
                           + clicks_today * config.online_lines_per_click)
        total_expected = store_expected + online_expected
        demanded = rng.poisson(total_expected * popularity * effects.demand_multipliers(day))

        # 4. Inventory and fulfilment
        opening = stock.copy()
        received = arrivals.pop(di, np.zeros(n_products, dtype=np.int64))
        returned = restocked_returns.pop(di, np.zeros(n_products, dtype=np.int64))
        on_order[received > 0] = False
        available = opening + received + returned
        sold = np.zeros(n_products, dtype=np.int64)
        lost = np.zeros(n_products, dtype=np.int64)
        line_product, line_qty = [], []
        for p in np.flatnonzero(demanded):
            quantities = rng.choice(qty_values, size=demanded[p], p=qty_p)
            cumulative = np.cumsum(quantities)
            fulfilled = int(np.searchsorted(cumulative, available[p], side="right"))
            if fulfilled:
                line_product.append(np.full(fulfilled, p))
                line_qty.append(quantities[:fulfilled])
                sold[p] = cumulative[fulfilled - 1]
            lost[p] = demanded[p] - fulfilled
        stock = available - sold
        inventory_parts.append((np.full(n_products, di), opening, received, returned, sold, stock.copy()))
        if lost.any():
            lost_idx = np.flatnonzero(lost)
            lost_parts.append((np.full(len(lost_idx), di), lost_idx, lost[lost_idx]))

        # 6. Replenishment
        rng = rngs["inventory"]
        for p in np.flatnonzero((stock <= reorder_point) & ~on_order):
            lead = int(rng.integers(config.lead_time_days[0], config.lead_time_days[1] + 1))
            lead += effects.extra_lead_days(int(p), day, rng)
            if di + lead < n_days:
                arrivals[di + lead][p] += reorder_qty[p]
            on_order[p] = True

        if not line_product:
            continue

        # 5. Orders, prices, discounts
        rng = rngs["orders"]
        lp = np.concatenate(line_product)
        lq = np.concatenate(line_qty)
        n_lines = len(lp)
        shuffle = rng.permutation(n_lines)
        lp, lq = lp[shuffle], lq[shuffle]
        is_online = rng.random(n_lines) < online_expected / total_expected

        eligible = np.flatnonzero(signup_day <= di)
        weights = activity[eligible] / activity[eligible].sum()
        order_parts = []
        for channel_name, mask in (("store", ~is_online), ("online", is_online)):
            idx = np.flatnonzero(mask)
            if len(idx) == 0:
                continue
            sizes = _order_sizes(rng, len(idx), config.order_size_p, config.max_lines_per_order)
            n_orders = len(sizes)
            customer = rng.choice(eligible, size=n_orders, p=weights)
            payment = _weighted_choice(rng, config.payment_methods[channel_name], n_orders)
            local_order = np.repeat(np.arange(n_orders), sizes)
            order_parts.append((idx, channel_name, local_order, customer[local_order], payment[local_order], n_orders))

        total_orders = sum(part[5] for part in order_parts)
        numbering = rng.permutation(total_orders) + next_order
        order_no = np.empty(n_lines, dtype=np.int64)
        customer_idx = np.empty(n_lines, dtype=np.int64)
        payment_col = np.empty(n_lines, dtype=object)
        channel_col = np.empty(n_lines, dtype=object)
        offset = 0
        for idx, channel_name, local_order, cust, pay, n_orders in order_parts:
            order_no[idx] = numbering[offset + local_order]
            customer_idx[idx] = cust
            payment_col[idx] = pay
            channel_col[idx] = channel_name
            offset += n_orders
        next_order += total_orders
        orders_by_day[di] = total_orders
        online_units_by_day[di] = lq[is_online].sum()

        by_order = np.argsort(order_no, kind="stable")
        lp, lq = lp[by_order], lq[by_order]
        order_no, customer_idx = order_no[by_order], customer_idx[by_order]
        payment_col, channel_col = payment_col[by_order], channel_col[by_order]

        multipliers = effects.price_multipliers(day)
        current_price = np.where(multipliers != 1.0, _round_price(list_price * multipliers), list_price)
        unit_price = current_price[lp]
        gross = unit_price * lq
        discounted = rng.random(n_lines) < config.discount_probability.get(day.month, 0.0)
        rate = rng.choice(np.array(config.discount_rates), size=n_lines)
        discount = np.round(gross * rate * discounted, 2)
        net = np.round(gross - discount, 2)
        sale_no = np.arange(next_sale, next_sale + n_lines)
        next_sale += n_lines
        sales_parts.append((sale_no, order_no, np.full(n_lines, di), customer_idx, lp, lq,
                            unit_price, discount, net, channel_col, payment_col))

        # Returns scheduled for later days
        rng = rngs["returns"]
        will_return = rng.random(n_lines) < return_rates[lp]
        r = np.flatnonzero(will_return)
        if len(r):
            lag = rng.integers(config.return_lag_days[0], config.return_lag_days[1] + 1, len(r))
            return_qty = lq[r].copy()
            partial = (rng.random(len(r)) < config.partial_return_probability) & (return_qty > 1)
            if partial.any():
                return_qty[partial] = rng.integers(1, return_qty[partial])
            from_store = channel_col[r] == "store"
            reason_idx = np.empty(len(r), dtype=np.int64)
            reason_idx[~from_store] = rng.choice(len(reason_keys), size=int((~from_store).sum()), p=reason_p)
            reason_idx[from_store] = rng.choice(len(reason_keys), size=int(from_store.sum()), p=store_reason_p)
            refund = np.round(net[r] * return_qty / lq[r], 2)
            in_range = di + lag < n_days
            r, lag, return_qty, reason_idx, refund = (a[in_range] for a in (r, lag, return_qty, reason_idx, refund))
            for k in range(len(r)):
                if restockable_reason[reason_idx[k]]:
                    restocked_returns[di + int(lag[k])][lp[r[k]]] += return_qty[k]
            return_parts.append((sale_no[r], di + lag, return_qty, reason_idx, refund))

    product_ids = products["product_id"].to_numpy()
    customer_ids = customers["customer_id"].to_numpy()

    columns = list(zip(*sales_parts))
    sales = pd.DataFrame({
        "sale_id": [f"S{n:07d}" for n in np.concatenate(columns[0])],
        "order_id": [f"O{n:07d}" for n in np.concatenate(columns[1])],
        "order_date": _iso(np.concatenate(columns[2]), start),
        "customer_id": customer_ids[np.concatenate(columns[3])],
        "product_id": product_ids[np.concatenate(columns[4])],
        "quantity": np.concatenate(columns[5]).astype(np.int64),
        "unit_price": np.concatenate(columns[6]),
        "discount_amount": np.concatenate(columns[7]),
        "net_amount": np.concatenate(columns[8]),
        "channel": np.concatenate(columns[9]).astype(str),
        "payment_method": np.concatenate(columns[10]).astype(str),
    })

    columns = list(zip(*return_parts))
    returns = pd.DataFrame({
        "sale_no": np.concatenate(columns[0]),
        "return_day": np.concatenate(columns[1]),
        "quantity": np.concatenate(columns[2]).astype(np.int64),
        "refund_amount": np.concatenate(columns[4]),
        "reason": np.array(reason_keys)[np.concatenate(columns[3])],
    }).sort_values(["return_day", "sale_no"], kind="stable").reset_index(drop=True)
    returns.insert(0, "return_id", [f"R{i:06d}" for i in range(1, len(returns) + 1)])
    returns.insert(1, "sale_id", [f"S{n:07d}" for n in returns.pop("sale_no")])
    returns.insert(2, "return_date", _iso(returns.pop("return_day").to_numpy(), start))

    columns = [np.concatenate(c) for c in zip(*inventory_parts)]
    inventory = pd.DataFrame({
        "snapshot_date": _iso(columns[0], start),
        "product_id": np.tile(product_ids, n_days),
        "opening_stock": columns[1],
        "units_received": columns[2],
        "units_returned": columns[3],
        "units_sold": columns[4],
        "closing_stock": columns[5],
        "reorder_point": np.tile(reorder_point, n_days),
    })
    inventory["is_stockout"] = inventory["closing_stock"] == 0

    marketing = pd.DataFrame(marketing_rows, columns=["spend_date", "channel", "campaign",
                                                       "spend", "impressions", "clicks"])
    marketing.insert(0, "spend_id", [f"M{i:05d}" for i in range(1, len(marketing) + 1)])

    expenses = _build_expenses(config, business, rngs["expenses"], scale, days,
                               online_units_by_day, orders_by_day)

    if lost_parts:
        columns = [np.concatenate(c) for c in zip(*lost_parts)]
        lost_lines = pd.DataFrame({"date": _iso(columns[0], start),
                                   "product_id": product_ids[columns[1]],
                                   "lost_lines": columns[2]})
    else:
        lost_lines = pd.DataFrame(columns=["date", "product_id", "lost_lines"])

    tables = {
        "products": products,
        "customers": customers,
        "sales": sales,
        "returns": returns,
        "inventory": inventory,
        "expenses": expenses,
        "marketing": marketing,
    }
    # Every dataset carries business_id so several businesses can share one schema.
    for df in tables.values():
        df.insert(0, "business_id", business.business_id)

    delayed = {aid: product_ids[idx].tolist() for aid, idx in effects.delayed_products.items()}
    return SimulationResult(tables=tables, lost_lines=lost_lines, delayed_product_ids=delayed)


def _build_expenses(config, business, rng, scale, days, online_units_by_day, orders_by_day) -> pd.DataFrame:
    rows = []
    months = sorted({(d.year, d.month) for d in days})
    for year, month in months:
        month_days = [d for d in days if (d.year, d.month) == (year, month)]
        for spec in config.fixed_expenses:
            day = month_days[-1] if spec.day_of_month == -1 else month_days[min(spec.day_of_month, len(month_days)) - 1]
            amount = (spec.monthly_amount * scale * spec.month_multipliers.get(month, 1.0)
                      * (1 + rng.uniform(-spec.variation, spec.variation)))
            rows.append((day.isoformat(), spec.category, spec.vendor, round(amount, 2), spec.description))
        vendors = list(config.misc_expense_vendors)
        for _ in range(int(rng.integers(config.misc_expenses_per_month[0], config.misc_expenses_per_month[1] + 1))):
            day = month_days[int(rng.integers(0, len(month_days)))]
            vendor = vendors[int(rng.integers(0, len(vendors)))]
            amount = rng.uniform(*config.misc_expense_amount) * scale
            rows.append((day.isoformat(), "other", vendor, round(amount, 2), config.misc_expense_vendors[vendor]))

    # Variable costs, billed each day for the previous day's activity.
    for di, day in enumerate(days):
        if di == 0:
            continue
        units, orders = online_units_by_day[di - 1], orders_by_day[di - 1]
        if units:
            rows.append((day.isoformat(), "logistics", "BlueDart Logistics",
                         round(units * config.logistics_cost_per_online_unit * rng.lognormal(0, 0.05), 2),
                         "Online order shipping"))
        if orders:
            rows.append((day.isoformat(), "packaging", "PackRight Supplies",
                         round(orders * config.packaging_cost_per_order * rng.lognormal(0, 0.05), 2),
                         "Bags and packaging"))

    expenses = pd.DataFrame(rows, columns=["expense_date", "category", "vendor", "amount", "description"])
    expenses = expenses.sort_values(["expense_date", "category", "vendor"], kind="stable").reset_index(drop=True)
    expenses.insert(0, "expense_id", [f"E{i:05d}" for i in range(1, len(expenses) + 1)])
    return expenses
