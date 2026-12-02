"""Planted business problems.

Each anomaly changes the *inputs* of the simulation (a price, a supplier lead
time, a marketing budget). The effects on sales, inventory and costs then
emerge from the simulation itself, so they are consistent across all tables
and are measured afterwards rather than forced to a target number.
"""

from dataclasses import dataclass
from datetime import date

import numpy as np


@dataclass(frozen=True)
class PriceIncrease:
    """Raise list prices of a category; demand reacts through price elasticity."""

    anomaly_id: str
    title: str
    category: str
    start: date
    price_multiplier: float
    price_elasticity: float           # negative: higher price -> fewer units

    type: str = "price_increase"


@dataclass(frozen=True)
class RestockDelay:
    """Supplier delays: replenishment orders for the category's best sellers arrive late."""

    anomaly_id: str
    title: str
    category: str
    top_n_products: int               # most popular products in the category
    start: date                       # reorders placed from this date are delayed
    end: date
    extra_lead_days: tuple[int, int]

    type: str = "inventory_shortage"


@dataclass(frozen=True)
class MarketingInefficiency:
    """Spend more on a channel while its click-through rate falls."""

    anomaly_id: str
    title: str
    channel: str
    start: date
    spend_multiplier: float
    ctr_multiplier: float

    type: str = "marketing_inefficiency"


class AnomalyEffects:
    """Answers "how does the plan change on this day?" for the engine.

    With ``anomalies=()`` every multiplier is neutral, which is how the
    counterfactual (no-problems) simulation is produced.
    """

    def __init__(self, anomalies, product_categories: np.ndarray, product_popularity: np.ndarray):
        self.anomalies = tuple(anomalies)
        self._categories = product_categories
        self.delayed_products: dict[str, np.ndarray] = {}

        for anomaly in self.anomalies:
            if isinstance(anomaly, RestockDelay):
                in_category = np.flatnonzero(product_categories == anomaly.category)
                ranked = in_category[np.argsort(-product_popularity[in_category], kind="stable")]
                self.delayed_products[anomaly.anomaly_id] = ranked[: anomaly.top_n_products]

    def price_multipliers(self, day: date) -> np.ndarray:
        multipliers = np.ones(len(self._categories))
        for anomaly in self.anomalies:
            if isinstance(anomaly, PriceIncrease) and day >= anomaly.start:
                multipliers[self._categories == anomaly.category] *= anomaly.price_multiplier
        return multipliers

    def demand_multipliers(self, day: date) -> np.ndarray:
        multipliers = np.ones(len(self._categories))
        for anomaly in self.anomalies:
            if isinstance(anomaly, PriceIncrease) and day >= anomaly.start:
                effect = anomaly.price_multiplier ** anomaly.price_elasticity
                multipliers[self._categories == anomaly.category] *= effect
        return multipliers

    def extra_lead_days(self, product_index: int, day: date, rng: np.random.Generator) -> int:
        extra = 0
        for anomaly in self.anomalies:
            if (
                isinstance(anomaly, RestockDelay)
                and anomaly.start <= day <= anomaly.end
                and product_index in self.delayed_products[anomaly.anomaly_id]
            ):
                low, high = anomaly.extra_lead_days
                extra += int(rng.integers(low, high + 1))
        return extra

    def spend_multiplier(self, channel: str, day: date) -> float:
        result = 1.0
        for anomaly in self.anomalies:
            if isinstance(anomaly, MarketingInefficiency) and anomaly.channel == channel and day >= anomaly.start:
                result *= anomaly.spend_multiplier
        return result

    def ctr_multiplier(self, channel: str, day: date) -> float:
        result = 1.0
        for anomaly in self.anomalies:
            if isinstance(anomaly, MarketingInefficiency) and anomaly.channel == channel and day >= anomaly.start:
                result *= anomaly.ctr_multiplier
        return result
