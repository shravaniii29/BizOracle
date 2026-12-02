"""Registry of the businesses BizOracle knows about.

Each business has an id that appears as ``business_id`` in every dataset and
database table. Dates and currency live here so they stay configurable per
business instead of being hardcoded in the generator or the backend.
"""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class BusinessInfo:
    business_id: str
    name: str
    industry: str
    currency: str
    start_date: date
    end_date: date


BUSINESSES: dict[str, BusinessInfo] = {
    "fashion_retail": BusinessInfo(
        business_id="fashion_retail",
        name="Fashion Retail",
        industry="fashion_retail",
        currency="INR",
        start_date=date(2026, 1, 1),
        end_date=date(2026, 6, 30),
    ),
}


def get_business(business_id: str) -> BusinessInfo:
    """Return the registered business or raise a clear error."""
    try:
        return BUSINESSES[business_id]
    except KeyError:
        known = ", ".join(sorted(BUSINESSES))
        raise ValueError(f"Unknown business_id '{business_id}'. Known: {known}") from None
