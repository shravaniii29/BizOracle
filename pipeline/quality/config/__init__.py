"""Business-specific data quality contracts.

Each business has its own module defining its tables, columns, relationships,
vocabularies, thresholds and rules. Only Fashion Retail exists so far.
"""

from pipeline.quality.contracts import BusinessContract


def get_contract(business_id: str) -> BusinessContract:
    if business_id == "fashion_retail":
        from pipeline.quality.config.fashion_retail import CONTRACT

        return CONTRACT
    raise ValueError(f"No data quality contract for business_id '{business_id}'")
