"""Per-business generator configurations."""

from pipeline.generate.specs import GeneratorConfig


def get_config(business_id: str) -> GeneratorConfig:
    """Return the generator config for a business.

    Imports are local so that adding a business only means adding a module
    and one line here.
    """
    if business_id == "fashion_retail":
        from pipeline.generate.config.fashion_retail import CONFIG

        return CONFIG
    raise ValueError(f"No generator config for business_id '{business_id}'")
