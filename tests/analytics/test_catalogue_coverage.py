"""Catalogue coverage (roadmap CP 3.2b): every KPI in the catalogue that §15 does not remove is registered, no removed
KPI is registered, nothing outside the catalogue is registered, and every registered KPI is exercised by a test."""

import re

from analytics.catalogue import REGISTRY
from core.paths import PROJECT_ROOT

CATALOGUE = PROJECT_ROOT / "docs" / "stage-3-kpi-catalogue.md"
SECTIONS = ("4", "5", "6", "7", "9", "10", "11")                   # the KPI tables
SECTION_8_RULE = "underperforming_categories"                      # §8 defines it in prose, not in a table


def catalogue_kpis() -> set:
    text = CATALOGUE.read_text(encoding="utf-8")
    ids = set()
    for number in SECTIONS:
        part = text.split(f"\n## {number}.")[1].split("\n## ")[0]
        for line in part.splitlines():
            if line.startswith("| `") or line.startswith("| **`"):
                first_cell = line.strip().strip("|").split("|")[0]
                ids.update(re.findall(r"`([a-z0-9_]+)`", first_cell))
    return ids | {SECTION_8_RULE}


def removed_kpis() -> set:
    log = CATALOGUE.read_text(encoding="utf-8").split("\n## 15.")[1]
    return {re.findall(r"`([a-z0-9_]+)`", line.split("|")[3])[0] for line in log.splitlines()
            if line.startswith("| C-") and "**Removed**" in line}


def test_parser_reads_the_catalogue():
    ids = catalogue_kpis()
    assert {"gross_sales", "spend", "impressions", "clicks", "operating_profit", "days_of_cover"} <= ids
    assert removed_kpis() == {"top_decile_share", "cpm", "sell_through", "inventory_turnover",
                              "cohort_revenue_per_acquired", "attributed_return_on_spend"}


def test_every_catalogue_kpi_not_removed_is_registered_and_nothing_else():
    expected = catalogue_kpis() - removed_kpis()
    assert set(REGISTRY) == expected, {"missing": sorted(expected - set(REGISTRY)),
                                       "unexpected": sorted(set(REGISTRY) - expected)}
    assert not removed_kpis() & set(REGISTRY)


def test_every_registered_kpi_is_exercised_by_a_test():
    tests = [p for p in (PROJECT_ROOT / "tests" / "analytics").glob("test_*.py") if p.name != "test_catalogue_coverage.py"]
    text = "\n".join(p.read_text(encoding="utf-8") for p in tests)
    untested = [kpi_id for kpi_id in REGISTRY if f'"{kpi_id}"' not in text]
    assert not untested, untested
