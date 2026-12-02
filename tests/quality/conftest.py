"""Fixtures for data quality tests.

Generated data is written to pytest's temporary folders, never to the project's
data/. These tests never read the evaluation answer key: expected behaviour
comes from hand-made data or from properties of the raw files themselves.
"""

import pytest

from pipeline.generate.run import generate
from pipeline.ingestion.raw_reader import read_raw_tables
from pipeline.quality.config import get_contract

BUSINESS_ID = "fashion_retail"


@pytest.fixture(scope="session")
def contract():
    return get_contract(BUSINESS_ID)


@pytest.fixture(scope="session")
def generated_data_dir(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("quality_data")
    generate(BUSINESS_ID, seed=11, scale=0.1, data_dir=data_dir, write_samples=False, counterfactual=False)
    return data_dir


@pytest.fixture(scope="session")
def raw_tables(generated_data_dir, contract):
    return read_raw_tables(BUSINESS_ID, contract.tables, generated_data_dir)
