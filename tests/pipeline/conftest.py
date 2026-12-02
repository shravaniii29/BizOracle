"""Shared fixtures: one small generated dataset, reused by all pipeline tests.

Tests write only to pytest's temporary folders, never to the project's data/.
Scale 0.2 (about 4 MB) keeps the suite fast while leaving enough rows for
the planted business problems to be measurable.
"""

import pandas as pd
import pytest

from evaluation.answer_key import load_answer_key
from pipeline.generate.config import get_config
from pipeline.generate.inject_issues import KEY_COLUMNS
from pipeline.generate.run import generate

BUSINESS_ID = "fashion_retail"
TEST_SEED = 7
TEST_SCALE = 0.2


@pytest.fixture(scope="session")
def config():
    return get_config(BUSINESS_ID)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="session")
def generated(data_dir):
    return generate(BUSINESS_ID, seed=TEST_SEED, scale=TEST_SCALE, data_dir=data_dir)


@pytest.fixture(scope="session")
def clean(generated):
    """The clean simulated tables, before data quality issues were injected."""
    return generated.clean_tables


@pytest.fixture(scope="session")
def raw(generated):
    """The raw CSVs exactly as written, read as text (empty cell -> "")."""
    return {name: pd.read_csv(path, dtype=str, keep_default_na=False)
            for name, path in generated.raw_files.items()}


@pytest.fixture(scope="session")
def truth(generated, data_dir):
    """The answer key, read back from disk through the evaluation reader."""
    return load_answer_key(BUSINESS_ID, data_dir)


@pytest.fixture(scope="session")
def anomalies(truth):
    return {a["anomaly_id"]: a for a in truth["business_effects"]["anomalies"]}


@pytest.fixture(scope="session")
def keys():
    return KEY_COLUMNS
