"""Fixtures for evaluation tests: one small generated dataset WITH its answer key, detected, cleaned and validated
(test formats), in pytest's temporary folders.

The generator runs with its approved defaults, as in tests/pipeline/conftest.py (P-19); only the scale is small.
The answer key is read only through evaluation.answer_key.load_answer_key (enforced by tests/conftest.py).
"""

import pytest

from pipeline.quality import clean_log as L

B = "fashion_retail"
SEED = 7
SCALE = 0.1


@pytest.fixture(scope="session")
def evaluated_data(tmp_path_factory):
    from pipeline.generate.run import generate
    from pipeline.quality.clean import clean_business
    from pipeline.quality.detect import detect_business
    from pipeline.quality.findings import PickleFormat
    from pipeline.quality.validate import validate_business

    data_dir = tmp_path_factory.mktemp("evaluation_data")
    generate(B, seed=SEED, scale=SCALE, data_dir=data_dir)
    detect_business(B, data_dir, part_format=PickleFormat())
    clean_business(B, data_dir, findings_format=PickleFormat(), table_format=L.PickleTableFormat())
    validate_business(B, data_dir, table_format=L.PickleTableFormat())
    return data_dir
