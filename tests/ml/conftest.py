"""Fixtures for the ML tests; the synthetic data lives in tests/ml/synthetic.py."""

import pytest

from tests.ml.synthetic import SklearnForecaster, make_inputs


@pytest.fixture(scope="session")
def inputs():
    return make_inputs()


@pytest.fixture
def sk_factory():
    return lambda params, features: SklearnForecaster(params, features)
