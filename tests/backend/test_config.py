"""S1: backend settings. Pure Python (runs anywhere)."""

import pytest

from backend.app.config import DEFAULT_CORS, SQLITE_FALLBACK, SettingsError, load_settings, normalise_database_url


def test_defaults_use_the_sqlite_development_fallback_and_vite_origins():
    s = load_settings({})
    assert s.database_url == f"sqlite:///{SQLITE_FALLBACK.as_posix()}" and s.database_is_fallback
    assert s.database_backend == "sqlite" and s.cors_origins == DEFAULT_CORS
    assert s.business_id == "fashion_retail" and s.max_live_conversations == 200


@pytest.mark.parametrize("raw, expected", [
    ("postgresql://u:p@localhost:5432/bizoracle", "postgresql+psycopg://u:p@localhost:5432/bizoracle"),
    ("postgres://u:p@db/bizoracle", "postgresql+psycopg://u:p@db/bizoracle"),
    ("postgresql+psycopg://u:p@h/d", "postgresql+psycopg://u:p@h/d"),
    ("sqlite://", "sqlite://")])
def test_postgres_urls_use_psycopg3(raw, expected):
    assert normalise_database_url(raw) == expected
    s = load_settings({"DATABASE_URL": raw})
    assert s.database_url == expected and not s.database_is_fallback


def test_the_url_never_appears_in_the_settings_repr():
    s = load_settings({"DATABASE_URL": "postgresql://bizoracle:s3cret@localhost/bizoracle"})
    assert "s3cret" not in repr(s) and s.database_backend == "postgresql"


def test_cors_origins_and_validation():
    s = load_settings({"CORS_ORIGINS": " https://app.example.com/ ,http://localhost:5173 ,"})
    assert s.cors_origins == ("https://app.example.com", "http://localhost:5173")
    for env in ({"DATABASE_URL": "mysql://x"}, {"ANALYST_MAX_LIVE_CONVERSATIONS": "0"},
                {"ANALYST_MAX_LIVE_CONVERSATIONS": "many"}):
        with pytest.raises(SettingsError) as caught:
            load_settings(env)
        assert "s3cret" not in str(caught.value)
