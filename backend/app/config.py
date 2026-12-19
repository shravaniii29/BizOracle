"""Backend settings, from environment variables (the app factory loads `.env` with python-dotenv first).

    DATABASE_URL   PostgreSQL, e.g. postgresql://bizoracle:<password>@localhost:5432/bizoracle (the psycopg 3 driver
                   is used: postgresql:// becomes postgresql+psycopg://). When it is not set, a local SQLite file
                   (data/app/bizoracle.db, git-ignored) is used, as a development fallback only.
    CORS_ORIGINS   comma-separated frontend origins; default http://localhost:5173,http://127.0.0.1:5173 (Vite)
    BIZORACLE_BUSINESS  the business whose verified data is served; default fashion_retail
    ANALYST_MAX_LIVE_CONVERSATIONS  Analyst instances kept in memory (1-10000, default 200); others are rebuilt from
                   the database when their conversation continues
    ANALYST_HOURLY_LIMIT_PER_CLIENT  questions one client (IP address) may ask the Analyst in any 60 minutes
                   (0-10000, default 10; 0 = no limit)
    ANALYST_DAILY_LIMIT  questions the whole site may ask the Analyst in any 24 hours, to protect the LLM quota
                   (0-100000, default 60; 0 = no limit)
    TRUSTED_PROXY_HOPS  how many proxies in front of the backend append to X-Forwarded-For (0-5, default 0). With 0
                   the client is the direct connection; with N the client is the N-th address from the right of
                   X-Forwarded-For (addresses further left can be set by the client and are never trusted)

The Analyst's own settings (GROQ_API_KEY, LLM_MODEL, retries, rate governor) are read by agents.llm as before.
Nothing here is ever returned by the API or logged.
"""

import os
from dataclasses import dataclass, field

from core.paths import PROJECT_ROOT

DEFAULT_CORS = ("http://localhost:5173", "http://127.0.0.1:5173")
SQLITE_FALLBACK = PROJECT_ROOT / "data" / "app" / "bizoracle.db"


class SettingsError(ValueError):
    """A backend setting is invalid. The message names the variable, never a secret value."""


@dataclass(frozen=True)
class Settings:
    database_url: str = field(repr=False)
    cors_origins: tuple = DEFAULT_CORS
    business_id: str = "fashion_retail"
    max_live_conversations: int = 200
    analyst_hourly_limit_per_client: int = 10
    analyst_daily_limit: int = 60
    trusted_proxy_hops: int = 0

    @property
    def database_backend(self) -> str:
        """postgresql or sqlite (safe to show: never the URL)."""
        return self.database_url.split(":", 1)[0].split("+", 1)[0]

    @property
    def database_is_fallback(self) -> bool:
        return self.database_url == f"sqlite:///{SQLITE_FALLBACK.as_posix()}"


def normalise_database_url(url: str) -> str:
    """postgresql:// and postgres:// use the psycopg 3 driver; other URLs are kept as they are."""
    url = url.strip()
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def load_settings(env=None) -> Settings:
    env = os.environ if env is None else env
    raw = (env.get("DATABASE_URL") or "").strip()
    url = normalise_database_url(raw) if raw else f"sqlite:///{SQLITE_FALLBACK.as_posix()}"
    if not url.startswith(("postgresql", "sqlite")):
        raise SettingsError("DATABASE_URL must be a PostgreSQL (or SQLite) URL")
    origins = tuple(o.strip().rstrip("/") for o in (env.get("CORS_ORIGINS") or "").split(",") if o.strip())
    business = (env.get("BIZORACLE_BUSINESS") or "fashion_retail").strip()
    live = _integer(env, "ANALYST_MAX_LIVE_CONVERSATIONS", 200, 1, 10000)
    return Settings(database_url=url, cors_origins=origins or DEFAULT_CORS, business_id=business,
                    max_live_conversations=live,
                    analyst_hourly_limit_per_client=_integer(env, "ANALYST_HOURLY_LIMIT_PER_CLIENT", 10, 0, 10000),
                    analyst_daily_limit=_integer(env, "ANALYST_DAILY_LIMIT", 60, 0, 100000),
                    trusted_proxy_hops=_integer(env, "TRUSTED_PROXY_HOPS", 0, 0, 5))


def _integer(env, name: str, default: int, low: int, high: int) -> int:
    raw = (env.get(name) or str(default)).strip()
    if not raw.isdigit() or not low <= int(raw) <= high:
        raise SettingsError(f"{name} must be an integer from {low} to {high}, got {raw!r}")
    return int(raw)
