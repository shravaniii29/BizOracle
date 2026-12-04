"""Engine and sessions. PostgreSQL in the application (psycopg 3 driver); SQLite in tests and as a development
fallback. Tables are created on startup (no migrations: two tables, created once)."""

from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.db.models import Base

_MEMORY = ("sqlite://", "sqlite:///:memory:")


def make_engine(url: str):
    if url.startswith("sqlite"):
        if url in _MEMORY:
            return create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
        path = url.split("sqlite:///", 1)[-1]
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5)


class Database:
    """One engine and session factory for the process."""

    def __init__(self, url: str):
        self.backend = url.split(":", 1)[0].split("+", 1)[0]
        self.engine = make_engine(url)
        self.sessions = sessionmaker(bind=self.engine, expire_on_commit=False)

    def create_tables(self) -> None:
        Base.metadata.create_all(self.engine)

    def ping(self) -> bool:
        """True if a query succeeds. Never raises."""
        try:
            with self.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except Exception:                                # noqa: BLE001 - a health check must not raise
            return False

    def dispose(self) -> None:
        self.engine.dispose()
