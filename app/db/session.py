"""Database engine and session lifecycle management."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.core.logging import get_logger
from app.db.models import Base

logger = get_logger(__name__)


def resolve_database_url(database_url: str) -> str:
    """Resolve relative SQLite file URLs against PROJECT_ROOT and ensure parent dirs exist."""
    if database_url.startswith("sqlite:///") and not database_url.startswith("sqlite:///:memory:"):
        raw_path = database_url[len("sqlite:///") :]
        db_path = Path(raw_path)
        if not db_path.is_absolute():
            db_path = (PROJECT_ROOT / db_path).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path.as_posix()}"
    return database_url


class DatabaseManager:
    """Manages SQLAlchemy Engine, SessionLocal factory, and schema initialization."""

    def __init__(
        self, database_url: str | None = None, *, settings: Settings | None = None
    ) -> None:
        active_settings = settings or get_settings()
        raw_url = database_url or active_settings.database_url
        self.database_url = resolve_database_url(raw_url)
        self.engine: Engine = self._create_engine(self.database_url)
        self.session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    @staticmethod
    def _create_engine(url: str) -> Engine:
        if url.startswith("sqlite"):
            connect_args = {"check_same_thread": False}
            if url == "sqlite:///:memory:":
                return create_engine(
                    url,
                    connect_args=connect_args,
                    poolclass=StaticPool,
                )
            return create_engine(url, connect_args=connect_args)
        return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10)

    def init_db(self) -> None:
        """Create database tables if they do not exist."""
        Base.metadata.create_all(bind=self.engine)
        logger.info("Database schema initialized (%s).", self.engine.dialect.name)

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """Provide a transactional database session context manager."""
        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def dispose(self) -> None:
        """Close pooled connections cleanly."""
        self.engine.dispose()
