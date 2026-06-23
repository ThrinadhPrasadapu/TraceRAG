"""Database engine, session management and pgvector bootstrap.

Synchronous SQLAlchemy 2.0 + psycopg v3. Sync is intentional: embedding and
rerank model inference is blocking/CPU-bound, and FastAPI runs sync path
operations in a threadpool, which avoids asyncpg/pgbouncer pitfalls on the
Supabase connection pooler.
"""
from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
    future=True,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a scoped DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Enable pgvector and create all per-document-type tables.

    Importing models registers them on ``Base.metadata`` before ``create_all``.
    """
    # Import here to ensure model classes are registered before create_all.
    from app import models  # noqa: F401

    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        logger.info("pgvector extension ensured.")

    Base.metadata.create_all(bind=engine)
    logger.info("All document-type tables ensured.")
