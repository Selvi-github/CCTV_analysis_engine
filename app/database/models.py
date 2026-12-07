"""SQLAlchemy database models and engine initialization."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Base class for SQLAlchemy ORM models."""


class CameraRecord(Base):
    """Persisted camera configuration record."""

    __tablename__ = "cameras"

    camera_id = Column(String(64), primary_key=True, index=True)
    name = Column(String(128), nullable=True)
    source_type = Column(String(16), nullable=False)
    source_uri = Column(Text, nullable=False)
    config_json = Column(Text, nullable=False)
    enabled = Column(Boolean, default=True, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class EventRecord(Base):
    """Persisted surveillance event record."""

    __tablename__ = "events"

    event_id = Column(String(64), primary_key=True, index=True)
    camera_id = Column(String(64), index=True, nullable=False)
    event_type = Column(String(32), index=True, nullable=False)
    track_id = Column(Integer, nullable=False)
    object_class = Column(String(32), nullable=False)
    timestamp = Column(DateTime(timezone=True), index=True, nullable=False)
    zone_or_line = Column(String(128), nullable=False)
    confidence = Column(Float, nullable=False)
    bbox_json = Column(Text, nullable=False)
    snapshot_path = Column(Text, nullable=True)
    clip_path = Column(Text, nullable=True)
    clip_status = Column(String(24), nullable=True)
    metadata_json = Column(Text, nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


def create_db_session_factory(database_url: str) -> sessionmaker[Session]:
    """Create SQLAlchemy engine, initialize tables, and return a sessionmaker."""
    if database_url.startswith("sqlite:///"):
        db_file = database_url.replace("sqlite:///", "", 1)
        if db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(
            database_url,
            connect_args={"check_same_thread": False},
            future=True,
        )
    else:
        engine = create_engine(database_url, future=True)

    Base.metadata.create_all(bind=engine)

    # Safe incremental migration for existing SQLite databases
    if database_url.startswith("sqlite:///"):
        with engine.begin() as conn:
            cols = {row[1] for row in conn.execute(text("PRAGMA table_info(events)")).fetchall()}
            if "clip_status" not in cols:
                conn.execute(text("ALTER TABLE events ADD COLUMN clip_status VARCHAR(24)"))

    return sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
