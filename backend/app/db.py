"""Database models (SQLAlchemy 2.0). Postgres in docker compose, SQLite for local dev and tests."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterator

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker, Session

from .config import get_settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON}


class Project(Base):
    __tablename__ = "projects"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    auto_train_every: Mapped[int] = mapped_column(Integer, default=25)  # 0 = never auto-train
    # "uncertainty" | "sequential" | "random"
    order_strategy: Mapped[str] = mapped_column(String(20), default="uncertainty")
    # User-study mode: images are split A/B between manual and assisted, counterbalanced per participant.
    study_mode: Mapped[bool] = mapped_column(Boolean, default=False)
    # None -> zero-shot model; else ModelVersion.id of the fine-tuned learner that serves proposals.
    active_model_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

    classes: Mapped[list["LabelClass"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", order_by="LabelClass.order"
    )
    images: Mapped[list["Image"]] = relationship(back_populates="project", cascade="all, delete-orphan")


class LabelClass(Base):
    __tablename__ = "label_classes"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    # Text prompt for the open-vocabulary model. Separate from the name so users can engineer prompts
    # ("cigarette butt on the ground") without changing exported class names ("cigarette").
    prompt: Mapped[str] = mapped_column(String(300), default="")
    color: Mapped[str] = mapped_column(String(9), default="#e6194b")
    order: Mapped[int] = mapped_column(Integer, default=0)
    project: Mapped[Project] = relationship(back_populates="classes")


class Image(Base):
    __tablename__ = "images"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    filename: Mapped[str] = mapped_column(String(300))  # original upload name (used in exports)
    path: Mapped[str] = mapped_column(String(500))  # stored, EXIF-normalised file
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20), default="new", index=True)  # new|done|skipped
    uncertainty: Mapped[float | None] = mapped_column(Float, nullable=True)
    uncertainty_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    annotated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    project: Mapped[Project] = relationship(back_populates="images")
    annotations: Mapped[list["Annotation"]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )


class Annotation(Base):
    """A confirmed (human-verified) annotation. Polygons are lists of rings [x0,y0,x1,y1,...] in pixels."""

    __tablename__ = "annotations"
    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    class_id: Mapped[int] = mapped_column(ForeignKey("label_classes.id", ondelete="CASCADE"))
    bbox: Mapped[list[Any]] = mapped_column(JSON)  # [x, y, w, h]
    polygons: Mapped[list[Any]] = mapped_column(JSON, default=list)
    area: Mapped[float] = mapped_column(Float, default=0.0)
    # Provenance, needed to measure how much the AI contributed:
    # manual | zero_shot | learner | sam (interactive)
    source: Mapped[str] = mapped_column(String(20), default="manual")
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # True if a model proposal was accepted without any geometric/class edit.
    unchanged: Mapped[bool] = mapped_column(Boolean, default=False)
    image: Mapped[Image] = relationship(back_populates="annotations")


class Prediction(Base):
    """Cached model proposals per image and model, so opening an image is instant."""

    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    model_key: Mapped[str] = mapped_column(String(100), index=True)  # "zero_shot" | "learner:<id>"
    class_id: Mapped[int] = mapped_column(Integer)
    bbox: Mapped[list[Any]] = mapped_column(JSON)
    polygons: Mapped[list[Any]] = mapped_column(JSON, default=list)
    score: Mapped[float] = mapped_column(Float)


class WorkLog(Base):
    """One annotation session on one image: the unit of the effort measurement."""

    __tablename__ = "work_logs"
    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), index=True)
    project_id: Mapped[int] = mapped_column(Integer, index=True)
    participant: Mapped[str] = mapped_column(String(100), default="default")
    mode: Mapped[str] = mapped_column(String(20))  # manual | assisted
    model_key: Mapped[str | None] = mapped_column(String(100), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    submitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    active_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    wall_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    n_actions: Mapped[int] = mapped_column(Integer, default=0)
    counts: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    n_objects: Mapped[int] = mapped_column(Integer, default=0)
    n_proposals: Mapped[int] = mapped_column(Integer, default=0)
    n_accepted_unchanged: Mapped[int] = mapped_column(Integer, default=0)


class Event(Base):
    """Raw UI interaction log (kept for auditing and re-analysis)."""

    __tablename__ = "events"
    id: Mapped[int] = mapped_column(primary_key=True)
    work_log_id: Mapped[int] = mapped_column(ForeignKey("work_logs.id", ondelete="CASCADE"), index=True)
    type: Mapped[str] = mapped_column(String(40))
    t_ms: Mapped[float] = mapped_column(Float)  # client time since session start
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    base_model: Mapped[str] = mapped_column(String(100))
    weights_path: Mapped[str] = mapped_column(String(500))
    n_train_images: Mapped[int] = mapped_column(Integer)
    n_val_images: Mapped[int] = mapped_column(Integer)
    # learner + zero-shot metrics on the same held-out validation images (champion/challenger)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(20))  # train | prelabel
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str] = mapped_column(Text, default="")
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    result: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


_engine = None
_SessionLocal: sessionmaker[Session] | None = None


def get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        url = get_settings().database_url
        kwargs: dict[str, Any] = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
        _engine = create_engine(url, **kwargs)
        if url.startswith("sqlite"):

            @event.listens_for(_engine, "connect")
            def _sqlite_pragmas(conn, _):  # WAL lets the API read while the worker writes
                cur = conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.close()

        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def init_db() -> None:
    Base.metadata.create_all(get_engine())


def session_scope() -> Session:
    get_engine()
    assert _SessionLocal is not None
    return _SessionLocal()


def get_db() -> Iterator[Session]:
    db = session_scope()
    try:
        yield db
    finally:
        db.close()


def reset_engine_for_tests() -> None:
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine, _SessionLocal = None, None
