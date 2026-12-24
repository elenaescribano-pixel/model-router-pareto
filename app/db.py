"""Tables and database access. The same code runs on SQLite and PostgreSQL."""

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

from fastapi import Request
from sqlalchemy import JSON, Column, Engine
from sqlalchemy.pool import StaticPool
from sqlmodel import Field, Session, SQLModel, create_engine, delete, select

from evals.dataset import Task, load_tasks
from evals.runner import Result, replay


class TaskRow(SQLModel, table=True):
    __tablename__ = "task"

    id: str = Field(primary_key=True)
    position: int
    category: str = Field(index=True)
    title: str
    prompt: str
    rubric: dict[str, Any] = Field(sa_column=Column(JSON, nullable=False))


class ResultRow(SQLModel, table=True):
    __tablename__ = "result"

    task_id: str = Field(primary_key=True, foreign_key="task.id")
    model_id: str = Field(primary_key=True)
    output: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    passed: bool
    score: float
    reason: str


class Scenario(SQLModel, table=True):
    """A simulator setting that a user chose to keep."""

    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(max_length=80)
    small_share: float
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def make_engine(url: str) -> Engine:
    if not url.startswith("sqlite"):
        return create_engine(url, pool_pre_ping=True)
    options: dict[str, Any] = {"connect_args": {"check_same_thread": False}}
    if url in ("sqlite://", "sqlite:///:memory:"):
        options["poolclass"] = (
            StaticPool  # one shared connection, or each would see an empty database
        )
    return create_engine(url, **options)


def seed(engine: Engine) -> None:
    """Load the recorded benchmark. The JSON file is the source of truth, so rows are replaced."""
    SQLModel.metadata.create_all(engine)
    tasks = load_tasks()
    with Session(engine) as session:
        session.exec(delete(ResultRow))
        session.exec(delete(TaskRow))
        for position, task in enumerate(tasks):
            session.add(TaskRow(position=position, **task.model_dump(exclude={"group"})))
        session.flush()
        session.add_all(ResultRow(**result.model_dump()) for result in replay(tasks=tasks))
        session.commit()


def read_benchmark(engine: Engine) -> tuple[list[Task], list[Result]]:
    with Session(engine) as session:
        tasks = session.exec(select(TaskRow).order_by(TaskRow.position)).all()
        results = session.exec(select(ResultRow)).all()
        return (
            [Task.model_validate(row.model_dump()) for row in tasks],
            [Result.model_validate(row.model_dump()) for row in results],
        )


def get_session(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine) as session:
        yield session
