"""Task schema and loading."""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EVAL_TASKS = DATA_DIR / "eval_tasks.jsonl"
TRAIN_TASKS = DATA_DIR / "router_train_tasks.jsonl"

Category = Literal["extraction", "sql_analysis", "support_triage", "policy_qa"]


class Task(BaseModel):
    id: str
    category: Category
    title: str
    prompt: str
    rubric: dict[str, Any]
    group: str = ""  # near-duplicate key: tasks that share it must stay in the same CV fold


def load_tasks(path: Path = EVAL_TASKS) -> list[Task]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Task.model_validate_json(line) for line in lines if line.strip()]


def save_tasks(tasks: list[Task], path: Path) -> None:
    path.write_text(
        "".join(task.model_dump_json(exclude_defaults=True) + "\n" for task in tasks),
        encoding="utf-8",
    )
