"""Benchmark runner.

python -m evals.runner                                 replay: re-grade the recorded outputs
python -m evals.runner --mode live --model <id>        call the model and record its outputs
python -m evals.runner --label-router                  label the router training set
"""

import argparse
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.settings import get_settings
from evals.clients import Client, build_client
from evals.dataset import DATA_DIR, TRAIN_TASKS, Task, load_tasks
from evals.graders import grade
from evals.models import CATALOGUE

RESULTS_FILE = DATA_DIR / "benchmark_results.json"
LABELS_FILE = DATA_DIR / "router_train_labels.json"


class Result(BaseModel):
    task_id: str
    model_id: str
    output: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    passed: bool
    score: float
    reason: str

    @property
    def cost_usd(self) -> float:
        return CATALOGUE[self.model_id].cost_usd(
            self.input_tokens, self.output_tokens, self.latency_ms
        )


def run_tasks(tasks: Iterable[Task], model_id: str, client: Client) -> list[Result]:
    results = []
    for task in tasks:
        done = client.complete(task)
        verdict = grade(done.text, task.rubric)
        results.append(
            Result(
                task_id=task.id,
                model_id=model_id,
                output=done.text,
                input_tokens=done.input_tokens,
                output_tokens=done.output_tokens,
                latency_ms=round(done.latency_ms, 1),
                passed=verdict.passed,
                score=verdict.score,
                reason=verdict.reason,
            )
        )
        print(
            f"{task.id:<10} {'pass' if verdict.passed else 'FAIL'}  {done.latency_ms:7.0f} ms  {verdict.reason[:90]}"
        )
    return results


def replay(path: Path = RESULTS_FILE, tasks: list[Task] | None = None) -> list[Result]:
    """Load recorded outputs and grade them again. Stored grades are never trusted."""
    recorded = json.loads(path.read_text(encoding="utf-8"))["results"]
    by_id = {task.id: task for task in (tasks or load_tasks())}
    results = []
    for row in recorded:
        verdict = grade(row["output"], by_id[row["task_id"]].rubric)
        results.append(
            Result.model_validate(
                {**row, "passed": verdict.passed, "score": verdict.score, "reason": verdict.reason}
            )
        )
    return results


def save_results(results: list[Result], path: Path = RESULTS_FILE) -> None:
    """Merge into the recording: rerunning one model leaves the others untouched."""
    document: dict[str, Any] = {"runs": {}, "results": []}
    if path.exists():
        document = json.loads(path.read_text(encoding="utf-8"))
    updated = {result.model_id for result in results}
    for model_id in updated:
        document["runs"][model_id] = {
            "recorded_at": datetime.now(UTC).date().isoformat(),
            "provenance": CATALOGUE[model_id].provenance,
        }
    kept = [row for row in document["results"] if row["model_id"] not in updated]
    document["results"] = kept + [result.model_dump() for result in results]
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def label_router_tasks(model_id: str) -> None:
    results = run_tasks(load_tasks(TRAIN_TASKS), model_id, build_client(CATALOGUE[model_id]))
    labels = {result.task_id: result.passed for result in results}
    document = {"model_id": model_id, "labels": labels}
    LABELS_FILE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")


def print_summary(results: list[Result]) -> None:
    for model_id in dict.fromkeys(result.model_id for result in results):
        rows = [result for result in results if result.model_id == model_id]
        passed = sum(row.passed for row in rows)
        cost = sum(row.cost_usd for row in rows) / len(rows) * 1_000
        print(
            f"{CATALOGUE[model_id].label:<30} {passed}/{len(rows)} passed, {cost:.2f} USD per 1k requests"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=["replay", "live"], default="replay")
    parser.add_argument("--model", choices=sorted(CATALOGUE), help="model to run in live mode")
    parser.add_argument("--label-router", action="store_true", help="label the router training set")
    arguments = parser.parse_args()

    if arguments.label_router:
        label_router_tasks(arguments.model or get_settings().small_model)
    elif arguments.mode == "live":
        if not arguments.model:
            parser.error("live mode needs --model")
        results = run_tasks(load_tasks(), arguments.model, build_client(CATALOGUE[arguments.model]))
        save_results(results)
        print_summary(results)
    else:
        print_summary(replay())


if __name__ == "__main__":
    main()
