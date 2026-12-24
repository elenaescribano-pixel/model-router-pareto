import json
from collections import Counter

import httpx
import pytest

from evals.clients import ChatCompletionsClient, Completion
from evals.dataset import EVAL_TASKS, TRAIN_TASKS, load_tasks
from evals.models import CATALOGUE
from evals.runner import LABELS_FILE, RESULTS_FILE, replay, run_tasks, save_results
from evals.training_tasks import build_training_tasks


class FakeClient:
    def __init__(self, text: str) -> None:
        self.text = text

    def complete(self, task):
        return Completion(self.text, 100, 20, 250.0)


def test_dataset_has_40_balanced_unique_tasks():
    tasks = load_tasks(EVAL_TASKS)
    assert len({task.id for task in tasks}) == 40
    assert set(Counter(task.category for task in tasks).values()) == {10}


def test_training_set_is_reproducible_and_separate_from_the_benchmark():
    training = load_tasks(TRAIN_TASKS)
    assert training == build_training_tasks()
    assert not {t.prompt for t in training} & {t.prompt for t in load_tasks()}
    labels = json.loads(LABELS_FILE.read_text(encoding="utf-8"))["labels"]
    assert set(labels) == {task.id for task in training}


def test_replay_agrees_with_the_recorded_grades():
    recorded = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))["results"]
    assert [r.passed for r in replay()] == [row["passed"] for row in recorded]


def test_every_recorded_model_covers_every_task_and_states_provenance():
    document = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    counts = Counter(row["model_id"] for row in document["results"])
    assert set(counts.values()) == {40}
    assert set(document["runs"]) == set(counts)
    assert document["runs"]["frontier-ceiling"]["provenance"] == "assumed"
    assert document["runs"]["qwen2.5-1.5b-local"]["provenance"] == "measured"


def test_run_tasks_grades_output_and_save_replaces_only_that_model(tmp_path):
    path = tmp_path / "results.json"
    tasks = load_tasks()[:2]
    save_results(run_tasks(tasks, "mistral-small", FakeClient("nothing useful")), path)
    save_results(run_tasks(tasks, "claude-haiku-5-5", FakeClient("first")), path)
    save_results(run_tasks(tasks, "claude-haiku-5-5", FakeClient("second")), path)
    rows = json.loads(path.read_text(encoding="utf-8"))["results"]
    assert Counter(row["model_id"] for row in rows) == {"mistral-small": 2, "claude-haiku-5-5": 2}
    assert {row["output"] for row in rows if row["model_id"] == "claude-haiku-5-5"} == {"second"}
    assert not any(row["passed"] for row in rows)


def test_cost_model_covers_tokens_and_machine_time():
    hosted, local = CATALOGUE["claude-sonnet-5-6"], CATALOGUE["qwen2.5-1.5b-local"]
    assert hosted.cost_usd(1_000_000, 100_000, 9_999) == pytest.approx(3.0)
    assert local.cost_usd(1_000_000, 100_000, 3_600_000) == pytest.approx(0.5)


def test_chat_completions_client_sends_prompt_and_reads_usage():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        assert json.loads(request.content)["messages"][-1]["content"] == load_tasks()[0].prompt
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ANSWER: 1"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
        )

    client = ChatCompletionsClient("http://model.test/v1/", "any", "test-key")
    client.http = httpx.Client(
        base_url="http://model.test/v1/",
        headers=client.http.headers,
        transport=httpx.MockTransport(handler),
    )
    done = client.complete(load_tasks()[0])
    assert (done.text, done.input_tokens, done.output_tokens) == ("ANSWER: 1", 12, 3)
