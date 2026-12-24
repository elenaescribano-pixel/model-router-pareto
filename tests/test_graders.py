import pytest

from evals.dataset import TRAIN_TASKS, load_tasks
from evals.graders import extract_json, extract_sql, grade, reference_output, run_sql


@pytest.mark.parametrize("task", load_tasks() + load_tasks(TRAIN_TASKS), ids=lambda task: task.id)
def test_reference_answers_pass_their_own_grader(task):
    assert grade(reference_output(task.rubric), task.rubric).passed


@pytest.mark.parametrize("task", load_tasks(), ids=lambda task: task.id)
def test_empty_output_fails(task):
    assert not grade("", task.rubric).passed


def test_json_is_found_inside_prose_and_fences():
    assert extract_json('Sure!\n```json\n{"a": {"b": 1}}\n```') == {"a": {"b": 1}}
    assert extract_json("{not json}") is None


def test_json_grader_checks_types_and_gives_partial_score():
    rubric = {"type": "json_fields", "expected": {"total": 12.5, "due": None}}
    assert grade('{"total": 12.5, "due": null}', rubric).passed
    text_number = grade('{"total": "12.5", "due": null}', rubric)
    assert not text_number.passed
    assert text_number.score == 0.5
    assert not grade('{"total": 12.5}', rubric).passed  # missing is not the same as null


@pytest.mark.parametrize(
    ("output", "passed"),
    [
        ("ANSWER: Yes.", True),
        ("Thinking...\n**ANSWER: yes**", True),
        ("yes", False),
        ("ANSWER: no", False),
        ("ANSWER: no\nANSWER: yes", True),
    ],
)
def test_answer_grader(output, passed):
    assert grade(output, {"type": "answer", "accepted": ["yes"]}).passed is passed


def test_number_grader_handles_units_and_separators():
    rubric = {"type": "number", "expected": 1250, "tolerance": 0.01}
    assert grade("ANSWER: 1,250 EUR", rubric).passed
    assert not grade("ANSWER: 1251", rubric).passed


def test_sql_grader_compares_results_not_text():
    rubric = {"type": "sql", "reference_sql": "SELECT COUNT(*) FROM customers"}
    assert grade("```sql\nSELECT COUNT(id) AS n FROM customers;\n```", rubric).passed
    assert not grade("SELECT 1", rubric).passed
    assert "Query failed" in grade("SELECT nope FROM customers", rubric).reason


def test_sql_grader_checks_order_only_when_asked():
    reference = "SELECT name FROM customers ORDER BY name"
    reverse = "SELECT name FROM customers ORDER BY name DESC"
    assert grade(reverse, {"type": "sql", "reference_sql": reference}).passed
    assert not grade(reverse, {"type": "sql", "reference_sql": reference, "ordered": True}).passed


@pytest.mark.parametrize(
    "query",
    [
        "DROP TABLE customers",
        "DELETE FROM customers",
        "ATTACH DATABASE 'x.db' AS x",
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n",
    ],
)
def test_model_sql_cannot_write_or_run_forever(query):
    import sqlite3

    with pytest.raises(sqlite3.Error):
        run_sql(query)


def test_extract_sql_ignores_prose():
    assert extract_sql("Here it is: SELECT 1; hope it helps") == "SELECT 1"
    assert extract_sql("I cannot help") is None
