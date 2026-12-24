"""Deterministic graders.

Every grader is a pure function of (model output, rubric). No model judges another model, so a
recorded output always gets the same grade and a disputed grade can be reproduced by hand.
"""

import json
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

FIXTURE_SQL = Path(__file__).resolve().parent.parent / "data" / "fixtures" / "shop.sql"
MAX_SQL_STEPS = 2_000  # progress callbacks, each worth 1,000 SQLite VM instructions


@dataclass(frozen=True)
class Grade:
    passed: bool
    score: float
    reason: str


def _normalize(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip().lower()
    return text.strip("\"'`*. ")


def _same(expected: Any, actual: Any, tolerance: float = 0.01) -> bool:
    """Compare JSON values. Types matter: the string "12" is not the number 12."""
    if isinstance(expected, bool) or expected is None:
        return actual is expected
    if isinstance(expected, int | float):
        is_number = isinstance(actual, int | float) and not isinstance(actual, bool)
        return is_number and abs(actual - expected) <= tolerance
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_same(e, a) for e, a in zip(expected, actual, strict=True))
        )
    return isinstance(actual, str) and _normalize(actual) == _normalize(expected)


def extract_json(text: str) -> dict[str, Any] | None:
    """Return the first JSON object in the text, tolerating code fences and prose around it."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def grade_json_fields(output: str, rubric: dict[str, Any]) -> Grade:
    actual = extract_json(output)
    if actual is None:
        return Grade(False, 0.0, "No valid JSON object in the output")
    expected: dict[str, Any] = rubric["expected"]
    wrong = [
        f"{key}: expected {expected[key]!r}, got {actual.get(key, '<missing>')!r}"
        for key in expected
        if key not in actual or not _same(expected[key], actual[key])
    ]
    score = 1 - len(wrong) / len(expected)
    return Grade(not wrong, round(score, 4), "; ".join(wrong) or "All fields match")


def extract_answer(text: str) -> str | None:
    matches = re.findall(r"ANSWER\s*:\s*\**\s*(.+)", text, flags=re.IGNORECASE)
    return matches[-1].strip() if matches else None


def grade_answer(output: str, rubric: dict[str, Any]) -> Grade:
    answer = extract_answer(output)
    if answer is None:
        return Grade(False, 0.0, "No 'ANSWER:' line in the output")
    accepted: list[Any] = rubric["accepted"]
    if any(_normalize(answer) == _normalize(option) for option in accepted):
        return Grade(True, 1.0, "Answer matches the reference")
    return Grade(False, 0.0, f"Expected {accepted[0]!r}, got {answer!r}")


def grade_number(output: str, rubric: dict[str, Any]) -> Grade:
    answer = extract_answer(output)
    if answer is None:
        return Grade(False, 0.0, "No 'ANSWER:' line in the output")
    match = re.search(r"-?\d[\d,]*(?:\.\d+)?", answer)
    if match is None:
        return Grade(False, 0.0, f"No number in {answer!r}")
    value = float(match.group().replace(",", ""))
    if abs(value - rubric["expected"]) <= rubric.get("tolerance", 0.01):
        return Grade(True, 1.0, "Number matches the reference")
    return Grade(False, 0.0, f"Expected {rubric['expected']}, got {value:g}")


def extract_sql(text: str) -> str | None:
    fenced = re.search(r"```(?:\w+)?\s*(.*?)```", text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    match = re.search(r"\b(?:SELECT|WITH)\b.*", candidate, flags=re.DOTALL | re.IGNORECASE)
    if match is None:
        return None
    return match.group().split(";")[0].strip()


@lru_cache(maxsize=1)
def _fixture_script() -> str:
    return FIXTURE_SQL.read_text(encoding="utf-8")


def run_sql(query: str) -> list[tuple[Any, ...]]:
    """Run an untrusted query on a throwaway in-memory database, read-only and time-boxed."""
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(_fixture_script())
        connection.execute("PRAGMA query_only = ON")
        allowed = {
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_FUNCTION,
            sqlite3.SQLITE_RECURSIVE,
        }
        connection.set_authorizer(
            lambda action, *_: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY
        )
        steps = iter(range(MAX_SQL_STEPS))
        connection.set_progress_handler(lambda: next(steps, None) is None, 1_000)
        return connection.execute(query).fetchmany(1_000)
    finally:
        connection.close()


def _canonical(rows: list[tuple[Any, ...]], ordered: bool) -> list[tuple[str, ...]]:
    result = [
        tuple(f"{cell:.2f}" if isinstance(cell, int | float) else str(cell) for cell in row)
        for row in rows
    ]
    return result if ordered else sorted(result)


def grade_sql(output: str, rubric: dict[str, Any]) -> Grade:
    """Execution accuracy: compare result sets, not SQL text."""
    query = extract_sql(output)
    if query is None:
        return Grade(False, 0.0, "No SELECT statement in the output")
    try:
        actual = run_sql(query)
    except sqlite3.Error as error:
        return Grade(False, 0.0, f"Query failed: {error}")
    ordered = rubric.get("ordered", False)
    expected = run_sql(rubric["reference_sql"])
    if _canonical(actual, ordered) == _canonical(expected, ordered):
        return Grade(True, 1.0, "Result set matches the reference query")
    return Grade(
        False,
        0.0,
        f"Wrong result set: expected {expected[:3]} ({len(expected)} rows), "
        f"got {actual[:3]} ({len(actual)} rows)",
    )


GRADERS: dict[str, Callable[[str, dict[str, Any]], Grade]] = {
    "json_fields": grade_json_fields,
    "answer": grade_answer,
    "number": grade_number,
    "sql": grade_sql,
}


def grade(output: str, rubric: dict[str, Any]) -> Grade:
    return GRADERS[rubric["type"]](output, rubric)


def reference_output(rubric: dict[str, Any]) -> str:
    """The answer a perfect model would give, in the format the prompt asks for."""
    match rubric["type"]:
        case "json_fields":
            return json.dumps(rubric["expected"], ensure_ascii=False)
        case "answer":
            return f"ANSWER: {rubric['accepted'][0]}"
        case "number":
            return f"ANSWER: {rubric['expected']}"
        case "sql":
            return rubric["reference_sql"]
    raise ValueError(f"Unknown rubric type: {rubric['type']}")
