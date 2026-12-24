from pathlib import Path

from evals.report import policy_table

README = Path(__file__).resolve().parent.parent / "README.md"


def test_readme_table_matches_the_recorded_benchmark(benchmark):
    assert policy_table(benchmark) in README.read_text(encoding="utf-8")
