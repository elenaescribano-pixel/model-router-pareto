from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUFFIXES = {".py", ".md", ".html", ".css", ".js", ".json", ".jsonl", ".yml", ".toml", ".sql"}
SKIPPED = {".venv", ".git", ".pytest_cache", ".ruff_cache", "__pycache__"}


def test_no_em_dashes():
    files = [
        path
        for path in ROOT.rglob("*")
        if path.suffix in SUFFIXES and not SKIPPED & set(path.relative_to(ROOT).parts)
    ]
    assert files
    offenders = [str(path) for path in files if "\u2014" in path.read_text(encoding="utf-8")]
    assert offenders == []
