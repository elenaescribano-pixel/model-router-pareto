"""Heuristic complexity router: hand-written rules, no training data.

The weights and the cutoff were fixed before looking at benchmark results. Tuning them on the 40
benchmark tasks would make this baseline look better than it would be in production.
"""

import re

CUTOFF = 3

SIGNALS: list[tuple[str, str, int]] = [
    (
        "aggregation or ranking",
        r"\b(highest|lowest|average|percentage|rate|revenue|total|combined)\b",
        1,
    ),
    ("per-group logic", r"\bfor each\b|\bper\b", 1),
    ("exception or negation", r"\b(except|exception|unless|never|not|without|however)\b", 1),
    ("time reasoning", r"\b(within|after|before|until|deadline|months?|days?)\b", 1),
    (
        "revision or conflict",
        r"\b(amend\w*|replaced|corrected|conflict\w*|initially|withdr[ae]w)\b",
        2,
    ),
    ("arithmetic", r"%|\bdiscount\b|\bsubtotal\b|\d+ x ", 1),
    ("SQL over a schema", r"\bschema\b", 1),
]


def complexity(prompt: str) -> tuple[int, list[str]]:
    """Return a complexity score and the signals that produced it."""
    text = prompt.lower()
    hits = [(name, weight) for name, pattern, weight in SIGNALS if re.search(pattern, text)]
    score = sum(weight for _, weight in hits)
    reasons = [name for name, _ in hits]
    if len(prompt.split()) > 120:
        score += 1
        reasons.append("long prompt")
    return score, reasons


def choose_small(prompt: str) -> bool:
    return complexity(prompt)[0] < CUTOFF
