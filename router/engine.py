"""Policy evaluation: quality, cost and latency for any way of splitting traffic."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import sqrt
from typing import Any

from sklearn.metrics import roc_auc_score

from evals.dataset import Task
from evals.models import CATALOGUE, ModelSpec
from evals.runner import Result
from router import heuristic
from router.classifier import Router

DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class Metrics:
    quality: float  # share of tasks passed
    quality_low: float  # 95% Wilson interval
    quality_high: float
    cost_per_1k: float  # USD
    p95_latency_ms: float
    small_share: float


@dataclass(frozen=True)
class Policy:
    id: str
    label: str
    metrics: Metrics
    on_frontier: bool = False


def wilson_interval(rate: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Confidence interval for a proportion. Holds up at small n and near 0 or 1."""
    centre = (rate + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - margin), min(1.0, centre + margin)


def weighted_percentile(values: Sequence[float], weights: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of weighted values."""
    target = q * sum(weights)
    running = 0.0
    pairs = sorted((v, w) for v, w in zip(values, weights, strict=True) if w > 0)
    for value, weight in pairs:
        running += weight
        if running >= target - 1e-9:
            return value
    raise ValueError("At least one weight must be positive")


def pareto_optimal(points: Sequence[tuple[float, float]]) -> list[bool]:
    """Flag (cost, quality) points that no other point beats on one axis and matches on the other."""
    return [
        not any(c <= cost and q >= quality and (c < cost or q > quality) for c, q in points)
        for cost, quality in points
    ]


def pick_frontier(available: set[str], configured: str = "") -> str:
    """Prefer the configured model, then any measured frontier model, then the assumed ceiling."""
    if configured:
        if configured not in available:
            raise ValueError(f"No recorded results for {configured}")
        return configured
    options = [
        spec for spec in CATALOGUE.values() if spec.tier == "frontier" and spec.id in available
    ]
    if not options:
        raise ValueError("No frontier results recorded")
    return min(options, key=lambda spec: spec.provenance == "assumed").id


class Benchmark:
    """Recorded results for one small and one frontier model, plus the trained router."""

    def __init__(
        self,
        tasks: list[Task],
        results: list[Result],
        small: str,
        router: Router,
        frontier: str = "",
    ) -> None:
        self.tasks = tasks
        self.router = router
        self.results = {(result.model_id, result.task_id): result for result in results}
        self.model_ids = list(dict.fromkeys(result.model_id for result in results))
        for model_id in self.model_ids:
            missing = [task.id for task in tasks if (model_id, task.id) not in self.results]
            if missing:
                raise ValueError(f"{model_id} has no result for {', '.join(missing)}")
        self.small: ModelSpec = CATALOGUE[small]
        self.frontier: ModelSpec = CATALOGUE[pick_frontier(set(self.model_ids), frontier)]
        self.confidence = dict(
            zip([t.id for t in tasks], router.confidence([t.prompt for t in tasks]), strict=True)
        )

    def rows(self, model_id: str) -> list[Result]:
        return [self.results[model_id, task.id] for task in self.tasks]

    def evaluate(self, small_weights: Sequence[float]) -> Metrics:
        """Score a policy given, per task, the probability that it goes to the small model."""
        small, frontier = self.rows(self.small.id), self.rows(self.frontier.id)
        n = len(self.tasks)
        quality = cost = 0.0
        latencies: list[float] = []
        weights: list[float] = []
        for w, s, f in zip(small_weights, small, frontier, strict=True):
            quality += (w * s.passed + (1 - w) * f.passed) / n
            cost += (w * s.cost_usd + (1 - w) * f.cost_usd) / n * 1_000
            latencies += [s.latency_ms, f.latency_ms]
            weights += [w, 1 - w]
        low, high = wilson_interval(quality, n)
        return Metrics(
            round(quality, 4),
            round(low, 4),
            round(high, 4),
            round(cost, 4),
            round(weighted_percentile(latencies, weights, 0.95), 1),
            round(sum(small_weights) / n, 4),
        )

    def ml_weights(self, threshold: float) -> list[float]:
        return [float(self.confidence[task.id] >= threshold) for task in self.tasks]

    def heuristic_weights(self) -> list[float]:
        return [float(heuristic.choose_small(task.prompt)) for task in self.tasks]

    def policies(self, threshold: float = DEFAULT_THRESHOLD) -> list[Policy]:
        n = len(self.tasks)
        evaluated = [
            ("always_frontier", "Always Frontier", self.evaluate([0.0] * n)),
            ("always_small", "Always Small", self.evaluate([1.0] * n)),
            ("heuristic", "Heuristic Router", self.evaluate(self.heuristic_weights())),
            ("ml_confidence", "ML Confidence Router", self.evaluate(self.ml_weights(threshold))),
        ]
        flags = pareto_optimal([(m.cost_per_1k, m.quality) for _, _, m in evaluated])
        return [
            Policy(policy_id, label, metrics, flag)
            for (policy_id, label, metrics), flag in zip(evaluated, flags, strict=True)
        ]

    def threshold_sweep(self, steps: int = 20) -> list[dict[str, Any]]:
        thresholds = [round(i / steps, 3) for i in range(steps + 1)]
        return [{"threshold": t, **asdict(self.evaluate(self.ml_weights(t)))} for t in thresholds]

    def simulate(self, small_share: float) -> dict[str, Metrics]:
        """Send a share of traffic to the small model, picked at random or by router confidence.

        The gap between the two is the value the router adds at the same budget.
        """
        n = len(self.tasks)
        ranked = sorted(self.tasks, key=lambda task: (-self.confidence[task.id], task.id))
        selected = {task.id for task in ranked[: round(small_share * n)]}
        return {
            "random": self.evaluate([small_share] * n),
            "guided": self.evaluate([float(task.id in selected) for task in self.tasks]),
        }

    def router_holdout_auc(self) -> float:
        """How well router confidence ranks the benchmark tasks, which it never saw. 0.5 is chance."""
        solved = [row.passed for row in self.rows(self.small.id)]
        return round(float(roc_auc_score(solved, [self.confidence[t.id] for t in self.tasks])), 3)

    def break_even_error_cost(self) -> float | None:
        """USD per wrong answer above which Always Frontier beats Always Small on total cost."""
        n = len(self.tasks)
        small, frontier = self.evaluate([1.0] * n), self.evaluate([0.0] * n)
        extra_quality = frontier.quality - small.quality
        if extra_quality <= 0:
            return None
        return max(0.0, (frontier.cost_per_1k - small.cost_per_1k) / (extra_quality * 1_000))

    def recommended_threshold(self, error_cost: float) -> float:
        """Send a task to the small model only if the expected loss is below the saving.

        Small is worth it when (q_frontier - p) * error_cost < saving, so p > q_frontier - saving / error_cost.
        """
        n = len(self.tasks)
        small, frontier = self.evaluate([1.0] * n), self.evaluate([0.0] * n)
        saving = (frontier.cost_per_1k - small.cost_per_1k) / 1_000
        if error_cost <= 0:
            return 0.0
        return round(min(1.0, max(0.0, frontier.quality - saving / error_cost)), 3)

    def by_category(self) -> list[dict[str, Any]]:
        table = []
        for category in dict.fromkeys(task.category for task in self.tasks):
            ids = [task.id for task in self.tasks if task.category == category]
            rates = {
                model_id: sum(self.results[model_id, i].passed for i in ids) / len(ids)
                for model_id in self.model_ids
            }
            table.append({"category": category, "tasks": len(ids), "pass_rate": rates})
        return table
