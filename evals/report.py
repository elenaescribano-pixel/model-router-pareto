"""Print the README benchmark table. A test checks that the README still matches it."""

from evals.dataset import load_tasks
from evals.runner import replay
from router.classifier import train_router
from router.engine import Benchmark


def policy_table(benchmark: Benchmark) -> str:
    lines = [
        "| Policy | Tasks passed | 95% interval | Cost per 1k requests | P95 latency | To small model |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for policy in benchmark.policies():
        m = policy.metrics
        lines.append(
            f"| {policy.label} | {m.quality:.1%} | {m.quality_low:.0%} to {m.quality_high:.0%} "
            f"| ${m.cost_per_1k:.2f} | {m.p95_latency_ms / 1000:.1f} s | {m.small_share:.1%} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    from app.settings import get_settings

    settings = get_settings()
    print(
        policy_table(
            Benchmark(
                load_tasks(),
                replay(),
                settings.small_model,
                train_router(),
                settings.frontier_model,
            )
        )
    )
