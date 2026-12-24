import pytest

from router import heuristic
from router.engine import pareto_optimal, pick_frontier, weighted_percentile, wilson_interval


def test_pareto_drops_dominated_and_keeps_ties():
    points = [(1.0, 0.5), (2.0, 0.9), (2.5, 0.8), (1.0, 0.5)]
    assert pareto_optimal(points) == [True, True, False, True]


def test_weighted_percentile():
    assert weighted_percentile(range(1, 101), [1] * 100, 0.95) == 95
    assert weighted_percentile([10, 999], [1, 0], 0.95) == 10
    with pytest.raises(ValueError):
        weighted_percentile([1], [0], 0.95)


def test_wilson_interval_stays_in_range():
    low, high = wilson_interval(1.0, 40)
    assert 0.9 < low < 1
    assert high == 1.0


def test_pick_frontier_prefers_measurements_over_the_assumed_ceiling():
    assert pick_frontier({"frontier-ceiling"}) == "frontier-ceiling"
    assert pick_frontier({"frontier-ceiling", "claude-sonnet-5-6"}) == "claude-sonnet-5-6"
    with pytest.raises(ValueError):
        pick_frontier({"frontier-ceiling"}, "claude-sonnet-5-6")


def test_heuristic_separates_easy_from_hard():
    assert heuristic.choose_small("Return the invoice number.")
    assert not heuristic.choose_small(
        "For each region, return the average refund rate, except where the contract was amended."
    )


def test_threshold_extremes_match_the_fixed_policies(benchmark):
    everything = {p.id: p.metrics for p in benchmark.policies(threshold=0)}
    assert everything["ml_confidence"] == everything["always_small"]
    nothing = {p.id: p.metrics for p in benchmark.policies(threshold=1)}
    assert nothing["ml_confidence"] == nothing["always_frontier"]


def test_small_share_never_rises_with_the_threshold(benchmark):
    shares = [point["small_share"] for point in benchmark.threshold_sweep()]
    assert shares == sorted(shares, reverse=True)


def test_simulation_ends_agree_and_random_split_is_linear(benchmark):
    for share in (0.0, 1.0):
        result = benchmark.simulate(share)
        assert result["random"] == result["guided"]
    ends = [benchmark.simulate(s)["random"].quality for s in (0.0, 1.0)]
    assert benchmark.simulate(0.5)["random"].quality == pytest.approx(sum(ends) / 2, abs=1e-3)


def test_break_even_makes_total_cost_equal(benchmark):
    error_cost = benchmark.break_even_error_cost()
    small, frontier = benchmark.simulate(1.0)["random"], benchmark.simulate(0.0)["random"]
    totals = [m.cost_per_1k + (1 - m.quality) * 1_000 * error_cost for m in (small, frontier)]
    assert totals[0] == pytest.approx(totals[1], rel=1e-3)


def test_recommended_threshold_rises_with_the_cost_of_errors(benchmark):
    values = [benchmark.recommended_threshold(cost) for cost in (0, 0.002, 0.01, 1)]
    assert values == sorted(values)
    assert values[0] == 0


def test_router_reports_cross_validated_scores_and_valid_probabilities(benchmark):
    assert set(benchmark.router.scores) == {"Logistic Regression", "Gradient Boosting"}
    assert all(0 <= p <= 1 for p in benchmark.confidence.values())


def test_missing_results_are_rejected(benchmark):
    from router.engine import Benchmark

    partial = list(benchmark.results.values())[:-1]
    with pytest.raises(ValueError, match="has no result"):
        Benchmark(benchmark.tasks, partial, benchmark.small.id, benchmark.router)
