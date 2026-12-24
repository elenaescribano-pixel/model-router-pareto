"""Tests for the Streamlit sandbox.

The helper tests always run. The AppTest checks need Streamlit, which the CI workflow does
not install (it runs "uv sync --locked"), so they skip there and run in an environment
built from requirements.txt.
"""

import pytest

import streamlit_app
from router.engine import DEFAULT_THRESHOLD


@pytest.fixture(scope="module")
def bench():
    return streamlit_app.load_benchmark()


def test_policy_rows_match_the_readme_results(bench):
    rows = streamlit_app.policy_rows(bench, DEFAULT_THRESHOLD)
    assert [row["Policy"] for row in rows] == [
        "Always Frontier (assumed ceiling)",
        "Always Small",
        "Heuristic Router",
        "ML Confidence Router",
    ]
    assert [row["Tasks passed"] for row in rows] == ["100.0%", "42.5%", "52.5%", "80.0%"]
    assert [row["Cost per 1k requests"] for row in rows] == ["$1.99", "$0.52", "$0.79", "$1.34"]
    assert [row["P95 latency"] for row in rows] == ["3.2 s", "8.3 s", "6.2 s", "8.1 s"]


def test_frontier_tier_is_labelled_as_assumed(bench):
    assert streamlit_app.frontier_is_assumed(bench)
    assert "Frontier Tier = Assumed Ceiling" in streamlit_app.BANNER


def test_break_even_matches_the_documented_value(bench):
    assert f"{bench.break_even_error_cost():.5f}" == "0.00255"


def test_cost_of_error_adds_failures_times_error_cost(bench):
    rows = streamlit_app.cost_of_error_rows(bench, 0.05, 100_000)
    totals = {row["Policy"]: row["Total effective cost"] for row in rows}
    assert totals["Always Frontier (assumed ceiling)"] == "$198.78"
    # 57.5% failures x 100,000 x $0.05 = $2,875.00, plus $52.18 of model cost.
    assert totals["Always Small"] == "$2,927.18"
    cheapest = [row["Policy"] for row in rows if row["Lowest total"] == "Yes"]
    assert cheapest == ["Always Frontier (assumed ceiling)"]

    free_errors = streamlit_app.cost_of_error_rows(bench, 0.0, 100_000)
    assert [row["Policy"] for row in free_errors if row["Lowest total"] == "Yes"] == [
        "Always Small"
    ]


def test_share_rows_match_the_case_study(bench):
    rows = streamlit_app.share_rows(bench, 0.7)
    assert rows[0]["Tasks passed"] == "59.8%"
    assert rows[1]["Tasks passed"] == "70.0%"


def test_task_rows_cover_all_tasks_and_filter(bench):
    rows = streamlit_app.task_rows(bench)
    assert len(rows) == 40
    assert sum(row["_small_passed"] for row in rows) == 17
    sql_small_failures = streamlit_app.task_rows(
        bench, category="sql_analysis", policy_id="always_small", outcome="Fail"
    )
    assert len(sql_small_failures) == 6
    assert all(row["_category"] == "sql_analysis" for row in sql_small_failures)


def test_calibration_rows_report_the_three_auc_estimates(bench):
    assert [row["ROC AUC"] for row in streamlit_app.calibration_rows(bench)] == [
        "0.92",
        "0.69",
        "0.38",
    ]
    assert f"{bench.recommended_threshold(streamlit_app.default_error_cost()):.2f}" == "0.97"


def _app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    path = streamlit_app.ROOT / "streamlit_app.py"
    return AppTest.from_file(str(path), default_timeout=120).run()


def _texts(at) -> str:
    parts = [element.value for element in [*at.markdown, *at.caption, *at.info, *at.warning]]
    return "\n".join(str(part) for part in parts)


def test_streamlit_app_renders_four_tabs_without_exceptions():
    at = _app()
    assert not at.exception
    assert [tab.label for tab in at.tabs] == streamlit_app.TAB_NAMES
    assert streamlit_app.BANNER in [element.value for element in at.info]
    assert "frontier_is_assumed: true" in "\n".join(w.value for w in at.warning)


def test_streamlit_app_shows_real_policy_numbers():
    at = _app()
    table = at.dataframe[0].value
    assert list(table["Tasks passed"]) == ["100.0%", "42.5%", "52.5%", "80.0%"]
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Benchmark tasks"] == "40"
    assert metrics["ML router pass rate"] == "80.0%"
    assert metrics["Break-even cost per error"] == "$0.00255"
    assert len(at.get("vega_lite_chart")) == 1


def test_streamlit_threshold_slider_changes_the_ml_router():
    at = _app()
    at.slider(key="pareto_threshold").set_value(0.97).run()
    assert not at.exception
    table = at.dataframe[0].value
    ml_row = table[table["Policy"] == "ML Confidence Router"].iloc[0]
    assert ml_row["To small model"] == "10.0%"


def test_streamlit_cost_simulator_and_share_presets():
    at = _app()
    at.slider(key="error_cost").set_value(0.0).run()
    assert not at.exception
    cost_table = at.dataframe[1].value
    cheapest = list(cost_table[cost_table["Lowest total"] == "Yes"]["Policy"])
    assert cheapest == ["Always Small"]

    at.button(key="preset_0.2").click().run()
    assert not at.exception
    assert at.slider(key="share").value == 20
    share_table = at.dataframe[2].value
    assert list(share_table["Tasks passed"]) == ["88.5%", "87.5%"]


def test_streamlit_task_filters_and_calibration_text():
    at = _app()
    at.selectbox(key="task_category").select("sql_analysis").run()
    at.selectbox(key="task_policy").select("always_small").run()
    at.selectbox(key="task_outcome").select("Fail").run()
    assert not at.exception
    task_table = at.dataframe[3].value
    assert len(task_table) == 6
    text = _texts(at)
    assert "6 of 40 tasks" in text
    assert "Recommended threshold: 0.97" in text
    assert "sends 4 of the 40 tasks" in text
