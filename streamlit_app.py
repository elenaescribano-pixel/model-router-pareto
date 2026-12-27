"""Public sandbox UI for model-router-pareto, built to run on Streamlit Community Cloud.

Every number on the page is recomputed from the recorded benchmark in
`data/benchmark_results.json`. Replay grades the recorded outputs again with the same
deterministic graders as the FastAPI dashboard, and the policy engine computes quality,
cost and latency. No model is called, so the demo needs no API key and costs nothing.

The data helpers at the top do not import Streamlit, so the test suite can check them
without installing it. The UI runs only when Streamlit executes this file as a script.
"""

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.settings import Settings  # noqa: E402
from evals.dataset import load_tasks  # noqa: E402
from evals.runner import replay  # noqa: E402
from router import heuristic  # noqa: E402
from router.classifier import train_router  # noqa: E402
from router.engine import DEFAULT_THRESHOLD, Benchmark, Metrics  # noqa: E402

REPO_URL = "https://github.com/elenaescribano-pixel/model-router-pareto"
BANNER = (
    "Public Interactive Sandbox (Deterministic Replay, $0 API Cost"
    " | Frontier Tier = Assumed Ceiling)"
)
TAB_NAMES = [
    "Pareto Frontier",
    "Cost-of-Error Simulator",
    "Task & Grader Inspector",
    "Calibration & Methodology",
]
CATEGORY_LABELS = {
    "extraction": "Structured extraction",
    "sql_analysis": "SQL and data analysis",
    "support_triage": "Support triage",
    "policy_qa": "Policy and compliance QA",
}
SHARE_PRESETS = (0.2, 0.5, 0.7)
ALL = "All"


# Shared portfolio theme: warm cream canvas, soft peach cards and a tangerine accent.
THEME_CSS = """
<style>
:root {
  --theme-canvas: #FFFBF5;
  --theme-card: #FFF3E6;
  --theme-border: #F3E8DC;
  --theme-ink: #231F20;
  --theme-accent: #F97316;
  --theme-highlight: #FFF0E5;
}
[data-testid="stAppViewContainer"], [data-testid="stHeader"] {
  background-color: var(--theme-canvas);
  color: var(--theme-ink);
}
[data-testid="stSidebar"] {
  background-color: var(--theme-card);
}
.theme-pill {
  display: inline-block;
  margin: 0 0 0.6rem 0;
  padding: 0.25rem 0.85rem;
  border-radius: 999px;
  background: var(--theme-highlight);
  border: 1px solid #FBD3B5;
  color: #C2410C;
  font-size: 0.82rem;
  font-weight: 600;
  letter-spacing: 0.02em;
}
[data-testid="stMetric"] {
  background: var(--theme-card);
  border: 1px solid var(--theme-border);
  border-radius: 14px;
  padding: 0.9rem 1.1rem;
  box-shadow: 0 1px 2px rgba(249, 115, 22, 0.06);
}
[data-testid="stMetricValue"] {
  color: var(--theme-ink);
}
[data-testid="stAlertContainer"] {
  background: var(--theme-highlight);
  border: 1px solid #FBD3B5;
  border-radius: 999px;
  color: var(--theme-ink);
}
[data-testid="stTabs"] [role="tablist"] {
  gap: 0.4rem;
  border-bottom: 1px solid var(--theme-border);
}
[data-testid="stTab"] {
  border-radius: 999px 999px 0 0;
  padding: 0.35rem 0.95rem;
  color: var(--theme-ink);
}
[data-testid="stTab"]:hover {
  background: var(--theme-highlight);
  color: #C2410C;
}
[data-testid="stTab"][aria-selected="true"] {
  background: var(--theme-highlight);
  color: #C2410C;
  font-weight: 600;
  box-shadow: inset 0 -3px 0 var(--theme-accent);
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--theme-border);
  border-radius: 14px;
  overflow: hidden;
}
[data-testid="stButton"] button {
  border-radius: 14px;
  border: 1px solid #FBD3B5;
  background: var(--theme-card);
  color: var(--theme-ink);
}
[data-testid="stButton"] button:hover {
  border-color: var(--theme-accent);
  color: #C2410C;
  background: var(--theme-highlight);
}
[data-testid="stCode"], [data-testid="stCode"] pre {
  border-radius: 14px;
}
[data-testid="stMarkdownContainer"] a,
[data-testid="stMarkdownContainer"] a:visited {
  color: #C2410C;
  text-decoration-color: #FDBA8C;
}
</style>
"""

# Chart colours: the ML router carries the tangerine signature, the other policies stay warm neutrals.
CHART_BACKGROUND = "#FFFBF5"
CHART_GRID = "#F3E8DC"
ML_ROUTER_COLOR = "#F97316"
POLICY_CHART_COLORS = {
    "Always Frontier": "#A8958A",
    "Always Small": "#D9B99B",
    "Heuristic Router": "#8C6A55",
    "ML Confidence Router": ML_ROUTER_COLOR,
}


def policy_chart_color(label: str) -> str:
    """Colour for one policy label in the Pareto chart (labels may carry a suffix)."""
    for prefix, colour in POLICY_CHART_COLORS.items():
        if label.startswith(prefix):
            return colour
    return POLICY_CHART_COLORS["Always Frontier"]


def load_benchmark() -> Benchmark:
    """Same inputs as the API: tasks, re-graded replay, configured models and the trained router."""
    settings = Settings(_env_file=None)
    return Benchmark(
        load_tasks(),
        replay(),
        settings.small_model,
        train_router(),
        settings.frontier_model,
    )


def default_error_cost() -> float:
    return Settings(_env_file=None).error_cost_usd


def frontier_is_assumed(benchmark: Benchmark) -> bool:
    return benchmark.frontier.provenance == "assumed"


def category_label(category: str) -> str:
    return CATEGORY_LABELS.get(category, category)


def policy_rows(benchmark: Benchmark, threshold: float = DEFAULT_THRESHOLD) -> list[dict[str, Any]]:
    """One row per routing policy, formatted for the comparison table."""
    rows = []
    for policy in benchmark.policies(threshold):
        m = policy.metrics
        label = policy.label
        if policy.id == "always_frontier" and frontier_is_assumed(benchmark):
            label = f"{label} (assumed ceiling)"
        rows.append(
            {
                "Policy": label,
                "Tasks passed": f"{m.quality:.1%}",
                "95% interval": f"{m.quality_low:.0%} to {m.quality_high:.0%}",
                "Cost per 1k requests": f"${m.cost_per_1k:.2f}",
                "P95 latency": f"{m.p95_latency_ms / 1000:.1f} s",
                "To small model": f"{m.small_share:.1%}",
                "Pareto optimal": "Yes" if policy.on_frontier else "No",
            }
        )
    return rows


def chart_points(
    benchmark: Benchmark, threshold: float = DEFAULT_THRESHOLD
) -> list[dict[str, Any]]:
    return [
        {
            "Policy": row["Policy"],
            "Cost per 1k requests ($)": policy.metrics.cost_per_1k,
            "Tasks passed (%)": round(policy.metrics.quality * 100, 1),
            "P95 latency (s)": round(policy.metrics.p95_latency_ms / 1000, 1),
        }
        for row, policy in zip(
            policy_rows(benchmark, threshold), benchmark.policies(threshold), strict=True
        )
    ]


def small_weights(benchmark: Benchmark, policy_id: str, threshold: float) -> list[float]:
    n = len(benchmark.tasks)
    if policy_id == "always_frontier":
        return [0.0] * n
    if policy_id == "always_small":
        return [1.0] * n
    if policy_id == "heuristic":
        return benchmark.heuristic_weights()
    if policy_id == "ml_confidence":
        return benchmark.ml_weights(threshold)
    raise ValueError(f"Unknown policy {policy_id}")


def effective_cost(metrics: Metrics, error_cost: float, volume: int) -> dict[str, float]:
    """Model spend plus the cost of wrong answers, for a given request volume."""
    model_cost = metrics.cost_per_1k / 1_000 * volume
    failures = (1 - metrics.quality) * volume
    error_total = failures * error_cost
    return {
        "model_cost": model_cost,
        "failures": failures,
        "error_cost": error_total,
        "total": model_cost + error_total,
    }


def cost_of_error_rows(
    benchmark: Benchmark, error_cost: float, volume: int, threshold: float = DEFAULT_THRESHOLD
) -> list[dict[str, Any]]:
    rows = []
    computed = []
    for policy, display in zip(
        benchmark.policies(threshold), policy_rows(benchmark, threshold), strict=True
    ):
        parts = effective_cost(policy.metrics, error_cost, volume)
        computed.append((policy, display, parts))
    best = min(parts["total"] for _, _, parts in computed)
    for policy, display, parts in computed:
        rows.append(
            {
                "Policy": display["Policy"],
                "Tasks passed": f"{policy.metrics.quality:.1%}",
                "Expected failures": f"{parts['failures']:,.0f}",
                "Model cost": f"${parts['model_cost']:,.2f}",
                "Cost of errors": f"${parts['error_cost']:,.2f}",
                "Total effective cost": f"${parts['total']:,.2f}",
                "Lowest total": "Yes" if abs(parts["total"] - best) < 1e-9 else "",
            }
        )
    return rows


def share_rows(benchmark: Benchmark, share: float) -> list[dict[str, Any]]:
    """Same share of traffic to the small model, picked at random or by router confidence."""
    sim = benchmark.simulate(share)
    labels = {"random": "At random", "guided": "By router confidence"}
    return [
        {
            "How the traffic is picked": labels[name],
            "Tasks passed": f"{m.quality:.1%}",
            "Cost per 1k requests": f"${m.cost_per_1k:.2f}",
            "P95 latency": f"{m.p95_latency_ms / 1000:.1f} s",
        }
        for name, m in sim.items()
    ]


def task_rows(
    benchmark: Benchmark,
    threshold: float = DEFAULT_THRESHOLD,
    category: str = ALL,
    policy_id: str = ALL,
    outcome: str = ALL,
) -> list[dict[str, Any]]:
    """One row per benchmark task with grader verdicts, confidence and routing decisions."""
    ml = benchmark.ml_weights(threshold)
    heur = benchmark.heuristic_weights()
    rows = []
    for index, task in enumerate(benchmark.tasks):
        small = benchmark.results[benchmark.small.id, task.id]
        frontier = benchmark.results[benchmark.frontier.id, task.id]
        ml_small = bool(ml[index])
        heur_small = bool(heur[index])
        ml_passed = small.passed if ml_small else frontier.passed
        heur_passed = small.passed if heur_small else frontier.passed
        rows.append(
            {
                "Task": task.id,
                "Title": task.title,
                "Category": category_label(task.category),
                "_category": task.category,
                "Heuristic complexity": heuristic.complexity(task.prompt)[0],
                "Small model grader": "Pass" if small.passed else "Fail",
                "Frontier grader": "Pass (assumed)"
                if frontier.passed and frontier_is_assumed(benchmark)
                else ("Pass" if frontier.passed else "Fail"),
                "Small-model confidence": round(benchmark.confidence[task.id], 3),
                "ML router sends to": "Small" if ml_small else "Frontier",
                "ML router result": "Pass" if ml_passed else "Fail",
                "Heuristic sends to": "Small" if heur_small else "Frontier",
                "Heuristic result": "Pass" if heur_passed else "Fail",
                "Small model cost": f"${small.cost_usd:.5f}",
                "Frontier cost": f"${frontier.cost_usd:.5f}",
                "_small_passed": small.passed,
                "_ml_passed": ml_passed,
                "_heur_passed": heur_passed,
                "_frontier_passed": frontier.passed,
            }
        )
    if category != ALL:
        rows = [row for row in rows if row["_category"] == category]
    if policy_id != ALL and outcome != ALL:
        key = {
            "always_small": "_small_passed",
            "always_frontier": "_frontier_passed",
            "ml_confidence": "_ml_passed",
            "heuristic": "_heur_passed",
        }[policy_id]
        want = outcome == "Pass"
        rows = [row for row in rows if row[key] is want]
    return rows


def calibration_rows(benchmark: Benchmark) -> list[dict[str, Any]]:
    scores = benchmark.router.scores
    chosen = scores[benchmark.router.name]
    return [
        {
            "Estimate": "Cross-validation on familiar templates (near-duplicates share a fold)",
            "ROC AUC": f"{chosen['familiar_roc_auc']:.2f}",
            "What it measures": "Optimistic: the router can recognise templates it has seen.",
        },
        {
            "Estimate": "Benchmark tasks (40 tasks the router never saw)",
            "ROC AUC": f"{benchmark.router_holdout_auc():.2f}",
            "What it measures": "How well confidence ranks the small model's real passes and failures.",
        },
        {
            "Estimate": "Cross-validation with whole templates held out",
            "ROC AUC": f"{chosen['unseen_roc_auc']:.2f}",
            "What it measures": "Unseen request types, closest to new production traffic. Below 0.50 is worse than chance.",
        },
    ]


def candidate_rows(benchmark: Benchmark) -> list[dict[str, Any]]:
    rows = []
    for name, s in benchmark.router.scores.items():
        rows.append(
            {
                "Candidate": name,
                "Selected": "Yes" if name == benchmark.router.name else "No",
                "Familiar ROC AUC": f"{s['familiar_roc_auc']:.3f}",
                "Unseen ROC AUC": f"{s['unseen_roc_auc']:.3f}",
                "Familiar Brier": f"{s['familiar_brier']:.3f}",
                "Unseen Brier": f"{s['unseen_brier']:.3f}",
            }
        )
    return rows


def _render() -> None:
    import altair as alt
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="Model Router Pareto Sandbox", layout="wide")

    @st.cache_resource(show_spinner="Replaying the recorded benchmark and training the router...")
    def cached_benchmark() -> Benchmark:
        return load_benchmark()

    benchmark = cached_benchmark()
    assumed = frontier_is_assumed(benchmark)
    n_tasks = len(benchmark.tasks)

    st.markdown(THEME_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="theme-pill">&#10022; Portfolio demo &#183; Model routing lab</div>',
        unsafe_allow_html=True,
    )
    st.info(BANNER)
    st.title("Model Router and Pareto Eval Harness")
    st.markdown(
        "Which requests need an expensive language model, and which can go to a small one? "
        f"Four routing policies are scored on **{n_tasks} enterprise tasks** for quality, cost "
        "and P95 latency. Every number is recomputed from the recorded benchmark with the same "
        "deterministic graders as the repository."
    )
    links = f"[GitHub repository]({REPO_URL}) | [One-page case study]({REPO_URL}/blob/main/docs/case_study.md)"
    st.markdown(links)
    if assumed:
        st.warning(
            "The small model (Qwen2.5 1.5B) is **measured**. The frontier tier is an "
            "**assumed ceiling** (`frontier_is_assumed: true`): reference answers, so its 100% "
            "pass rate is true by construction. Router rows inherit this assumption, and the "
            "break-even figures are lower bounds until a live frontier run replaces the ceiling."
        )

    tab_pareto, tab_cost, tab_tasks, tab_calibration = st.tabs(TAB_NAMES)

    with tab_pareto:
        st.subheader("Quality, cost and latency by routing policy")
        threshold = st.slider(
            "ML router threshold: a task goes to the small model when its confidence is at or above",
            min_value=0.0,
            max_value=1.0,
            value=float(DEFAULT_THRESHOLD),
            step=0.01,
            key="pareto_threshold",
        )
        policies = benchmark.policies(threshold)
        by_id = {policy.id: policy for policy in policies}
        ml = by_id["ml_confidence"].metrics
        frontier = by_id["always_frontier"].metrics
        small = by_id["always_small"].metrics
        break_even = benchmark.break_even_error_cost()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Benchmark tasks", n_tasks)
        k2.metric(
            "ML router pass rate",
            f"{ml.quality:.1%}",
            help=f"At threshold {threshold:.2f}. Always Frontier is {frontier.quality:.0%}"
            + (" by assumption." if assumed else "."),
        )
        k3.metric(
            "ML router cost per 1k",
            f"${ml.cost_per_1k:.2f}",
            delta=f"${ml.cost_per_1k - frontier.cost_per_1k:.2f} vs Always Frontier",
            delta_color="inverse",
        )
        k4.metric(
            "Break-even cost per error",
            "n/a" if break_even is None else f"${break_even:.5f}",
            help="Above this cost per wrong answer, Always Frontier beats Always Small on total cost.",
        )

        st.dataframe(
            pd.DataFrame(policy_rows(benchmark, threshold)), hide_index=True, width="stretch"
        )

        points = pd.DataFrame(chart_points(benchmark, threshold))
        chart = (
            alt.Chart(points)
            .mark_circle(opacity=0.85)
            .encode(
                x=alt.X(
                    "Cost per 1k requests ($):Q",
                    title="Cost per 1,000 requests (USD)",
                    scale=alt.Scale(zero=False, padding=30),
                ),
                y=alt.Y(
                    "Tasks passed (%):Q",
                    title="Tasks passed (%)",
                    scale=alt.Scale(zero=False, padding=30),
                ),
                size=alt.Size("P95 latency (s):Q", title="P95 latency (s)"),
                color=alt.Color(
                    "Policy:N",
                    title="Policy",
                    scale=alt.Scale(
                        domain=list(points["Policy"]),
                        range=[policy_chart_color(label) for label in points["Policy"]],
                    ),
                ),
                tooltip=list(points.columns),
            )
            .properties(
                height=420, title="Quality vs cost per 1k requests (up and to the left is better)"
            )
            .configure(background=CHART_BACKGROUND)
            .configure_view(stroke=CHART_GRID)
            .configure_axis(gridColor=CHART_GRID, domainColor=CHART_GRID)
            .interactive()
        )
        st.altair_chart(chart, width="stretch")
        st.caption(
            f"Always Small passes {small.quality:.1%} at ${small.cost_per_1k:.2f} per 1,000 requests. "
            "Bubble size is P95 latency. Laptop latency is not server latency, so compare P95 only "
            "within this benchmark."
        )

    with tab_cost:
        st.subheader("Total cost = model cost + wrong answers x cost of one error")
        st.markdown(
            "Move the sliders to see which policy is cheapest once mistakes have a price. "
            "The ML router uses the threshold chosen in the Pareto Frontier tab."
        )
        c1, c2 = st.columns(2)
        error_cost = c1.slider(
            "Cost of one wrong answer (USD)",
            min_value=0.0,
            max_value=0.10,
            value=float(default_error_cost()),
            step=0.0005,
            format="%.4f",
            key="error_cost",
        )
        volume = c2.slider(
            "Request volume",
            min_value=1_000,
            max_value=1_000_000,
            value=100_000,
            step=1_000,
            key="volume",
        )
        break_even = benchmark.break_even_error_cost()
        if break_even is not None:
            verdict = (
                "Always Small is cheaper on total cost."
                if error_cost < break_even
                else "Always Frontier is cheaper than Always Small on total cost."
            )
            st.markdown(
                f"**Break-even: ${break_even:.5f} per task.** At ${error_cost:.4f} per wrong "
                f"answer, {verdict}"
                + (
                    " Lower bound, because the frontier tier is an assumed ceiling."
                    if assumed
                    else ""
                )
            )
        st.dataframe(
            pd.DataFrame(cost_of_error_rows(benchmark, error_cost, volume, threshold)),
            hide_index=True,
            width="stretch",
        )
        rec = benchmark.recommended_threshold(error_cost)
        rec_metrics = benchmark.evaluate(benchmark.ml_weights(rec))
        st.caption(
            f"Recommended ML threshold at ${error_cost:.4f} per error: {rec:.2f}. It sends "
            f"{rec_metrics.small_share:.1%} of tasks to the small model and passes {rec_metrics.quality:.1%}."
        )

        st.markdown("#### Sensitivity: share of traffic sent to the small model")
        preset_cols = st.columns(len(SHARE_PRESETS))
        for column, preset in zip(preset_cols, SHARE_PRESETS, strict=True):
            if column.button(f"{preset:.0%} to small model", key=f"preset_{preset}"):
                st.session_state["share"] = int(preset * 100)
        share_pct = st.slider(
            "Share of traffic to the small model (%)",
            min_value=0,
            max_value=100,
            value=70,
            step=5,
            key="share",
        )
        st.dataframe(
            pd.DataFrame(share_rows(benchmark, share_pct / 100)), hide_index=True, width="stretch"
        )
        st.caption(
            "Same share, two ways to choose it: at random, or the requests the ML router is most "
            "confident about. With 40 tasks, gaps of a few points are indicative, not proven."
        )

    with tab_tasks:
        st.subheader(f"All {n_tasks} benchmark tasks, graded by code")
        f1, f2, f3, f4 = st.columns(4)
        categories = list(dict.fromkeys(task.category for task in benchmark.tasks))
        category = f1.selectbox(
            "Category",
            [ALL, *categories],
            format_func=lambda value: value if value == ALL else category_label(value),
            key="task_category",
        )
        policy_options = {
            ALL: ALL,
            "always_small": "Always Small",
            "always_frontier": "Always Frontier",
            "heuristic": "Heuristic Router",
            "ml_confidence": "ML Confidence Router",
        }
        policy_id = f2.selectbox(
            "Policy for outcome filter",
            list(policy_options),
            format_func=policy_options.get,
            key="task_policy",
        )
        outcome = f3.selectbox("Outcome", [ALL, "Pass", "Fail"], key="task_outcome")
        complexities = sorted({heuristic.complexity(task.prompt)[0] for task in benchmark.tasks})
        complexity = f4.selectbox(
            "Heuristic complexity score",
            [ALL, *complexities],
            key="task_complexity",
            help="Score from the hand-written heuristic rules. It is a proxy, not a human difficulty label.",
        )
        if policy_id == ALL and outcome != ALL:
            st.caption("Pick a policy to filter by pass or fail.")
        rows = task_rows(benchmark, threshold, category, policy_id, outcome)
        if complexity != ALL:
            rows = [row for row in rows if row["Heuristic complexity"] == complexity]
        visible = [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]
        st.markdown(f"**{len(visible)} of {n_tasks} tasks** (ML router threshold {threshold:.2f})")
        st.dataframe(pd.DataFrame(visible), hide_index=True, width="stretch")

        if rows:
            chosen_id = st.selectbox(
                "Inspect one task", [row["Task"] for row in rows], key="task_detail"
            )
            task = next(t for t in benchmark.tasks if t.id == chosen_id)
            small_result = benchmark.results[benchmark.small.id, task.id]
            frontier_result = benchmark.results[benchmark.frontier.id, task.id]
            st.markdown(f"**{task.id}: {task.title}** ({category_label(task.category)})")
            st.code(task.prompt, language="text")
            d1, d2 = st.columns(2)
            with d1:
                st.markdown(
                    f"**Small model:** {'Pass' if small_result.passed else 'Fail'}"
                    f" | score {small_result.score:.2f} | {small_result.reason}"
                )
                st.code(small_result.output, language="text")
            with d2:
                frontier_name = "Frontier (assumed ceiling)" if assumed else "Frontier"
                st.markdown(
                    f"**{frontier_name}:** {'Pass' if frontier_result.passed else 'Fail'}"
                    f" | score {frontier_result.score:.2f} | {frontier_result.reason}"
                )
                st.code(frontier_result.output, language="text")

    with tab_calibration:
        st.subheader("Can the router tell which tasks the small model will solve?")
        st.markdown(
            f"The ML router is a **{benchmark.router.name}** classifier trained on "
            f"**{benchmark.router.training_size} separate tasks**, never on the benchmark. "
            "ROC AUC of 0.50 is chance."
        )
        st.dataframe(pd.DataFrame(calibration_rows(benchmark)), hide_index=True, width="stretch")
        st.markdown("#### Candidate models (selection used the unseen-template Brier score)")
        st.dataframe(pd.DataFrame(candidate_rows(benchmark)), hide_index=True, width="stretch")

        error_cost = default_error_cost()
        rec = benchmark.recommended_threshold(error_cost)
        sent = benchmark.evaluate(benchmark.ml_weights(rec)).small_share * n_tasks
        st.markdown(
            f"**Recommended threshold: {rec:.2f}** at the default ${error_cost:.2f} per wrong "
            f"answer. It sends {sent:.0f} of the {n_tasks} tasks to the small model."
        )

        st.markdown("#### Measured vs assumed")
        st.markdown(
            "- **Small model: measured.** Qwen2.5 1.5B ran locally. Its recorded answers are "
            "re-graded on every load. Its cost assumes $0.50 per machine hour with no batching.\n"
            "- **Frontier model: assumed** (`frontier_is_assumed: true`). No frontier model has "
            "been called yet. This tier is a ceiling built from reference answers, priced at "
            "$2 / $10 per million input / output tokens, with latency from a fixed formula. "
            "Its 100% pass rate is true by construction, and the router rows inherit it.\n"
            "- **Graders are code, not another model.** SQL runs on a read-only fixture database "
            "and is compared by result set; JSON is checked field by field.\n"
            "- **Sample size.** 40 tasks give wide intervals, so read small differences as noise."
        )
        st.markdown(f"Source code, tests and CI: [{REPO_URL}]({REPO_URL})")


if __name__ == "__main__":
    _render()
