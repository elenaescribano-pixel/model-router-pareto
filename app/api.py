"""HTTP API. Every number the dashboard shows comes from these endpoints."""

from dataclasses import asdict
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlmodel import Session, col, select

from app.db import Scenario, get_session
from app.settings import get_settings
from evals.clients import CeilingClient
from evals.models import CATALOGUE
from router import heuristic
from router.engine import DEFAULT_THRESHOLD, Benchmark, Metrics, wilson_interval

router = APIRouter(prefix="/api")


def get_benchmark(request: Request) -> Benchmark:
    return request.app.state.benchmark


BenchmarkDep = Annotated[Benchmark, Depends(get_benchmark)]
SessionDep = Annotated[Session, Depends(get_session)]
Share = Annotated[float, Query(ge=0, le=1)]


class PolicyOut(BaseModel):
    id: str
    label: str
    metrics: Metrics
    on_frontier: bool


class PoliciesOut(BaseModel):
    threshold: float
    policies: list[PolicyOut]


class SimulationOut(BaseModel):
    random: Metrics
    guided: Metrics


class RouteIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=8_000)
    threshold: float = Field(default=DEFAULT_THRESHOLD, ge=0, le=1)


class RouteOut(BaseModel):
    ml_target: str
    ml_confidence: float
    heuristic_target: str
    heuristic_score: int
    heuristic_signals: list[str]


class ScenarioIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    small_share: float = Field(ge=0, le=1)


class ScenarioOut(ScenarioIn):
    id: int
    created_at: datetime


@router.get("/summary")
def summary(benchmark: BenchmarkDep) -> dict[str, Any]:
    models = []
    for model_id in benchmark.model_ids:
        spec, rows = CATALOGUE[model_id], benchmark.rows(model_id)
        quality = sum(row.passed for row in rows) / len(rows)
        low, high = wilson_interval(quality, len(rows))
        models.append(
            {
                "id": spec.id,
                "label": spec.label,
                "tier": spec.tier,
                "provenance": spec.provenance,
                "price_note": spec.price_note,
                "quality": quality,
                "quality_low": round(low, 4),
                "quality_high": round(high, 4),
                "cost_per_1k": round(sum(row.cost_usd for row in rows) / len(rows) * 1_000, 4),
                "p95_latency_ms": sorted(row.latency_ms for row in rows)[
                    -(-95 * len(rows) // 100) - 1
                ],
            }
        )
    trained = benchmark.router
    error_cost = get_settings().error_cost_usd
    return {
        "tasks": len(benchmark.tasks),
        "small": benchmark.small.id,
        "frontier": benchmark.frontier.id,
        "frontier_is_assumed": benchmark.frontier.provenance == "assumed",
        "assumptions": {
            "first_token_ms": CeilingClient.FIRST_TOKEN_MS,
            "ms_per_token": CeilingClient.MS_PER_TOKEN,
            "reasoning_tokens": CeilingClient.REASONING_TOKENS,
        },
        "models": models,
        "categories": benchmark.by_category(),
        "break_even_error_cost": benchmark.break_even_error_cost(),
        "error_cost": error_cost,
        "recommended_threshold": benchmark.recommended_threshold(error_cost),
        "router": {
            "model": trained.name,
            "training_size": trained.training_size,
            "training_pass_rate": trained.training_pass_rate,
            "scores": trained.scores,
            "benchmark_roc_auc": benchmark.router_holdout_auc(),
        },
    }


@router.get("/policies")
def policies(benchmark: BenchmarkDep, threshold: Share = DEFAULT_THRESHOLD) -> PoliciesOut:
    rows = [PolicyOut(**asdict(policy)) for policy in benchmark.policies(threshold)]
    return PoliciesOut(threshold=threshold, policies=rows)


@router.get("/sweep")
def sweep(benchmark: BenchmarkDep) -> list[dict[str, Any]]:
    return benchmark.threshold_sweep()


@router.get("/simulate")
def simulate(benchmark: BenchmarkDep, small_share: Share = 0.7) -> SimulationOut:
    return SimulationOut(
        **{name: asdict(value) for name, value in benchmark.simulate(small_share).items()}
    )


@router.get("/tasks")
def tasks(
    benchmark: BenchmarkDep, category: str | None = None, only_failures: bool = False
) -> list[dict[str, Any]]:
    """Side-by-side answers. `only_failures` keeps tasks the small model got wrong."""
    rows = []
    for task in benchmark.tasks:
        small = benchmark.results[benchmark.small.id, task.id]
        frontier = benchmark.results[benchmark.frontier.id, task.id]
        if (category and task.category != category) or (only_failures and small.passed):
            continue
        rows.append(
            {
                "id": task.id,
                "category": task.category,
                "title": task.title,
                "prompt": task.prompt,
                "confidence": round(benchmark.confidence[task.id], 3),
                "small": small.model_dump() | {"cost_usd": small.cost_usd},
                "frontier": frontier.model_dump() | {"cost_usd": frontier.cost_usd},
            }
        )
    return rows


@router.post("/route")
def route(body: RouteIn, benchmark: BenchmarkDep) -> RouteOut:
    """Show where a prompt would go. No model is called."""
    confidence = benchmark.router.confidence([body.prompt])[0]
    score, signals = heuristic.complexity(body.prompt)
    small, frontier = benchmark.small.id, benchmark.frontier.id
    return RouteOut(
        ml_target=small if confidence >= body.threshold else frontier,
        ml_confidence=round(confidence, 3),
        heuristic_target=small if score < heuristic.CUTOFF else frontier,
        heuristic_score=score,
        heuristic_signals=signals,
    )


@router.get("/scenarios")
def list_scenarios(session: SessionDep) -> list[ScenarioOut]:
    rows = session.exec(select(Scenario).order_by(col(Scenario.id).desc()).limit(50)).all()
    return [ScenarioOut.model_validate(row.model_dump()) for row in rows]


@router.post("/scenarios", status_code=201)
def create_scenario(body: ScenarioIn, session: SessionDep) -> ScenarioOut:
    row = Scenario(name=body.name, small_share=body.small_share)
    session.add(row)
    session.commit()
    session.refresh(row)
    return ScenarioOut.model_validate(row.model_dump())


@router.delete("/scenarios/{scenario_id}", status_code=204)
def delete_scenario(scenario_id: int, session: SessionDep) -> None:
    row = session.get(Scenario, scenario_id)
    if row is None:
        raise HTTPException(404, "Scenario not found")
    session.delete(row)
    session.commit()
