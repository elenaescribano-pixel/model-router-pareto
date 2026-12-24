"""Application factory: API, CORS and the static dashboard."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import router as api_router
from app.db import make_engine, read_benchmark, seed
from app.settings import Settings, get_settings
from router.classifier import train_router
from router.engine import Benchmark

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = make_engine(settings.database_url)
        seed(engine)
        tasks, results = read_benchmark(engine)
        app.state.engine = engine
        app.state.benchmark = Benchmark(
            tasks, results, settings.small_model, train_router(), settings.frontier_model
        )
        yield
        engine.dispose()

    app = FastAPI(title="Model Router and Pareto Eval Harness", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    app.include_router(api_router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="dashboard")
    return app


app = create_app()
