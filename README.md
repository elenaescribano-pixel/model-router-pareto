# Model Router and Pareto Eval Harness

Which requests need an expensive language model, and which can go to a small one?
This project measures four routing policies on 40 enterprise tasks and shows the tradeoff between quality, cost and P95 latency.

**Problem.** Sending every request to a frontier model is simple but costly. Sending everything to a small model is cheap until its mistakes reach a customer. A router only pays off if it can tell the two kinds of request apart, so this project tests whether it can.

## Results

40 tasks, graded by code. Default ML threshold: 0.50.

| Policy | Tasks passed | 95% interval | Cost per 1k requests | P95 latency | To small model |
|---|---:|---:|---:|---:|---:|
| Always Frontier | 100.0% | 91% to 100% | $1.99 | 3.2 s | 0.0% |
| Always Small | 42.5% | 29% to 58% | $0.52 | 8.3 s | 100.0% |
| Heuristic Router | 52.5% | 38% to 67% | $0.79 | 6.2 s | 82.5% |
| ML Confidence Router | 80.0% | 65% to 90% | $1.34 | 8.1 s | 47.5% |

**What is measured and what is assumed**
- **Small model: measured.** Qwen2.5 1.5B ran on an Apple M2 laptop. Its answers and timings are in `data/benchmark_results.json`. Its cost assumes $0.50 per machine hour with no batching.
- **Frontier model: assumed.** No frontier model has been called yet. This row is a ceiling: reference answers, priced at $2 / $10 per million input / output tokens, with latency from a fixed formula in `evals/clients.py`. Its 100% is true by construction. The two router rows inherit this assumption.

One live run replaces the ceiling (see below).

## Architecture

```mermaid
flowchart LR
  T[40 eval tasks] --> R[Runner: live or replay]
  M[Model adapters] --> R
  R --> G[Deterministic graders] --> J[(benchmark_results.json)]
  L[140 separate training tasks] --> C[TF-IDF classifier]
  J --> E[Policy engine]
  C --> E
  H[Heuristic rules] --> E
  E --> A[FastAPI and SQLModel] --> D[Dashboard]
```

## Run it

No API key or login is needed.

```bash
uv sync
uv run pytest
uv run uvicorn app.main:app
```

Open http://localhost:8000. With Docker: `docker compose up`.

## Run live models

```bash
uv sync --all-extras
export ANTHROPIC_API_KEY=...
uv run python -m evals.runner --mode live --model claude-sonnet-5-6
```

Other models: `claude-haiku-5-5`, `mistral-small`, `openai-compatible` (any local server) and `qwen2.5-1.5b-local`. A measured frontier model replaces the ceiling automatically. After a live run, `uv run python -m evals.report` prints the new table for this README.

## Design choices

- **Graders are code, not another model.** SQL is executed on a read-only fixture database and compared by result set. JSON is checked field by field, including types.
- **Replay grades again.** It never trusts stored grades, so a grader change shows up in the tests.
- **The router never trains on benchmark tasks.** Its 140 training tasks have their own templates, labelled by running the small model on them.
- **Classifier choice uses unseen templates.** Logistic Regression and Gradient Boosting are compared with whole templates held out.

## Limits

- 40 tasks give wide intervals. Read differences of a few points as noise.
- The ML router ranks benchmark tasks with a ROC AUC of 0.69, where 0.50 is chance. On held-out training templates it scores 0.38, so it needs real traffic before production use.
- Laptop latency is not server latency, so compare P95 only between runs on similar hardware.

More detail: [one-page case study](docs/case_study.md).
