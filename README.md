# Model Router and Pareto Eval Harness

[![CI](https://github.com/elenaescribano-pixel/model-router-pareto/actions/workflows/ci.yml/badge.svg)](https://github.com/elenaescribano-pixel/model-router-pareto/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-F97316)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-F97316)](.python-version)
[![Demo: Streamlit](https://img.shields.io/badge/demo-Streamlit-F97316)](#run-the-interactive-streamlit-demo)

Which requests need an expensive language model, and which can go to a small one?
This project measures four routing policies on 40 enterprise tasks and shows the tradeoff between quality, cost and P95 latency.

**Problem.** Sending every request to a frontier model is simple but costly. Sending everything to a small model is cheap until its mistakes reach a customer. A router only pays off if it can tell the two kinds of request apart, so this project tests whether it can.

## My Role & Key Decisions

Individual project by Elena Escribano Arranz. I designed the benchmark and the four routing policies, wrote the deterministic graders, the model adapters, the FastAPI and SQLModel service, the dashboard, the test suite and the CI workflow, and ran the small model locally to record its real answers.

Key decisions:

1. **Frame routing as a business tradeoff, not a model contest.** Each policy is compared on quality, cost per 1,000 requests and P95 latency, and the dashboard lets a reviewer change the confidence threshold to see where routing stops paying off.
2. **Grade with code, not with another model.** SQL is executed on a read-only fixture database and compared by result set, and JSON is checked field by field, so every grade is reproducible.
3. **Keep the router away from the test set.** The classifier trains on 140 separate tasks and model selection holds out whole templates, after an early version scored ROC AUC 0.92 in cross-validation but only 0.54 on the benchmark.
4. **Label assumptions instead of hiding them.** The small model is measured; the frontier tier is an assumed ceiling (`frontier_is_assumed`), so its 100% pass rate is true by construction and the break-even figures are lower bounds until a live frontier run replaces it.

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

## Run the Interactive Streamlit Demo

A Streamlit version of the dashboard replays the same recorded benchmark with no API key and no database. It has four tabs: the Pareto frontier, a cost-of-error simulator, a task and grader inspector, and the router calibration.

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

`requirements.txt` is the dependency list used to deploy this demo on Streamlit Community Cloud (Python 3.12).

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

## Directory Structure

```text
model-router-pareto/
├── app/
│   ├── main.py                 # Application factory: API, CORS and static dashboard
│   ├── api.py                  # HTTP endpoints behind every dashboard number
│   ├── db.py                   # SQLModel tables and access for SQLite and PostgreSQL
│   ├── settings.py             # Runtime configuration from environment variables
│   └── static/                 # Dashboard (HTML, CSS, JavaScript)
├── router/
│   ├── classifier.py           # ML confidence router (TF-IDF + classical classifier)
│   ├── heuristic.py            # Hand-written complexity rules, fixed before seeing results
│   └── engine.py               # Policy evaluation: quality, cost and latency
├── evals/
│   ├── runner.py               # Replay and live benchmark runner
│   ├── graders.py              # Deterministic graders (SQL result sets, JSON fields)
│   ├── clients.py              # One adapter per model provider
│   ├── models.py               # Model catalogue and cost model
│   ├── dataset.py              # Task schema and loading
│   ├── training_tasks.py       # Generates the 140 separate router training tasks
│   └── report.py               # Prints the README results table
├── data/
│   ├── eval_tasks.jsonl        # 40 benchmark tasks
│   ├── benchmark_results.json  # Recorded outputs, timings and provenance
│   ├── router_train_*.json*    # Router training tasks and small-model labels
│   └── fixtures/shop.sql       # Read-only database used by the SQL grader
├── tests/                      # pytest suite (graders, router, runner, API, docs, text style)
├── docs/case_study.md          # One-page case study
├── .github/workflows/ci.yml    # Lint, tests, replay benchmark, PostgreSQL and Docker checks
├── Dockerfile                  # Non-root container image
└── docker-compose.yml          # Local run with optional PostgreSQL
```

## Learnings & Tradeoffs

- **Cross-validation can flatter a router.** Shared templates across folds made the classifier look strong (ROC AUC 0.92) until the benchmark exposed template memorisation (0.54). Holding out whole templates is now the default for model selection.
- **Silent failures cost more than visible ones.** The small model wrote a plausible SQL query that silently dropped a customer, and read a European amount as a value 1,000 times smaller. Outputs that code can check are the safest place to start routing.
- **An assumed ceiling is useful only if it is labelled.** Using reference answers for the frontier tier makes the comparison reproducible without an API key, but it sets an upper bound, so the README and case study state it explicitly.
- **Small benchmarks give wide intervals.** With 40 tasks, differences of a few points are noise, so results are reported with 95% intervals and indicative language.
- **Laptop latency is not server latency.** The measured small model ran on an Apple M2 laptop, so P95 should only be compared between runs on similar hardware.

## License

MIT License. See [LICENSE](LICENSE).

More detail: [one-page case study](docs/case_study.md).
