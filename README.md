# AltSignal Intelligence

A local-first GenAI workbench for analysts tracking government demand, macro conditions,
and regulatory activity. It collects keyless US public data, builds reproducible sector
snapshots, evaluates a small PyTorch obligations forecast, retrieves regulatory evidence
with FAISS, and drafts cited research briefs with a local Ollama model.

No paid API or hosted LLM is required. The complete fixture-backed demonstration runs
offline on a laptop.

## What it demonstrates

- keyless adapters for USAspending, Federal Register, BLS, Treasury Fiscal Data, and the
  World Bank, with freshness, caveats, checksums, and bounded retry behavior;
- content-addressed raw-response storage and immutable snapshot lineage;
- a leakage-aware PyTorch forecasting evaluation against last-value and seasonal-naive
  baselines, with checkpoint hashes and optional MLflow tracking;
- LangChain structured tools, local FAISS retrieval, and Ollama-based brief generation;
- a deterministic verifier that rejects unsupported numbers, unknown citations,
  post-as-of evidence, prompt-injection-like source text, and investment-advice language;
- FastAPI, React/TypeScript, Recharts/Plotly, PostgreSQL, and an importable n8n workflow;
- a deterministic retrieval evaluation reporting Recall@k, MRR, and latency.

## Architecture

```text
React workbench ──► FastAPI application
                       ├── public-data adapters ──► immutable snapshots ──► PostgreSQL
                       ├── PyTorch evaluator ──► checkpoints / MLflow lineage
                       └── LangChain tools ──► FAISS evidence ──► Ollama ──► verifier

n8n (optional) ──► the same refresh / evaluate / brief HTTP interfaces
```

## Quick start

Requirements: Python 3.12, `uv`, Node.js, Docker Desktop, and optionally Ollama with
`llama3.1:8b`.

```powershell
Copy-Item .env.example .env
docker compose up -d postgres

cd backend
uv sync
uv run alembic upgrade head
$env:ALTSIGNAL_SOURCE_MODE = 'fixture'
$env:MODEL_PROVIDER = 'deterministic'
uv run uvicorn vichara_portfolio.main:app --port 8000
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173/altsignal`.

Run the complete offline acceptance flow:

```powershell
cd backend
$env:ALTSIGNAL_SOURCE_MODE = 'fixture'
uv run python scripts/altsignal_demo.py
uv run python scripts/altsignal_retrieval_eval.py
```

To use live public APIs, set `ALTSIGNAL_SOURCE_MODE=live` and
`EXTERNAL_NETWORK_ENABLED=true`. BLS access is locally capped to respect its unauthenticated
daily limit.

## Quality gates

```powershell
cd backend
uv run pytest
uv run ruff check src tests scripts
uv run mypy src scripts

cd ..\frontend
npm test -- --run
npm run build
npx playwright test
```

## Documentation

- [Product specification](docs/specs/2026-08-30-altsignal-product-spec.md)
- [Architecture and acceptance evidence](docs/architecture/altsignal.md)
- [n8n intelligence-cycle workflow](infra/n8n/altsignal-intelligence-cycle.json)

## Honest limitations

- This is an analyst research aid, not investment advice or a production forecasting
  service.
- Public datasets can be revised; historical evaluation should be interpreted as a
  portfolio demonstration unless vintages are independently archived and reviewed.
- The forecast models sector obligations rather than asset returns or security prices.
- Generated briefs are only released after deterministic validation, but the verifier is
  deliberately narrower than a general factual-entailment system.
- Live-source availability and latency are controlled by the upstream government services.
