# AltSignal Intelligence

**A research workbench for government demand, macro conditions and regulatory activity — where a
brief is not released until a deterministic verifier clears it.**

It collects keyless US public data, builds reproducible sector snapshots with immutable lineage,
evaluates a leakage-aware PyTorch forecast against real baselines, retrieves regulatory evidence
with FAISS, and drafts cited briefs with a local Ollama model. No paid API, no hosted LLM. The
complete fixture-backed demonstration runs offline on a laptop.

[![CI](https://github.com/Lekh007/altsignal-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/Lekh007/altsignal-intelligence/actions/workflows/ci.yml)

## The release gate

The distinctive part is what the system refuses to publish. Before any generated brief is
released, a deterministic verifier — Python, not a prompt instruction — rejects it for any of:

| Rejection | Why it matters |
|---|---|
| A number not supported by tool evidence | the model narrates; it never computes |
| A citation to an unknown source | no claim ships unsourced |
| Evidence dated **after** the snapshot's as-of date | look-ahead leakage, the classic silent failure in any backtested signal |
| Prompt-injection-like text in a retrieved source | retrieved text is untrusted data, never instructions |
| Investment-advice phrasing | this is a research aid, and the boundary is enforced rather than disclaimed |

The third row is the one most demos get wrong. A snapshot has an as-of date, and evidence
published after it cannot be used to explain it — enforced mechanically, not by convention.

## Forecasting that doesn't cheat

The PyTorch obligations forecast is evaluated **walk-forward** against two honest baselines —
last-value and seasonal-naive — with MAE, RMSE and directional accuracy, plus checkpoint hashes
and optional MLflow lineage. Beating a last-value baseline is the minimum bar a forecast has to
clear to mean anything, and most portfolio forecasting demos never state whether they do.

The model forecasts **sector obligations**, not asset returns or security prices.

## Keyless public data, with provenance

Five adapters — USAspending, Federal Register, BLS, Treasury Fiscal Data, World Bank — each with
freshness metadata, documented caveats, checksums and bounded retry. Raw responses are
content-addressed and snapshots are immutable, so a result can be traced back to the exact bytes
that produced it. BLS access is locally capped to respect its unauthenticated daily limit.

## Architecture

```text
React workbench ──► FastAPI application
                       ├── public-data adapters ──► immutable snapshots ──► PostgreSQL
                       ├── PyTorch evaluator ──► checkpoints / MLflow lineage
                       └── LangChain tools ──► FAISS evidence ──► Ollama ──► verifier

n8n (optional) ──► the same refresh / evaluate / brief HTTP interfaces
```

## Run it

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

Then `cd frontend; npm install; npm run dev` and open `http://127.0.0.1:5173/altsignal`.

The complete offline acceptance flow, which produces the forecast and retrieval-evaluation
artifacts (Recall@k, MRR, latency):

```powershell
cd backend
$env:ALTSIGNAL_SOURCE_MODE = 'fixture'
uv run python scripts/altsignal_demo.py
uv run python scripts/altsignal_retrieval_eval.py
```

Set `ALTSIGNAL_SOURCE_MODE=live` and `EXTERNAL_NETWORK_ENABLED=true` to use the real public APIs.

The full gates — `ruff`, `mypy --strict`, `pytest` (109 passing), `vitest`, production build —
run in [CI](.github/workflows/ci.yml) on every push and need no network, database or GPU.

## Documentation

- [Product specification](docs/specs/2026-08-30-altsignal-product-spec.md)
- [Architecture and acceptance evidence](docs/architecture/altsignal.md)
- [n8n intelligence-cycle workflow](infra/n8n/altsignal-intelligence-cycle.json)

## Honest limitations

- An analyst research aid, not investment advice and not a production forecasting service.
- **No evaluation artifact is committed to this repository.** The retrieval and forecast metrics
  are computed by the scripts above; unlike the golden-set reports in the sibling BondLens and
  InvestRAG projects, no run of them is checked in, so the numbers are reproducible but not yet
  citable from here.
- Public datasets get revised. Historical evaluation should be read as a demonstration unless
  vintages are independently archived and reviewed.
- The verifier is deliberately narrower than a general factual-entailment system — it catches the
  five failure classes above, not arbitrary false prose.
- Live-source availability and latency belong to the upstream government services.
