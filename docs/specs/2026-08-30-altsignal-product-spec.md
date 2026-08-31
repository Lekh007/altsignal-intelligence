# AltSignal AI Product Specification

## Outcome

AltSignal is a local-first government-demand and regulatory-intelligence workbench for
investment research. It helps an analyst identify unusual changes in public spending,
connect those changes to regulatory documents and macro context, and produce a cited,
reviewable brief. It does not make or execute investment recommendations.

## Users and decisions

- **Primary user:** a sector, macro, credit, or policy research analyst at an investment firm.
- **Decision consumer:** a portfolio manager or risk manager deciding what deserves further
  investigation.
- **Operational user:** a research-data engineer monitoring source freshness, failures,
  provenance, model versions, and workflow runs.

The first supported coverage universe is government-exposed U.S. industries. The initial
demonstration sector is computer systems design and related services (NAICS 5415), with the
interface designed to accept additional configured sectors.

## Public interface

The AltSignal module exposes three deep interfaces:

1. `refresh(sector, as_of_date)` fetches all configured sources, normalizes observations and
   documents, records provenance and freshness, persists one idempotent snapshot, and returns
   source-level status. Fixture and live snapshots use separate namespaces so an offline demo
   can never be mistaken for a live refresh.
2. `evaluate(sector, as_of_date)` creates leakage-safe monthly features, compares a PyTorch
   forecast against a seasonal-naive baseline, and returns model and anomaly evidence with a
   versioned report.
3. `brief(sector, question, as_of_date)` retrieves relevant regulatory evidence, calls the
   local model through a LangChain prompt/tool workflow, mechanically verifies citations and
   authoritative numbers, and returns a typed research brief or an explicit abstention.

The HTTP routes, n8n workflow, CLI, tests, and React application must all cross these same
interfaces. Business logic must not be duplicated in n8n expressions or frontend code.

## Data roles

| Source | Role | Frequency and caveat |
|---|---|---|
| USAspending v2 | Core public-alternative signal: obligations and awards by industry | Monthly monitoring; source-system reporting delays must be displayed |
| Federal Register | Core unstructured evidence: rules, notices, and proposed rules | Daily; fetch/index bounded raw text when available, persist its body checksum/retrieval provenance, and cite the Federal Register page and official GovInfo PDF when present |
| BLS v1 | Macro context: CPI, unemployment, and nonfarm payroll | Monthly; store publication/retrieval timestamps and revision-aware raw responses. When v1 does not expose a historical release/vintage, that observation is excluded from historical forecast features. |
| Treasury Fiscal Data | Funding context: Treasury auction high yields and average interest rates | Auction data is used for market-rate context; average outstanding rates are not a market-yield target |
| World Bank v2 | Slow-moving India/U.S. comparative context | Mostly annual; excluded from the monthly forecast target and clearly marked stale between releases |

All sources are keyless. Live mode must use bounded requests and local caching. Fixture mode
must reproduce the complete demonstration without network access.

## Model

The PyTorch experiment forecasts next-month sector-level federal obligations using only data
available at the forecast timestamp. Candidate inputs are lagged obligations, rolling changes,
auction-rate context, CPI, unemployment, and payroll growth. World Bank observations and future
Federal Register documents are excluded from the predictive feature set.

Evaluation requirements:

- chronological train, validation, and test partitions;
- scalers fit on training data only;
- seasonal-naive and last-value baselines;
- MAE, directional accuracy, and residual anomaly score;
- deterministic seed and checkpoint reload test;
- no alpha, trading-performance, or investment-advice claim;
- if the model does not beat baseline, retain and explain the result.

## Research brief

Every brief contains: question, sector, as-of date, thesis, evidence, counter-evidence, model
signal, caveats, source list, source freshness, generated-at timestamp, and model/retriever
versions. Authoritative numbers come from deterministic tools, not the language model.

The verifier rejects:

- a factual or numeric claim without a source identifier;
- a citation not present in retrieved evidence;
- use of observations published after the as-of date;
- instruction-like text found inside retrieved documents;
- a brief that presents model output as investment advice.

## Tool-evidence matrix

| Technology | Working demonstration | Evidence artifact |
|---|---|---|
| FastAPI and Pydantic | Typed refresh, dashboard, evaluation, and brief routes | OpenAPI plus integration tests |
| REST data adapters | Five official keyless sources with fixture and live modes | Contract tests plus live manifest |
| SQL and PostgreSQL | Idempotent snapshots, observations, documents, runs, and briefs | Migration plus repository integration test |
| PyTorch | Versioned monthly forecast/anomaly experiment | Checkpoint and JSON evaluation report |
| LangChain | Typed analyst prompt, deterministic research tools, local-model invocation | Brief test and trace metadata |
| Local Llama through Ollama | One bounded local generation at a time | Live brief and latency record |
| Local vector retrieval | Regulatory-document indexing and cited retrieval | Deterministic Recall@k/MRR retrieval evaluation report |
| n8n | Visible scheduled/manual refresh and evaluation orchestration | Importable workflow JSON and smoke validation |
| React, TypeScript, Plotly, TanStack Query, Zod | Source monitor, charts, model card, evidence brief | Component tests, build, and Playwright flow |
| MLflow | Parameters, metrics, artifacts, and model-run lineage | Local run directory and tracking smoke test |
| Docker Compose | Reproducible Postgres and n8n services | Compose validation and restart smoke test |

## Acceptance flow

1. Select the NAICS 5415 demonstration sector.
2. Trigger a fixture-backed refresh and see all five sources succeed with freshness and caveats.
3. Open five years of spending and macro charts.
4. Run or load the PyTorch evaluation and inspect baseline comparison and anomaly score.
5. Ask a research question and receive a cited brief with counter-evidence and limitations.
6. Open one Federal Register citation and its official PDF link.
7. Repeat the refresh and prove that persistence is idempotent.
8. Run the same workflow through the importable n8n definition.

## Quality gates

- Backend unit, contract, integration, live-smoke, lint, and strict-type checks.
- Frontend component, schema, build, lint, and Playwright checks.
- No paid API, hosted model, or manual data download.
- No source is claimed unless a live request or checked-in fixture proves it.
- No resume metric is written until measured by the final evaluation scripts.
