# AltSignal

AltSignal is the second local-first product surface in this repository: a government-demand
and regulatory-intelligence workbench for sector research. It is designed for an analyst who
needs a reviewable signal, a portfolio manager or risk manager who decides what deserves
follow-up, and a data engineer who monitors freshness, provenance, and model lineage.

## Delivered flow

```text
React workbench
    │
    ▼
FastAPI /api/altsignal
    ├── refresh(sector, as_of_date)
    │     ├── USAspending obligations
    │     ├── Federal Register documents
    │     ├── BLS CPI / unemployment / payroll
    │     ├── Treasury 10-year auction high yield
    │     └── World Bank comparative context
    ├── evaluate(sector, as_of_date)
    │     └── PyTorch walk-forward + baselines + MLflow artifact
    └── brief(sector, question, as_of_date)
          ├── LangChain tools
          ├── local FAISS regulation retrieval
          ├── Ollama structured generation
          └── deterministic citation/safety verifier
```

The current implementation is governed by the dated product specification at
`docs/specs/2026-08-30-altsignal-product-spec.md`. The earlier portfolio design sketch
described a Treasury-rate regime classifier; that is retained as future work, while this
release intentionally implements the specified scalar federal-obligations forecast so the
demonstration can remain keyless, local, and reproducible.

The database stores an idempotent source snapshot, every observation/document provenance
reference (including the checksum and retrieval timestamp for fetched Federal Register body
text), model-run metrics and checkpoint metadata, and each generated brief's typed payload.
A snapshot can be addressed directly by ID or by sector code plus as-of date. The same
application services are used by the HTTP API, the n8n workflow, the offline fixture demo,
and the React client.

## Safety and temporal rules

- USAspending is the core public-alternative signal; Federal Register is the unstructured
  evidence source. BLS, Treasury, and World Bank are context and are labelled accordingly.
- Forecast features are lagged obligations, rolling changes, Treasury auction context, CPI,
  unemployment, and payroll growth. World Bank and post-as-of regulatory documents are never
  predictive inputs.
- BLS v1 does not expose release dates or historical vintages. The adapter records each raw
  response checksum and retrieval time; the evaluator excludes BLS observations whose
  publication date is unknown instead of allowing a revised current response into an older
  forecast timestamp. Fixture observations include explicit release dates, so the offline
  demonstration still exercises the macro features.
- Every walk-forward fit uses only data before the forecast month. A chronological validation
  prefix selects the epoch budget; the final metrics are scored only on the held-out test
  months. The report includes train/validation/test counts, last-value and 12-month
  seasonal-naive baselines, MAE/RMSE, directional accuracy, residual anomaly score,
  deterministic seed, artifact hash, and checkpoint reload verification.
- Brief evidence is explicitly untrusted. The verifier rejects unknown/missing citations,
  unsupported numbers, post-as-of observations, instruction-like retrieved text, and
  investment-advice language. Thesis, model-signal, and conclusion fields carry their own
  citation IDs and are persisted in the brief payload. If a small local model cannot
  complete the nested JSON schema, AltSignal retries once with a bounded prose request
  while keeping factual claims deterministic; an unavailable provider is returned as an
  explicit refusal, never silently replaced with a fabricated answer.

## Local operation

The five live adapters are keyless and use bounded retries plus a file cache under
`.data/altsignal/http-cache`. Federal Register ingestion queries every configured regulatory
term, de-duplicates document numbers, and fetches/stores a bounded raw body excerpt (when the
public `raw_text_url` is available) alongside the page/PDF links;
FAISS embeds title, abstract, and that body text. The no-network acceptance path is:

```powershell
cd backend
uv run python scripts/altsignal_demo.py
```

It writes a local JSON report, SQLite snapshot/model/brief persistence, MLflow SQLite
tracking data, and a reloadable PyTorch checkpoint under the chosen output directory. The
fixture path exercises all five source contracts, FAISS retrieval, LangChain tool routing,
verification, SQL-backed refresh idempotence, lineage persistence, and a deterministic
Recall@k/MRR retrieval-evaluation artifact. Brief responses include the measured local-model
generation latency and both Federal Register and GovInfo PDF citation links when available.

Fixture composition injects a deterministic SHA-256 token-hash embedder into FAISS, so the
complete API/demo path remains network-free even when the production BGE model has never
been downloaded. Live composition uses `BAAI/bge-small-en-v1.5` from the configured local
Hugging Face cache.

For the live stack, run `docker compose up -d` (Postgres is exposed on host port `55433`,
Redis on `6380`, and n8n on `5678`), apply migrations with `uv run alembic upgrade head`,
then start the FastAPI and Vite development servers using the root README commands.

## Honest boundaries

AltSignal is a portfolio demonstration, not an investment recommendation engine. Public
spending data has reporting delays and revisions; BLS and World Bank data can be revised;
Federal Register text is informational and legal reliance belongs on the linked official
document. The workbench exposes both the Federal Register page and any GovInfo PDF returned
by the source adapter. A local model or retriever outage is surfaced as an error/refusal. No performance,
alpha, or trading claim is made from the forecast.
