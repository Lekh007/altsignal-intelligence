import { lazy, Suspense, useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BrainCircuit,
  CheckCircle2,
  Database,
  ExternalLink,
  FileSearch,
  Gauge,
  Network,
  RefreshCw,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'

import '@/features/altsignal/altsignal.css'
import {
  generateBrief,
  runIntelligenceCycle,
  type EvaluationResult,
  type SnapshotResult,
} from '@/features/altsignal/api'

const ForecastChart = lazy(() =>
  import('@/features/altsignal/ForecastChart').then((module) => ({
    default: module.ForecastChart,
  })),
)
const SignalChart = lazy(() =>
  import('@/features/altsignal/SignalChart').then((module) => ({
    default: module.SignalChart,
  })),
)

const SOURCE_LABELS: Record<string, string> = {
  usaspending: 'USAspending',
  federal_register: 'Federal Register',
  bls: 'BLS',
  treasury: 'Treasury',
  world_bank: 'World Bank',
}

export function AltSignalPage() {
  const [sectorCode, setSectorCode] = useState('5415')
  const [sectorName, setSectorName] = useState('Computer Systems Design and Related Services')
  const [regulatoryTerms, setRegulatoryTerms] = useState('AI procurement, federal contracts')
  const [asOfDate, setAsOfDate] = useState('2026-08-30')
  const [question, setQuestion] = useState('')

  const cycle = useMutation({
    mutationFn: () =>
      runIntelligenceCycle({
        sectorCode,
        sectorName,
        regulatoryTerms: regulatoryTerms.split(',').map((term) => term.trim()).filter(Boolean),
        asOfDate,
      }),
  })
  const brief = useMutation({
    mutationFn: () => generateBrief(cycle.data!.refresh.snapshot_id, question),
  })

  const evaluation = cycle.data?.evaluation

  return (
    <div className="altsignal-shell">
      <header className="altsignal-topbar">
        <a className="altsignal-brand" href="/altsignal" aria-label="AltSignal AI home">
          <span className="altsignal-brandmark"><Activity size={18} /></span>
          <span>AltSignal <b>AI</b></span>
        </a>
        <div className="altsignal-topmeta">
          <span><span className="live-dot" /> Local intelligence stack</span>
          <span>Five keyless public-data sources</span>
        </div>
      </header>

      <main className="altsignal-main">
        <section className="altsignal-heading">
          <div>
            <p className="eyebrow">Government demand and regulatory intelligence</p>
            <h1>Sector signal workbench</h1>
            <p>
              Refresh five public sources, evaluate a PyTorch demand model, and generate a
              mechanically verified investment brief with local Ollama.
            </p>
          </div>
          <div className="stack-proof" aria-label="Technology proof">
            <span>FastAPI</span><span>LangChain</span><span>FAISS</span>
            <span>PyTorch</span><span>MLflow</span><span>Ollama</span>
          </div>
        </section>

        <section className="cycle-panel" aria-labelledby="cycle-title">
          <div className="section-title">
            <div><Database size={17} /><h2 id="cycle-title">Intelligence cycle</h2></div>
            {cycle.data && <span className="snapshot-id">Snapshot {cycle.data.refresh.snapshot_id}</span>}
          </div>
          <div className="cycle-grid">
            <label htmlFor="sector-code">NAICS code
              <input id="sector-code" value={sectorCode} onChange={(event) => setSectorCode(event.target.value)} />
            </label>
            <label htmlFor="sector-name">Sector
              <input id="sector-name" value={sectorName} onChange={(event) => setSectorName(event.target.value)} />
            </label>
            <label htmlFor="as-of-date">As-of date
              <input id="as-of-date" type="date" value={asOfDate} onChange={(event) => setAsOfDate(event.target.value)} />
            </label>
            <label className="terms-field" htmlFor="regulatory-terms">Regulatory search terms
              <input id="regulatory-terms" value={regulatoryTerms} onChange={(event) => setRegulatoryTerms(event.target.value)} />
            </label>
            <button className="primary-button" type="button" onClick={() => cycle.mutate()} disabled={cycle.isPending}>
              <RefreshCw size={16} className={cycle.isPending ? 'spin' : ''} />
              {cycle.isPending ? 'Running sources and model…' : 'Run intelligence cycle'}
            </button>
          </div>
          {cycle.isError && <p className="inline-error" role="alert">{cycle.error.message}</p>}
        </section>

        {cycle.data && (
          <>
            <section className="source-strip" aria-label="Source refresh status">
              {cycle.data.refresh.sources.map((source) => (
                <article className="source-status" key={source.source_name}>
                  <span className={`status-icon ${source.status}`}>
                    {source.status === 'succeeded' ? <CheckCircle2 size={15} /> : <AlertTriangle size={15} />}
                  </span>
                  <div>
                    <strong>{SOURCE_LABELS[source.source_name] ?? source.source_name}</strong>
                    <span>{source.observation_count} signals · {source.document_count} documents</span>
                    <small>Retrieved {formatDateTime(source.retrieved_at)}</small>
                    <small className={source.status === 'failed' ? 'source-error' : undefined}>
                      {source.error || source.caveat}
                    </small>
                  </div>
                </article>
              ))}
            </section>

            <SignalPanel snapshot={cycle.data.snapshot} />

            {evaluation && <EvaluationPanel evaluation={evaluation} />}

            <section className="brief-grid">
              <div className="brief-composer">
                <div className="section-title">
                  <div><BrainCircuit size={17} /><h2>Verified analyst brief</h2></div>
                  <span className="local-badge">Local LLM</span>
                </div>
                <label htmlFor="research-question">Research question</label>
                <textarea
                  id="research-question"
                  value={question}
                  onChange={(event) => setQuestion(event.target.value)}
                  placeholder="What changed in federal demand and regulatory catalysts?"
                />
                <button
                  className="primary-button"
                  type="button"
                  onClick={() => brief.mutate()}
                  disabled={brief.isPending || question.trim().length < 3}
                >
                  <Sparkles size={16} />
                  {brief.isPending ? 'Retrieving and verifying…' : 'Generate cited brief'}
                </button>
                <div className="tool-route" aria-label="LangChain tool route">
                  <span><Gauge size={13} /> latest_sector_signals</span>
                  <ArrowRight size={13} />
                  <span><Network size={13} /> model_evaluation</span>
                  <ArrowRight size={13} />
                  <span><FileSearch size={13} /> search_regulations</span>
                </div>
              </div>

              <article className="brief-output" aria-live="polite">
                {!brief.data && <EmptyBrief />}
                {brief.data && (
                  <>
                    <div className="brief-output-head">
                      <div>
                        <p className="eyebrow">{brief.data.model_provider}</p>
                        <h2>{brief.data.title}</h2>
                      </div>
                      <span className={brief.data.verified ? 'verified-badge' : 'refused-badge'}>
                        <ShieldCheck size={14} /> {brief.data.verified ? 'Verified' : 'Refused'}
                      </span>
                    </div>
                    <p className="brief-answer">{brief.data.answer}</p>
                    <div className="brief-meta" aria-label="Brief metadata">
                      <span>{brief.data.sector_code} · {brief.data.sector_name}</span>
                      <span>As of {brief.data.as_of_date || 'unknown'}</span>
                      <span>Generated {brief.data.generated_at || 'unknown'}</span>
                      <span>Generation {brief.data.generation_latency_seconds.toFixed(2)}s</span>
                    </div>
                    <div className="brief-sections">
                      <BriefSection title="Thesis" text={brief.data.thesis} citationIds={brief.data.thesis_citation_ids} />
                      <ClaimSection title="Evidence" claims={brief.data.evidence} />
                      <ClaimSection title="Counter-evidence" claims={brief.data.counter_evidence} />
                      <BriefSection title="Model signal" text={brief.data.model_signal} citationIds={brief.data.model_signal_citation_ids} />
                      <BriefSection title="Conclusion" text={brief.data.conclusion} citationIds={brief.data.conclusion_citation_ids} />
                      <ClaimSection title="Caveats" claims={brief.data.caveats.map((text) => ({ text, citation_ids: [] }))} />
                    </div>
                    <FreshnessSection sources={brief.data.source_freshness} />
                    <div className="tool-evidence">
                      <span>Tools invoked</span>
                      {brief.data.tool_trace.map((tool) => <code key={tool}>{tool}</code>)}
                    </div>
                    <div className="citations">
                      <span>Evidence</span>
                      {brief.data.citations.map((citation) => (
                        <a href={citation.source_url} target="_blank" rel="noreferrer" key={citation.source_url}>
                          {citation.source_url.includes('govinfo.gov')
                            ? 'Official GovInfo PDF'
                            : SOURCE_LABELS[citation.source_name] ?? citation.source_name}
                          <ExternalLink size={12} />
                        </a>
                      ))}
                    </div>
                  </>
                )}
                {brief.isError && <p className="inline-error" role="alert">{brief.error.message}</p>}
              </article>
            </section>
          </>
        )}
      </main>
    </div>
  )
}

function SignalPanel({ snapshot }: { snapshot: SnapshotResult }) {
  const latest = new Map<string, SnapshotResult['observations'][number]>()
  for (const observation of snapshot.observations) {
    const previous = latest.get(observation.series_key)
    if (!previous || previous.observed_on < observation.observed_on) latest.set(observation.series_key, observation)
  }
  const regulatoryDocuments = snapshot.documents
    .filter((document) => document.source_name === 'federal_register')
    .slice(0, 6)
  return (
    <section className="signal-panel" aria-labelledby="signal-title">
      <div className="section-title">
        <div><Activity size={17} /><h2 id="signal-title">Observed signals</h2></div>
        <span className="run-id">{snapshot.observations.length} observations · {snapshot.documents.length} documents</span>
      </div>
      <div className="chart-card">
        <Suspense fallback={<div className="chart-loading">Loading signal chart…</div>}>
          <SignalChart snapshot={snapshot} />
        </Suspense>
      </div>
      <div className="signal-latest" aria-label="Latest signal values">
        {[...latest.values()].slice(0, 8).map((observation) => (
          <span key={observation.series_key}>
            <strong>{observation.series_key.split('.').slice(-1)[0]}</strong>
            <small>{observation.value.toLocaleString()} · {observation.observed_on}</small>
          </span>
        ))}
      </div>
      {regulatoryDocuments.length > 0 && (
        <div className="regulatory-documents" aria-label="Federal Register documents">
          <span>Regulatory documents</span>
          {regulatoryDocuments.map((document) => (
            <div className="regulatory-document" key={document.document_id}>
              <strong>{document.title}</strong>
              <small>{document.published_on}</small>
              <div>
                <a href={document.html_url} target="_blank" rel="noreferrer">
                  Federal Register <ExternalLink size={12} />
                </a>
                {document.pdf_url && (
                  <a href={document.pdf_url} target="_blank" rel="noreferrer">
                    Official PDF <ExternalLink size={12} />
                  </a>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  )
}

function EvaluationPanel({ evaluation }: { evaluation: EvaluationResult }) {
  return (
    <section className="evaluation-panel" aria-labelledby="evaluation-title">
      <div className="section-title">
        <div><BrainCircuit size={17} /><h2 id="evaluation-title">PyTorch walk-forward</h2></div>
        <span className="run-id">MLflow · {evaluation.run_id.slice(0, 12)}</span>
      </div>
      <div className="metric-grid">
        <Metric label="Model MAE" value={evaluation.model_mae.toFixed(2)} detail="Out-of-sample" accent />
        <Metric label="Naive MAE" value={evaluation.naive_mae.toFixed(2)} detail="Last observed value" />
        <Metric label="Seasonal MAE" value={evaluation.seasonal_naive_mae.toFixed(2)} detail="12-month baseline" />
        <Metric label="Next forecast" value={formatCompact(evaluation.next_forecast.predicted)} detail={evaluation.next_forecast.forecast_for} />
        <Metric label="Anomaly score" value={evaluation.latest_anomaly_score.toFixed(2)} detail="Standardized residual" />
        <Metric label="Direction" value={`${(evaluation.directional_accuracy * 100).toFixed(0)}%`} detail="Walk-forward" />
        <Metric label="Partitions" value={`${evaluation.train_points}/${evaluation.validation_points}/${evaluation.test_points}`} detail="Train / validation / test" />
        <Metric label="Checkpoint" value={evaluation.checkpoint_reload_verified ? 'Verified' : 'Check'} detail={evaluation.model_version} />
      </div>
      <div className="chart-card">
        <Suspense fallback={<div className="chart-loading">Loading interactive chart…</div>}>
          <ForecastChart evaluation={evaluation} />
        </Suspense>
      </div>
      <table className="chart-table">
        <caption>Accessible forecast data</caption>
        <thead><tr><th>Month</th><th>Actual</th><th>PyTorch</th><th>Naive</th></tr></thead>
        <tbody>{evaluation.predictions.map((point) => (
          <tr key={point.forecast_for}><td>{point.forecast_for}</td><td>{point.actual}</td><td>{point.predicted.toFixed(2)}</td><td>{point.naive_predicted.toFixed(2)}</td></tr>
        ))}</tbody>
      </table>
    </section>
  )
}

function BriefSection({ title, text, citationIds = [] }: { title: string; text: string; citationIds?: string[] }) {
  if (!text) return null
  return <section className="brief-section"><h3>{title}</h3><p>{text} {citationIds.map((id) => <code key={id}>[{id}]</code>)}</p></section>
}

function ClaimSection({ title, claims }: { title: string; claims: Array<{ text: string; citation_ids: string[] }> }) {
  if (!claims.length) return null
  return (
    <section className="brief-section"><h3>{title}</h3><ul>
      {claims.map((claim, index) => <li key={`${claim.text}-${index}`}>{claim.text} {claim.citation_ids.map((id) => <code key={id}>[{id}]</code>)}</li>)}
    </ul></section>
  )
}

function Metric({ label, value, detail, accent = false }: { label: string; value: string; detail: string; accent?: boolean }) {
  return <article className={`metric-card ${accent ? 'accent' : ''}`}><span>{label}</span><strong>{value}</strong><small>{detail}</small></article>
}

function EmptyBrief() {
  return <div className="empty-brief"><ShieldCheck size={34} /><h2>Evidence before narrative</h2><p>Ask a question after the cycle runs. Every generated quantity must match cited source or model evidence.</p></div>
}

function FreshnessSection({
  sources,
}: {
  sources: Array<{
    source_name: string
    status: string
    retrieved_at: string
    caveat: string
    error: string | null
  }>
}) {
  if (!sources.length) return null
  return (
    <section className="freshness-panel" aria-label="Source freshness and caveats">
      <h3>Source freshness and caveats</h3>
      <div className="freshness-grid">
        {sources.map((source) => (
          <article key={source.source_name}>
            <strong>{SOURCE_LABELS[source.source_name] ?? source.source_name}</strong>
            <small>{source.status} · retrieved {formatDateTime(source.retrieved_at)}</small>
            <p>{source.error || source.caveat}</p>
          </article>
        ))}
      </div>
    </section>
  )
}

function formatDateTime(value: string) {
  const parsed = new Date(value)
  return Number.isNaN(parsed.getTime())
    ? value
    : new Intl.DateTimeFormat('en-IN', { dateStyle: 'medium', timeStyle: 'short' }).format(parsed)
}

function formatCompact(value: number) {
  return new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 }).format(value)
}
