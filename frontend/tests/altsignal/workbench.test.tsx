import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { AltSignalPage } from '@/features/altsignal/AltSignalPage'

vi.mock('react-plotly.js', () => ({
  default: () => <div data-testid="forecast-chart">Forecast chart</div>,
}))

const refreshResponse = {
  snapshot_id: 'snapshot-ui',
  sector_code: '5415',
  sector_name: 'Computer Systems Design and Related Services',
  as_of_date: '2026-08-30',
  sources: [
    {
      source_name: 'usaspending',
      status: 'succeeded',
      observation_count: 36,
      document_count: 0,
      retrieved_at: '2026-08-30T10:00:00Z',
      caveat: 'Transactions can be revised.',
      error: null,
    },
  ],
}

const evaluationResponse = {
  run_id: 'run-ui',
  snapshot_id: 'snapshot-ui',
  model_framework: 'pytorch',
  target_series: 'usaspending.5415.obligations',
  evaluation_points: 2,
  model_mae: 3,
  model_rmse: 4,
  naive_mae: 5,
  naive_rmse: 6,
  latest_anomaly_score: 1.2,
  predictions: [
    {
      trained_through: '2026-06-01',
      forecast_for: '2026-07-01',
      actual: 150,
      predicted: 148,
      naive_predicted: 145,
    },
    {
      trained_through: '2026-07-01',
      forecast_for: '2026-08-01',
      actual: 160,
      predicted: 158,
      naive_predicted: 150,
    },
  ],
  next_forecast: {
    trained_through: '2026-08-01',
    forecast_for: '2026-09-01',
    actual: null,
    predicted: 165,
    naive_predicted: 160,
  },
  artifact_path: 'model.pt',
}

const snapshotResponse = {
  snapshot_id: 'snapshot-ui',
  sector_code: '5415',
  sector_name: 'Computer Systems Design and Related Services',
  as_of_date: '2026-08-30',
  sources: refreshResponse.sources,
  observations: [
    {
      series_key: 'usaspending.5415.obligations',
      observed_on: '2026-08-01',
      published_on: null,
      value: 160,
      unit: 'USD obligated',
      source_name: 'usaspending',
      source_url: 'https://api.usaspending.gov/evidence',
      retrieved_at: '2026-08-30T10:00:00Z',
      record_id: null,
      field_path: null,
    },
  ],
  documents: [],
}

const briefResponse = {
  title: 'Demand and regulatory brief',
  answer: 'Demand improved while AI reporting remains a catalyst. [signal-1]',
  claims: [{ text: 'Demand improved.', citation_ids: ['signal-1'] }],
  citations: [
    {
      source_name: 'usaspending',
      source_url: 'https://api.usaspending.gov/evidence',
      retrieved_at: '2026-08-30T10:00:00Z',
      record_id: null,
      field_path: null,
    },
  ],
  verified: true,
  verification_errors: [],
  tool_trace: ['latest_sector_signals', 'model_evaluation', 'search_regulations'],
  model_provider: 'ollama/llama3.1:8b',
}

describe('AltSignal workbench', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: string | URL) => {
        const url = String(input)
        if (url.endsWith('/api/altsignal/refresh')) return Response.json(refreshResponse)
        if (url.endsWith('/api/altsignal/evaluate')) return Response.json(evaluationResponse)
        if (url.endsWith('/api/altsignal/snapshots/snapshot-ui')) return Response.json(snapshotResponse)
        if (url.endsWith('/api/altsignal/brief')) return Response.json(briefResponse)
        return new Response('not found', { status: 404 })
      }),
    )
  })

  it('runs the intelligence cycle and renders model and tool evidence', async () => {
    const user = userEvent.setup()
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <AltSignalPage />
      </QueryClientProvider>,
    )

    await user.click(screen.getByRole('button', { name: /run intelligence cycle/i }))

    expect(await screen.findByText('PyTorch walk-forward')).toBeInTheDocument()
    expect(screen.getByText('USAspending')).toBeInTheDocument()
    expect(await screen.findByText('Observed signals')).toBeInTheDocument()
    expect((await screen.findAllByTestId('forecast-chart')).length).toBeGreaterThan(0)
    expect(screen.getByText('3.00')).toBeInTheDocument()

    await user.type(
      screen.getByLabelText(/research question/i),
      'What changed in demand and regulation?',
    )
    await user.click(screen.getByRole('button', { name: /generate cited brief/i }))

    expect(await screen.findByText(/demand improved while ai reporting/i)).toBeInTheDocument()
    expect(screen.getByText('Verified')).toBeInTheDocument()
    expect(screen.getByText('Generation 0.00s')).toBeInTheDocument()
    expect(screen.getAllByText('search_regulations')).toHaveLength(2)
  })
})
