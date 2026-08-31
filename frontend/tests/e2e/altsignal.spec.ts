import { test, expect, type Page } from '@playwright/test'

const SNAPSHOT_ID = 'snapshot-altsignal-e2e'

const REFRESH = {
  snapshot_id: SNAPSHOT_ID,
  sector_code: '5415',
  sector_name: 'Computer Systems Design and Related Services',
  as_of_date: '2026-08-30',
  sources: ['usaspending', 'federal_register', 'bls', 'treasury', 'world_bank'].map(
    (source_name) => ({
      source_name,
      status: 'succeeded',
      observation_count: source_name === 'federal_register' ? 0 : 12,
      document_count: source_name === 'federal_register' ? 1 : 0,
      retrieved_at: '2026-08-30T10:00:00Z',
      caveat: 'Fixture caveat.',
      error: null,
    }),
  ),
}

const EVALUATION = {
  run_id: 'run-altsignal-e2e',
  snapshot_id: SNAPSHOT_ID,
  model_framework: 'pytorch',
  target_series: 'usaspending.5415.obligations',
  evaluation_points: 2,
  model_mae: 3,
  model_rmse: 4,
  naive_mae: 5,
  naive_rmse: 6,
  seasonal_naive_mae: 7,
  seasonal_naive_rmse: 8,
  directional_accuracy: 0.5,
  train_points: 20,
  validation_points: 6,
  test_points: 2,
  feature_names: ['obligations_lag_1'],
  model_version: 'altsignal-pytorch-mlp-v2',
  checkpoint_sha256: 'abc123',
  checkpoint_reload_verified: true,
  latest_anomaly_score: 1.2,
  predictions: [
    {
      trained_through: '2026-06-01',
      forecast_for: '2026-07-01',
      actual: 150,
      predicted: 148,
      naive_predicted: 145,
      seasonal_naive_predicted: 140,
    },
    {
      trained_through: '2026-07-01',
      forecast_for: '2026-08-01',
      actual: 160,
      predicted: 158,
      naive_predicted: 150,
      seasonal_naive_predicted: 155,
    },
  ],
  next_forecast: {
    trained_through: '2026-08-01',
    forecast_for: '2026-09-01',
    actual: null,
    predicted: 165,
    naive_predicted: 160,
    seasonal_naive_predicted: 155,
  },
  artifact_path: 'model.pt',
}

const SNAPSHOT = {
  snapshot_id: SNAPSHOT_ID,
  sector_code: '5415',
  sector_name: 'Computer Systems Design and Related Services',
  as_of_date: '2026-08-30',
  sources: REFRESH.sources,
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
      record_id: '5415',
      field_path: 'results[*].aggregated_amount',
    },
  ],
  documents: [
    {
      document_id: '2026-12345',
      title: 'AI procurement reporting',
      published_on: '2026-08-15',
      abstract: 'A policy notice.',
      text_url: 'https://www.federalregister.gov/documents/full_text/2026-12345.txt',
      html_url: 'https://www.federalregister.gov/d/2026-12345',
      pdf_url: 'https://www.govinfo.gov/2026-12345.pdf',
      source_name: 'federal_register',
      source_url: 'https://www.federalregister.gov/d/2026-12345',
      retrieved_at: '2026-08-30T10:00:00Z',
    },
  ],
}

const BRIEF = {
  title: 'Demand and regulatory brief',
  answer: 'Demand changed; the policy item is a follow-up signal.',
  claims: [{ text: 'Demand changed.', citation_ids: ['signal-1'] }],
  citations: [
    {
      source_name: 'federal_register',
      source_url: 'https://www.federalregister.gov/d/2026-12345',
      retrieved_at: '2026-08-30T10:00:00Z',
      record_id: '2026-12345',
      field_path: 'document',
    },
  ],
  verified: true,
  verification_errors: [],
  tool_trace: ['latest_sector_signals', 'model_evaluation', 'search_regulations'],
  model_provider: 'ollama/llama3.1:8b',
  question: 'What changed?',
  sector_code: '5415',
  sector_name: 'Computer Systems Design and Related Services',
  as_of_date: '2026-08-30',
  thesis: 'Use the signal to prioritize follow-up research.',
  evidence: [{ text: 'Demand changed.', citation_ids: ['signal-1'] }],
  counter_evidence: [],
  model_signal: 'The model is a surveillance signal.',
  caveats: ['Fixture data is illustrative.'],
  thesis_citation_ids: ['signal-1'],
  model_signal_citation_ids: ['model-1'],
  source_freshness: REFRESH.sources,
  generated_at: '2026-08-30T10:01:00Z',
  model_version: 'ollama/llama3.1:8b',
  retriever_version: 'faiss-cosine/BAAI/bge-small-en-v1.5',
  snapshot_id: SNAPSHOT_ID,
  brief_id: 'brief-e2e',
}

async function mockAltSignalApi(page: Page) {
  await page.route('**/api/altsignal/**', async (route) => {
    const url = new URL(route.request().url())
    if (url.pathname.endsWith('/refresh')) return route.fulfill({ json: REFRESH })
    if (url.pathname.endsWith('/evaluate')) return route.fulfill({ json: EVALUATION })
    if (url.pathname.endsWith(`/snapshots/${SNAPSHOT_ID}`)) return route.fulfill({ json: SNAPSHOT })
    if (url.pathname.endsWith('/brief')) return route.fulfill({ json: BRIEF })
    return route.fulfill({ status: 404, json: { detail: 'not found' } })
  })
}

test('AltSignal flow: refreshes, shows evidence links, and renders verified brief', async ({ page }) => {
  await mockAltSignalApi(page)
  await page.goto('/altsignal')

  await expect(page.getByRole('heading', { name: 'Sector signal workbench' })).toBeVisible()
  await page.getByRole('button', { name: /run intelligence cycle/i }).click()

  await expect(page.getByText('PyTorch walk-forward')).toBeVisible()
  await expect(page.getByText('Observed signals')).toBeVisible()
  await expect(page.getByRole('link', { name: /official pdf/i })).toHaveAttribute(
    'href',
    'https://www.govinfo.gov/2026-12345.pdf',
  )

  await page.getByLabel('Research question').fill('What changed?')
  await page.getByRole('button', { name: /generate cited brief/i }).click()
  await expect(page.locator('.brief-output .verified-badge')).toBeVisible()
  await expect(page.getByText('Demand changed; the policy item is a follow-up signal.')).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Source freshness and caveats' })).toBeVisible()
  await expect(page.getByText(/Generation 0\.00s/)).toBeVisible()
  await expect(page.getByText('search_regulations').last()).toBeVisible()
})
