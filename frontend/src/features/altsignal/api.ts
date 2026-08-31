import { z } from 'zod'
import { apiFetch } from '@/api/client'

const sourceStatusSchema = z.object({
  source_name: z.string(),
  status: z.string(),
  observation_count: z.number(),
  document_count: z.number(),
  retrieved_at: z.string(),
  caveat: z.string(),
  error: z.string().nullable(),
})

export const refreshSchema = z.object({
  snapshot_id: z.string(),
  sector_code: z.string(),
  sector_name: z.string(),
  as_of_date: z.string(),
  sources: z.array(sourceStatusSchema),
})

const forecastPointSchema = z.object({
  trained_through: z.string(),
  forecast_for: z.string(),
  actual: z.number().nullable(),
  predicted: z.number(),
  naive_predicted: z.number(),
  seasonal_naive_predicted: z.number().nullable().default(null),
})

export const evaluationSchema = z.object({
  run_id: z.string(),
  snapshot_id: z.string(),
  model_framework: z.string(),
  target_series: z.string(),
  evaluation_points: z.number(),
  model_mae: z.number(),
  model_rmse: z.number(),
  naive_mae: z.number(),
  naive_rmse: z.number(),
  seasonal_naive_mae: z.number().default(0),
  seasonal_naive_rmse: z.number().default(0),
  directional_accuracy: z.number().default(0),
  train_points: z.number().default(0),
  validation_points: z.number().default(0),
  test_points: z.number().default(0),
  feature_names: z.array(z.string()).default([]),
  model_version: z.string().default('unknown'),
  checkpoint_sha256: z.string().nullable().default(null),
  checkpoint_reload_verified: z.boolean().default(false),
  latest_anomaly_score: z.number(),
  predictions: z.array(forecastPointSchema),
  next_forecast: forecastPointSchema,
  artifact_path: z.string(),
})

export const briefSchema = z.object({
  title: z.string(),
  answer: z.string(),
  claims: z.array(z.object({ text: z.string(), citation_ids: z.array(z.string()) })),
  citations: z.array(
    z.object({
      source_name: z.string(),
      source_url: z.string().url(),
      retrieved_at: z.string(),
      record_id: z.string().nullable(),
      field_path: z.string().nullable(),
      checksum: z.string().nullable().default(null),
    }),
  ),
  verified: z.boolean(),
  verification_errors: z.array(z.string()),
  tool_trace: z.array(z.string()),
  model_provider: z.string(),
  question: z.string().default(''),
  sector_code: z.string().default(''),
  sector_name: z.string().default(''),
  as_of_date: z.string().nullable().default(null),
  thesis: z.string().default(''),
  evidence: z.array(z.object({ text: z.string(), citation_ids: z.array(z.string()) })).default([]),
  counter_evidence: z
    .array(z.object({ text: z.string(), citation_ids: z.array(z.string()) }))
    .default([]),
  model_signal: z.string().default(''),
  conclusion: z.string().default(''),
  caveats: z.array(z.string()).default([]),
  thesis_citation_ids: z.array(z.string()).default([]),
  model_signal_citation_ids: z.array(z.string()).default([]),
  conclusion_citation_ids: z.array(z.string()).default([]),
  source_freshness: z
    .array(
      z.object({
        source_name: z.string(),
        status: z.string(),
        observation_count: z.number(),
        document_count: z.number(),
        retrieved_at: z.string(),
        caveat: z.string(),
        error: z.string().nullable(),
      }),
    )
    .default([]),
  generated_at: z.string().default(''),
  generation_latency_seconds: z.number().default(0),
  model_version: z.string().default('unknown'),
  retriever_version: z.string().default('unknown'),
  snapshot_id: z.string().default(''),
  brief_id: z.string().nullable().default(null),
})

const observationSchema = z.object({
  series_key: z.string(),
  observed_on: z.string(),
  published_on: z.string().nullable(),
  value: z.number(),
  unit: z.string(),
  source_name: z.string(),
  source_url: z.string().url(),
  retrieved_at: z.string(),
  checksum: z.string().nullable().default(null),
  record_id: z.string().nullable(),
  field_path: z.string().nullable(),
})

const documentSchema = z.object({
  document_id: z.string(),
  title: z.string(),
  published_on: z.string(),
  abstract: z.string(),
  text_url: z.string().url().nullable(),
  html_url: z.string().url(),
  pdf_url: z.string().url().nullable(),
  source_name: z.string(),
  source_url: z.string().url(),
  retrieved_at: z.string(),
  checksum: z.string().nullable().default(null),
  body_source_name: z.string().nullable().optional(),
  body_source_url: z.string().url().nullable().optional(),
  body_retrieved_at: z.string().nullable().optional(),
  body_checksum: z.string().nullable().optional(),
  body_record_id: z.string().nullable().optional(),
  body_field_path: z.string().nullable().optional(),
})

export const snapshotSchema = z.object({
  snapshot_id: z.string(),
  sector_code: z.string(),
  sector_name: z.string(),
  as_of_date: z.string(),
  sources: z.array(sourceStatusSchema),
  observations: z.array(observationSchema),
  documents: z.array(documentSchema),
})

export type RefreshResult = z.infer<typeof refreshSchema>
export type EvaluationResult = z.infer<typeof evaluationSchema>
export type BriefResult = z.infer<typeof briefSchema>
export type SnapshotResult = z.infer<typeof snapshotSchema>

export interface CycleInput {
  sectorCode: string
  sectorName: string
  regulatoryTerms: string[]
  asOfDate: string
}

export async function runIntelligenceCycle(input: CycleInput) {
  const refresh = await apiFetch('/api/altsignal/refresh', refreshSchema, {
    method: 'POST',
    body: JSON.stringify({
      sector_code: input.sectorCode,
      sector_name: input.sectorName,
      regulatory_terms: input.regulatoryTerms,
      as_of_date: input.asOfDate,
    }),
  })
  const evaluation = await apiFetch('/api/altsignal/evaluate', evaluationSchema, {
    method: 'POST',
    body: JSON.stringify({ snapshot_id: refresh.snapshot_id }),
  })
  const snapshot = await apiFetch(
    `/api/altsignal/snapshots/${refresh.snapshot_id}`,
    snapshotSchema,
  )
  return { refresh, evaluation, snapshot }
}

export function generateBrief(snapshotId: string, question: string) {
  return apiFetch('/api/altsignal/brief', briefSchema, {
    method: 'POST',
    body: JSON.stringify({ snapshot_id: snapshotId, question }),
  })
}
