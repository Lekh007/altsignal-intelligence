import Plot from 'react-plotly.js'
import type { SnapshotResult } from '@/features/altsignal/api'

const SERIES_LABELS: Record<string, string> = {
  'bls.cpi_all_urban': 'BLS CPI',
  'bls.unemployment_rate': 'BLS unemployment',
  'bls.nonfarm_payroll': 'BLS payroll',
  'treasury.10y_auction_high_yield': 'Treasury 10Y auction yield',
}

export function SignalChart({ snapshot }: { snapshot: SnapshotResult }) {
  const observations = snapshot.observations
  const spending = observations
    .filter((item) => item.series_key.startsWith('usaspending.') && item.series_key.endsWith('.obligations'))
    .sort((left, right) => left.observed_on.localeCompare(right.observed_on))
  const macroKeys = Object.keys(SERIES_LABELS)
  const macro = macroKeys.map((key) =>
    observations
      .filter((item) => item.series_key === key)
      .sort((left, right) => left.observed_on.localeCompare(right.observed_on)),
  )

  return (
    <Plot
      data={[
        {
          x: spending.map((item) => item.observed_on),
          y: spending.map((item) => item.value),
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Federal obligations',
          line: { color: '#38bdf8', width: 3 },
          yaxis: 'y',
        },
        ...macro.map((items, index) => ({
          x: items.map((item) => item.observed_on),
          y: items.map((item) => item.value),
          type: 'scatter' as const,
          mode: 'lines' as const,
          name: SERIES_LABELS[macroKeys[index]],
          line: { width: 1.5, dash: index % 2 ? 'dot' : 'dash' },
          yaxis: 'y2',
        })),
      ]}
      layout={{
        autosize: true,
        height: 340,
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        font: { color: '#cbd5e1', family: 'Fira Sans, Segoe UI, sans-serif', size: 11 },
        margin: { l: 56, r: 62, t: 42, b: 48 },
        xaxis: { gridcolor: '#1e293b', title: { text: 'Observed month' } },
        yaxis: { gridcolor: '#1e293b', title: { text: 'Federal obligations (USD)' } },
        yaxis2: {
          overlaying: 'y',
          side: 'right',
          gridcolor: 'transparent',
          title: { text: 'Macro context' },
        },
        legend: { orientation: 'h', y: 1.18, x: 0 },
      }}
      config={{ responsive: true, displaylogo: false }}
      useResizeHandler
      style={{ width: '100%' }}
    />
  )
}
