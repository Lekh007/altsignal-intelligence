import Plot from 'react-plotly.js'
import type { EvaluationResult } from '@/features/altsignal/api'

export function ForecastChart({ evaluation }: { evaluation: EvaluationResult }) {
  const dates = evaluation.predictions.map((point) => point.forecast_for)
  return (
    <Plot
      data={[
        {
          x: dates,
          y: evaluation.predictions.map((point) => point.actual),
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Actual',
          line: { color: '#38bdf8', width: 3 },
        },
        {
          x: dates,
          y: evaluation.predictions.map((point) => point.predicted),
          type: 'scatter',
          mode: 'lines+markers',
          name: 'PyTorch',
          line: { color: '#22c55e', width: 2, dash: 'dash' },
        },
        {
          x: dates,
          y: evaluation.predictions.map((point) => point.naive_predicted),
          type: 'scatter',
          mode: 'lines',
          name: 'Naive baseline',
          line: { color: '#94a3b8', width: 1, dash: 'dot' },
        },
        {
          x: dates,
          y: evaluation.predictions.map((point) => point.seasonal_naive_predicted ?? point.naive_predicted),
          type: 'scatter',
          mode: 'lines',
          name: 'Seasonal naive',
          line: { color: '#f59e0b', width: 1, dash: 'dot' },
        },
      ]}
      layout={{
        autosize: true,
        height: 330,
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        font: {
          color: '#cbd5e1',
          family: 'Fira Sans, Segoe UI, sans-serif',
          size: 11,
        },
        margin: { l: 56, r: 18, t: 18, b: 48 },
        xaxis: { gridcolor: '#1e293b', title: { text: 'Forecast month' } },
        yaxis: { gridcolor: '#1e293b', title: { text: 'USD obligations' } },
        legend: { orientation: 'h', y: 1.14, x: 0 },
      }}
      config={{
        responsive: true,
        displaylogo: false,
        modeBarButtonsToRemove: ['lasso2d', 'select2d'],
      }}
      useResizeHandler
      style={{ width: '100%' }}
    />
  )
}
