import { Navigate, type RouteObject } from 'react-router-dom'

// Exported separately from the browser router instance so tests can build a
// createMemoryRouter from the same route definitions. AltSignal is lazy-loaded
// because Plotly is only needed after an intelligence cycle has completed.
export const routes: RouteObject[] = [
  { path: '/', element: <Navigate to="/altsignal" replace /> },
  {
    path: '/altsignal',
    lazy: async () => {
      const { AltSignalPage } = await import('@/features/altsignal/AltSignalPage')
      return { Component: AltSignalPage }
    },
  },
]
