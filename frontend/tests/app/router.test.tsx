import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import { createMemoryRouter, RouterProvider } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'
import { routes } from '@/app/routes'

// This test verifies routing only; API behavior is covered by workbench tests.
vi.stubGlobal(
  'fetch',
  vi.fn(() => Promise.reject(new Error('network disabled in router test'))),
)

function renderAt(path: string) {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const router = createMemoryRouter(routes, { initialEntries: [path] })
  const view = render(
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  )
  return { router, view }
}

describe('AppRouter', () => {
  it('redirects the default route to /altsignal', async () => {
    const { router } = renderAt('/')

    await waitFor(() => expect(router.state.location.pathname).toBe('/altsignal'))
  })

  it('renders the AltSignal page at /altsignal', async () => {
    renderAt('/altsignal')

    expect(await screen.findByText(/sector signal workbench/i)).toBeInTheDocument()
  })
})
