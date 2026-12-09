import { expect, test } from '@playwright/test'

for (const [path, module] of [['/', 'ChatPage'], ['/library', 'LibraryPage']]) {
  test(`first-run guidance stays usable while ${module} loads`, async ({ page }) => {
    let release!: () => void
    let finished!: () => void
    let requested = false
    const gate = new Promise<void>(resolve => { release = resolve })
    const done = new Promise<void>(resolve => { finished = resolve })
    const text = { target: 'text', has_api_key: false, model: '', base_url: '', status: 'missing', severity: 'error', reason: 'API key missing' }
    const readiness = { providers: { text, vision: { ...text, target: 'vision', uses_text_fallback: true } }, overall: { status: 'error', reason: 'API key missing', target: 'text' } }
    await page.route(url => url.pathname.startsWith('/api/'), async route => {
      const api = new URL(route.request().url()).pathname
      let body: unknown = {}
      if (api === '/api/auth/status') body = { required: false, configured: false, authenticated: true, env: 'test', production: false }
      if (api === '/api/settings') body = { has_api_key: false, model: '', base_url: '', connection: readiness.providers, readiness, prefs: { ui_locale: 'en', theme: 'light' } }
      if (api === '/api/settings/readiness') body = readiness
      if (api === '/api/app/onboarding-status') body = { text_model_ready: false, imported_document_count: 0, ready_document_count: 0, grounded_answer_count: 0, current_step: 'connect_model', completed: false }
      if (api === '/api/sidebar') body = { projects: [], root_conversations: [], project_conversations: {} }
      if (api === '/api/projects' || api === '/api/conversations') body = []
      if (api === '/api/library/files') body = { items: [], counts: { total_view: 0, total_all: 0, pending: 0, converted: 0, queued: 0, running: 0 }, truncated: false, queue: { running: false, active_count: 0, active_tasks: [], current: '', done: 0, total: 0 } }
      if (api === '/api/library/convert/status' || api === '/api/references/sync/status') {
        await route.fulfill({ status: 200, contentType: 'text/event-stream', body: 'data: {"running":false,"done":true,"status":"idle"}\n\n' })
        return
      }
      await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) })
    })
    await page.route(url => url.pathname === `/src/pages/${module}.tsx`, async route => {
      requested = true
      try {
        await gate
        await route.continue()
      } finally {
        finished()
      }
    })
    try {
      await page.goto(path)
      await expect.poll(() => requested).toBe(true)
      await expect(page.locator('.kb-route-fallback')).toBeVisible()
      const guide = page.getByTestId('first-run-api-guide')
      await expect(guide).toHaveAttribute('data-current-step', 'connect_model')
      await guide.getByRole('button', { name: 'Configure text API key' }).click()
      await expect(page.locator('[data-api-target="text"]')).toHaveClass(/is-targeted/)
    } finally {
      release()
      if (requested) await done
    }
    await expect(page.locator('.kb-route-fallback')).toHaveCount(0)
    await expect(page.getByTestId('first-run-api-guide')).toHaveAttribute('data-current-step', 'connect_model')
  })
}
