import { expect, test, type Page, type Route } from '@playwright/test'
import { installAppShellMocks, installEmptyCitationShelfMock, installIdleReferenceMocks } from './mockAppShell'

const CONV = 'component-discovery'
const conversation = { id: CONV, title: 'Reader discovery', created_at: 1, updated_at: 1, project_id: null, mode: 'paper_guide', bound_source_path: 'db/source.en.md', bound_source_name: 'source.pdf', bound_source_ready: true }
const component = { consent_scope: 'install_local_semantic_retrieval_component', archive_bytes: 100, installed_bytes: 200, network_required_for_install: false, library_content_uploaded: false, external_content_or_model_knowledge_added: false, bm25_remains_available: true }
const ready = { schema_version: 2, default_mode: 'bm25', available_modes: ['bm25', 'hybrid_local'], show_mode_control: true, product_enabled: true, install_available: true, component, hybrid_local: { state: 'ready', available: true, mode: 'hybrid_local', reason_id: 'semantic_index_ready', action_id: 'none', task_id: '', completed_bytes: 0, total_bytes: 0, eta_seconds: null, required_additional_bytes: 0, bm25_available: true } }
async function json(route: Route, value: unknown, status = 200) { await route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(value) }) }

async function install(page: Page, options: { preferred?: 'bm25' | 'hybrid_local'; requiresStatus?: boolean; legacy?: boolean } = {}) {
  const counts = { discovery: 0, status: 0, mutations: 0 }
  await page.addInitScript((mode) => localStorage.setItem('pi_zaya_local_retrieval_mode_v1', mode), options.preferred || 'bm25')
  await page.route(/^https?:\/\/[^/]+\/api\//, (route) => json(route, {}))
  await installAppShellMocks(page, { rootConversations: [conversation] })
  await installEmptyCitationShelfMock(page, { scopeId: '__default__', projectId: null })
  await installIdleReferenceMocks(page)
  const connected = { configured: true, connected: true, has_api_key: true, model: 'test-model', base_url: '' }
  const readiness = { overall: { status: 'ok', severity: 'ok', message: 'Ready' }, providers: { text: connected, vision: connected }, issues: [] }
  await page.route('**/api/settings', (route) => json(route, { model: 'test-model', has_api_key: true, connection: { text: connected, vision: connected, web_search: { available: false, enabled: false, has_api_key: false }, auto_route: false }, readiness, prefs: { ui_locale: 'en', theme: 'light', top_k: 6, temperature: 0.2, max_tokens: 1200 } }))
  await page.route('**/api/settings/readiness', (route) => json(route, readiness))
  await page.route(`**/api/conversations/${CONV}`, (route) => json(route, conversation))
  await page.route(`**/api/conversations/${CONV}/research-state`, (route) => json(route, { ok: true, state: null }))
  await page.route(`**/api/conversations/${CONV}/messages_page**`, (route) => json(route, { messages: [], has_more_before: false, oldest_loaded_id: null, newest_loaded_id: null }))
  await page.route(`**/api/conversations/${CONV}/messages`, (route) => json(route, []))
  await page.route('**/api/retrieval/local-component/discovery', async (route) => {
    counts.discovery += 1
    await json(route, options.legacy ? { detail: 'Not Found' } : { schema_version: 1, default_mode: 'bm25', show_mode_control: true, product_enabled: true, install_available: true, requires_status: Boolean(options.requiresStatus), component }, options.legacy ? 404 : 200)
  })
  await page.route('**/api/retrieval/local-component', async (route) => { counts.status += 1; await json(route, ready) })
  page.on('request', (request) => { if (/\/api\/retrieval\/local-component/.test(request.url()) && request.method() !== 'GET') counts.mutations += 1 })
  return counts
}

test('BM25 discovery does not initialize runtime health until the control is opened', async ({ page }) => {
  const counts = await install(page)
  await page.goto(`/?conversation=${CONV}`)
  const control = page.getByTestId('chat-local-retrieval-control')
  await expect(control).toBeVisible()
  expect(counts.discovery).toBeGreaterThan(0)
  expect(counts.status).toBe(0)
  await control.click()
  await expect.poll(() => counts.status).toBeGreaterThan(0)
  expect(counts.mutations).toBe(0)
})

test('retained hybrid preference still verifies real runtime readiness', async ({ page }) => {
  const counts = await install(page, { preferred: 'hybrid_local' })
  await page.goto(`/?conversation=${CONV}`)
  await expect(page.getByTestId('chat-local-retrieval-control')).toBeVisible()
  expect(counts.status).toBeGreaterThan(0)
  expect(counts.discovery).toBe(0)
  expect(await page.evaluate(() => localStorage.getItem('pi_zaya_local_retrieval_mode_v1'))).toBe('hybrid_local')
  expect(counts.mutations).toBe(0)
})

test('persisted lifecycle progress still requests authoritative status on restart', async ({ page }) => {
  const counts = await install(page, { requiresStatus: true })
  await page.goto(`/?conversation=${CONV}`)
  await expect(page.getByTestId('chat-local-retrieval-control')).toBeVisible()
  await expect.poll(() => counts.status).toBeGreaterThan(0)
  expect(counts.discovery).toBeGreaterThan(0)
  expect(counts.mutations).toBe(0)
})

test('an older server without discovery retains the existing verified status path', async ({ page }) => {
  const counts = await install(page, { legacy: true })
  await page.goto(`/?conversation=${CONV}`)
  await expect(page.getByTestId('chat-local-retrieval-control')).toBeVisible()
  expect(counts.discovery).toBeGreaterThan(0)
  expect(counts.status).toBeGreaterThan(0)
  expect(counts.mutations).toBe(0)
})
