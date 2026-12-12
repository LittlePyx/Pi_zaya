import { readFile } from 'node:fs/promises'
import { expect, test, type Page } from '@playwright/test'
import {
  READER_REGRESSION_SOURCE_NAME,
  READER_REGRESSION_SOURCE_PATH,
  readerRegressionDocResponse,
} from '../../src/testing/readerRegressionFixtures'
import {
  installAppShellMocks,
  installEmptyCitationShelfMock,
  installIdleReferenceMocks,
} from './mockAppShell'

test.beforeEach(async ({ page }) => {
  await installAppShellMocks(page)
  await installIdleReferenceMocks(page)
  await page.route('**/api/conversations**', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify([]) })
  })
  await page.route('**/api/references/citation-card-polish', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({}),
    })
  })
  await page.route('**/api/references/citation-meta', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({}),
    })
  })
  await page.route('**/api/references/bibliometrics', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({}),
    })
  })
  await page.route('**/api/references/reader/doc', async (route) => {
    await route.fulfill({
      status: 404,
      contentType: 'application/json',
      body: JSON.stringify({ detail: 'reader source fixture not configured' }),
    })
  })
  await page.route('**/api/library/quality/sources', async (route) => {
    const payload = route.request().postDataJSON() as { sources?: Array<{ source_path?: string, source_name?: string }> }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        requested: payload.sources?.length || 0,
        review_count: 0,
        items: (payload.sources || []).map((source) => ({
          source_path: source.source_path || '',
          source_name: source.source_name || '',
          conversion_quality: { status: 'good', has_review_issue: false, score: 98, issues: [] },
        })),
      }),
    })
  })
  await page.route('**/api/references/shelf/metadata/repair', async (route) => {
    const payload = route.request().postDataJSON() as { items?: Array<Record<string, unknown>> }
    const items = Array.isArray(payload.items) ? payload.items : []
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(shelfMetadataRepairFixture(items, true)),
    })
  })
  await mockEmptyCitationShelf(page)
})

const INTERNAL_ROUTE_READY_TIMEOUT_MS = 15_000

async function openMessageListRegressionPage(page: Page, path: string) {
  await page.goto(path)
  const scenario = new URL(path, 'http://playwright.local').searchParams.get('scenario')
    || 'structured-primary-rerank'
  // The regression page is a large lazy chunk. Windows runners can need more than the
  // normal assertion budget for its first cold transform, while later behavior remains fast.
  await expect(page.getByTestId('message-list-test-scenario')).toContainText(scenario, {
    timeout: INTERNAL_ROUTE_READY_TIMEOUT_MS,
  })
}

async function mockReaderDoc(page: Page) {
  await page.route('**/api/references/citation-meta', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({}),
    })
  })
  await page.route('**/api/references/bibliometrics', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({}),
    })
  })
  await page.route('**/api/references/reader/doc', async (route) => {
    const req = route.request()
    const payload = req.postDataJSON() as { source_path?: string } | undefined
    if (String(payload?.source_path || '').trim() !== READER_REGRESSION_SOURCE_PATH) {
      await route.fulfill({
        status: 404,
        contentType: 'application/json',
        body: JSON.stringify({ detail: 'unexpected source path' }),
      })
      return
    }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(readerRegressionDocResponse),
    })
  })
}

async function mockEmptyCitationShelf(page: Page) {
  await installEmptyCitationShelfMock(page, {
    scopeId: 'message-list-regression-project',
    projectId: 'message-list-regression-project',
  })
}

async function mockProjectCitationShelf(page: Page, initialItems: Array<Record<string, unknown>>) {
  let items = initialItems.map((item) => ({ ...item }))
  let open = true
  let revision = 7
  const patchPayloads: Array<{ items?: unknown[]; open?: boolean; allow_empty_overwrite?: boolean }> = []
  await page.route('**/api/chat/citation-shelf**', async (route) => {
    const request = route.request()
    if (request.method() === 'PATCH') {
      const payload = request.postDataJSON() as { items?: unknown[]; open?: boolean; allow_empty_overwrite?: boolean } | undefined
      patchPayloads.push(payload || {})
      if (Array.isArray(payload?.items) && (payload.items.length > 0 || payload.allow_empty_overwrite !== false)) {
        items = payload.items.filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
        revision += 1
      }
      open = Boolean(payload?.open)
    } else if (request.method() === 'DELETE') {
      items = []
      open = false
      revision = 0
    }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        version: 1,
        scope: 'project',
        scope_id: 'message-list-regression-project',
        project_id: 'message-list-regression-project',
        items,
        open,
        revision,
        created_at: 1710000000,
        updated_at: 1710000100,
      }),
    })
  })
  return patchPayloads
}

async function expandFocusedShelfDetails(page: Page) {
  const item = page.getByTestId('citation-shelf-item').first()
  await expect(item).toBeVisible()
  if ((await item.getAttribute('aria-expanded')) !== 'true') {
    await item.getByTestId('citation-shelf-item-title').click()
  }
}

async function openShelfOrganizeTools(page: Page) {
  const toggle = page.getByTestId('citation-shelf-organize-toggle')
  await expect(toggle).toBeVisible()
  if ((await toggle.getAttribute('aria-expanded')) !== 'true') {
    await toggle.click()
  }
}

function shelfMetadataRepairFixture(items: Array<Record<string, unknown>>, ready: boolean) {
  const readyQuality = {
    contract_version: 1,
    ok: true,
    status: 'ready',
    score: 100,
    missing_fields: [],
    issues: [],
    repairable: true,
    retryable: false,
    doi: '10.1109/TASSP.1988.1164940',
  }
  const unresolvedQuality = {
    contract_version: 1,
    ok: false,
    status: 'error',
    score: 44,
    missing_fields: ['doi', 'authors', 'venue'],
    issues: [
      { code: 'missing_doi', label: 'Missing DOI', field: 'doi', severity: 'warning' },
      { code: 'missing_authors', label: 'Missing authors', field: 'authors', severity: 'warning' },
      { code: 'missing_venue', label: 'Missing venue', field: 'venue', severity: 'warning' },
    ],
    repairable: true,
    retryable: true,
  }
  const quality = ready ? readyQuality : unresolvedQuality
  return {
    ok: true,
    requested: items.length,
    ready: ready ? items.length : 0,
    partial: ready ? 0 : items.length,
    retryable: ready ? 0 : items.length,
    failed: 0,
    changed: ready ? items.length : 0,
    persisted: ready ? 1 : 0,
    export_ready: ready ? items.length : 0,
    unresolved: ready ? 0 : items.length,
    impact: {
      requested: items.length,
      ready_before: 0,
      ready_after: ready ? items.length : 0,
      ready_delta: ready ? items.length : 0,
      export_ready_before: 0,
      export_ready_after: ready ? items.length : 0,
      export_ready_delta: ready ? items.length : 0,
      unresolved_after: ready ? 0 : items.length,
      summary_export_ready_after: ready ? items.length : 0,
      changed: ready ? items.length : 0,
      persisted: ready ? 1 : 0,
      before_avg_score: 44,
      after_avg_score: ready ? 100 : 44,
      score_delta: ready ? 56 : 0,
      fixed_issue_codes: ready ? [{ name: 'missing_doi', count: 1 }] : [],
      remaining_issue_codes: ready ? [] : [{ name: 'missing_doi', count: 1 }],
      changed_fields: ready ? [{ name: 'doi', count: 1 }] : [],
      repair_sources: ready ? [{ name: 'reference_index', count: 1 }] : [],
    },
    items: items.map((item, idx) => ({
      key: String(item.key || item.anchor || `repair-${idx}`),
      ok: ready,
      changed: ready,
      changed_fields: ready ? ['title', 'authors', 'venue', 'year', 'doi', 'doi_url'] : [],
      repair_status: ready ? 'repaired' : 'retryable',
      retryable: !ready,
      fixed_issue_codes: ready ? ['missing_doi', 'missing_authors', 'missing_venue'] : [],
      remaining_issue_codes: ready ? [] : ['missing_doi', 'missing_authors', 'missing_venue'],
      repair_sources: ready ? ['reference_index'] : [],
      before: unresolvedQuality,
      after: quality,
      meta: ready
        ? {
            ...item,
            title: 'The missing cone problem and low-pass distortion in optical serial sectioning microscopy',
            authors: 'Macias-Garza F, Bovik A C, Diller K R',
            venue: 'IEEE Transactions on Acoustics, Speech, and Signal Processing',
            year: '1988',
            doi: '10.1109/TASSP.1988.1164940',
            doi_url: 'https://doi.org/10.1109/TASSP.1988.1164940',
            journal_if: '1.2',
            journal_quartile: 'Q3',
            journal_if_source: 'fixture',
            summary_line: 'The abstract explains how missing spatial frequencies create low-pass distortion in optical serial sectioning microscopy.',
            summary_source: 'abstract',
            summary_provider: 'crossref',
            summary_quality: { contract_version: 1, ok: true, status: 'grounded', score: 94, source: 'abstract', provider: 'crossref', issues: [], export_ready: true },
            bibliometrics_checked: true,
            metadata_quality: readyQuality,
            metadata_repair_status: 'repaired',
            metadata_changed_fields: ['title', 'authors', 'venue', 'year', 'doi', 'doi_url'],
            metadata_repair_sources: ['reference_index'],
          }
        : {
            ...item,
            metadata_quality: unresolvedQuality,
            metadata_repair_status: 'retryable',
            metadata_changed_fields: [],
            metadata_repair_sources: [],
          },
      persisted: ready && idx === 0,
      persisted_targets: ready && idx === 0 ? ['reference_index'] : [],
    })),
  }
}

test('structured locate chip prefers the best evidence block over a wrong raw primary block', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__')

  const chip = page.locator('.kb-prov-locate-chip').first()
  await expect(chip).toBeVisible()
  await expect(chip).toHaveAttribute('data-kb-locate-block-id', 'eq-1')
  await expect(chip).toHaveAttribute('data-kb-locate-anchor-id', 'a-eq-1')

  await chip.click()

  const payload = page.getByTestId('message-list-open-payload')
  await expect(payload).toContainText('"blockId": "eq-1"')
  await expect(payload).toContainText('"anchorId": "a-eq-1"')
  await expect(payload).toContainText('"anchorKind": "equation"')
})

test('required segment without explicit anchor_kind still renders a strict locate chip', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=required-fallback-anchor')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('required-fallback-anchor')
  const chip = page.locator('.kb-prov-locate-chip').first()
  await expect(chip).toBeVisible()
  await expect(chip).toHaveAttribute('data-kb-locate-block-id', 'p-1')
  await expect(chip).toHaveAttribute('data-kb-locate-anchor-id', 'a-p-1')

  await chip.click()

  const payload = page.getByTestId('message-list-open-payload')
  await expect(payload).toContainText('"blockId": "p-1"')
  await expect(payload).toContainText('"anchorId": "a-p-1"')
  await expect(payload).toContainText('"visibleAlternatives"')
  await expect(payload).toContainText('"evidenceAlternatives"')
  await expect(payload).toContainText('"blockId": "p-2"')
})

test('figure panel locate chip remaps to the guide figure anchor', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=guide-figure-remap')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('guide-figure-remap')
  const chip = page.locator('.kb-prov-locate-chip').first()
  await expect(chip).toBeVisible()
  await expect(chip).toHaveAttribute('data-kb-locate-block-id', 'fig-1')
  await expect(chip).toHaveAttribute('data-kb-locate-anchor-id', 'a-fig-1')

  await chip.click()

  const payload = page.getByTestId('message-list-open-payload')
  await expect(payload).toContainText('"blockId": "fig-1"')
  await expect(payload).toContainText('"anchorId": "a-fig-1"')
  await expect(payload).toContainText('"anchorKind": "figure"')
})

test('formula locate chip remaps to the guide equation anchor', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=guide-formula-remap')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('guide-formula-remap')
  const chip = page.locator('.kb-prov-locate-chip').first()
  await expect(chip).toBeVisible()
  await expect(chip).toHaveAttribute('data-kb-locate-block-id', 'eq-1')
  await expect(chip).toHaveAttribute('data-kb-locate-anchor-id', 'a-eq-1')

  await chip.click()

  const payload = page.getByTestId('message-list-open-payload')
  await expect(payload).toContainText('"blockId": "eq-1"')
  await expect(payload).toContainText('"anchorId": "a-eq-1"')
  await expect(payload).toContainText('"anchorKind": "equation"')
})

test('library figure asset URL is not rewritten as inline math', async ({ page }) => {
  const expectedUrl = '/api/references/asset?path=F%3A%5Cresearch%5Ckb_chat%5Cassets%5Cpage_7_fig_3.png'
  await page.route('**/api/references/asset?path=*', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'image/svg+xml',
      body: '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="24"><rect width="32" height="24" fill="navy"/></svg>',
    })
  })
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=library-figure-asset-url')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('library-figure-asset-url')
  const image = page.getByRole('img', { name: 'NatPhoton Fig. 5' })
  await expect(image).toHaveAttribute('src', expectedUrl)
  await expect.poll(() => image.evaluate((node) => (node as HTMLImageElement).naturalWidth)).toBeGreaterThan(0)
})

test('render packet contract can drive body render and strict locate without top-level render fields', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=render-packet-contract')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('render-packet-contract')
  await expect(page.locator('body')).not.toContainText('[[CITE:')
  const citeChip = page.locator('.kb-cite-chip-sysb')
  await expect(citeChip).toHaveCount(1)
  await expect(citeChip.first()).toHaveText('[R1]')
  await citeChip.first().click()
  await expect(page.locator('.kb-cite-pop')).toBeVisible()
  await expect(page.locator('.kb-cite-pop')).toContainText('上游引用')
  await expect(page.getByTestId('citation-popover-explain')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-flow')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-claim')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-role')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-relation')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-citing-source')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-cited-source')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-takeaway')).toContainText('单次压缩光谱成像')
  await expect(page.getByTestId('citation-popover-system-b-trace')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-context')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-location')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-support')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-reference')).toContainText('Single-shot compressive spectral imaging')
  await expect(page.locator('.kb-cite-pop')).toContainText('Single-shot compressive spectral imaging')
  await expect(page.locator('.kb-cite-pop')).toContainText('DOI 10.1364/OE.15.014013')
  await expect(page.locator('.kb-cite-pop')).toContainText('被引 123')
  await expect(page.locator('.kb-cite-pop')).toContainText('IF 3.8')
  await expect(page.locator('.kb-cite-pop')).toContainText('JCR Q2')
  await expect(page.locator('.kb-cite-pop')).not.toContainText('Wrong Reference')
  await expect(page.locator('body')).toContainText('RenderPacket notice: this message should show notice without top-level fields.')
  const chip = page.locator('.kb-prov-locate-chip').first()
  await expect(chip).toBeVisible()
  await expect(chip).toHaveAttribute('data-kb-locate-block-id', 'eq-1')
  await expect(chip).toHaveAttribute('data-kb-locate-anchor-id', 'a-eq-1')

  await chip.click()

  const payload = page.getByTestId('message-list-open-payload')
  await expect(payload).toContainText('"blockId": "eq-1"')
  await expect(payload).toContainText('"anchorId": "a-eq-1"')
  await expect(payload).toContainText('"anchorKind": "equation"')

  await page.reload()
  await expect(page.getByTestId('message-list-test-scenario')).toContainText('render-packet-contract')
  await expect(page.locator('body')).not.toContainText('[[CITE:')
  await expect(page.locator('.kb-cite-chip-sysb')).toHaveCount(1)
  await expect(page.locator('.kb-cite-chip-sysb').first()).toHaveText('[R1]')
})

test('empty packet citation list stays authoritative when refs contain hits', async ({ page }) => {
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=render-packet-empty-citations')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('render-packet-empty-citations')
  const assistant = page.locator('.kb-msg-bubble-assistant').last()
  await expect(assistant).toContainText('The packet intentionally exposes no citation card [1].')
  await expect(assistant.locator('.kb-cite-chip')).toHaveCount(0)
  await expect(assistant.locator('.kb-cite-link-orphan')).toHaveText('[1]')
  await expect(assistant.locator('.kb-cite-link-orphan')).toHaveAttribute('href', '#kb-cite-stale-packet-1')
  await expect(assistant).not.toContainText('Stale top-level source')
  await expect(page.locator('.kb-cite-pop')).toHaveCount(0)
})

test('packet citation number and card copy do not follow refs ordering', async ({ page }) => {
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=render-packet-refs-order')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('render-packet-refs-order')
  const assistant = page.locator('.kb-msg-bubble-assistant').last()
  const citeChip = assistant.locator('.kb-cite-chip')
  await expect(citeChip).toHaveCount(1)
  await expect(citeChip).toHaveText('1')
  await expect(citeChip).toHaveAttribute('href', '#packet-order-anchor')

  await citeChip.click()
  await expect(page.getByTestId('citation-popover-system-a-takeaway')).toContainText(
    'The measured reconstruction result directly supports the method comparison stated in this answer.',
  )
  await expect(page.locator('.kb-cite-pop')).not.toContainText('Refs-authored takeaway must not replace packet copy.')
})

test('system B upstream reference citation is explicitly clickable and opens its card', async ({ page }) => {
  await page.setViewportSize({ width: 900, height: 600 })
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=render-packet-contract')

  const systemBChip = page.locator('.kb-cite-chip-sysb').first()
  await expect(systemBChip).toBeVisible()
  await expect(systemBChip).toHaveAttribute('href', /#kb-cite-/)
  await systemBChip.click()

  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await expect(popover).toHaveClass(/kb-cite-pop-system-b/)
  await expect(page.getByTestId('citation-popover-system-b-takeaway')).toContainText('单次压缩光谱成像')
  await expect(page.getByTestId('citation-popover-system-b-context')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-location')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-reference')).toContainText('Single-shot compressive spectral imaging')
  await expect(popover).toContainText('DOI 10.1364/OE.15.014013')
  await expect(popover).toContainText('被引 123')
  await expect(popover).toContainText('IF 3.8')
  await expect(popover).toContainText('JCR Q2')
  const popoverBox = await popover.boundingBox()
  const actions = popover.locator('.kb-cite-pop-actions')
  const actionsBox = await actions.boundingBox()
  expect(popoverBox).not.toBeNull()
  expect(actionsBox).not.toBeNull()
  expect((popoverBox?.y || 0) + (popoverBox?.height || 0)).toBeLessThanOrEqual(600)
  expect((actionsBox?.y || 0) + (actionsBox?.height || 0)).toBeLessThanOrEqual(600)
})

test('system B popover folds LLM citation-context summary into current-paper usage', async ({ page }) => {
  await mockReaderDoc(page)
  await page.route('**/api/references/citation-card-polish', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        citation_card_polish_status: 'full',
        citation_card_polish_source: 'llm',
        citation_card_polish_checked: true,
        citation_card_polish_route: 'system_b',
        citation_card_polish_fields: ['card_context_summary'],
        card_context_summary: '当前论文在介绍 SCI 背景时引用这项工作，用它补足单次压缩光谱成像的上游来源。',
      }),
    })
  })
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=render-packet-contract')

  const systemBChip = page.locator('.kb-cite-chip-sysb').first()
  await expect(systemBChip).toBeVisible()
  await systemBChip.click()

  await expect(page.getByTestId('citation-popover-system-b-context-summary')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-takeaway')).toContainText('单次压缩光谱成像的上游来源')
  await expect(page.getByTestId('citation-popover-system-b-context')).toHaveCount(0)
})

test('system B popover suppresses weak raw context without dropping metrics', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=weak-system-b-popover')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('weak-system-b-popover')
  const systemBChip = page.locator('.kb-cite-chip-sysb').first()
  await expect(systemBChip).toBeVisible()
  await systemBChip.click()

  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await expect(popover).toHaveClass(/kb-cite-pop-system-b/)
  await expect(popover).toContainText('上游参考文献')
  await expect(page.getByTestId('citation-popover-system-b-context')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-b-reference')).toContainText('The missing cone problem')
  await expect(popover).not.toContainText('##')
  await expect(popover).not.toContainText('Alessandro Zunino')
  await expect(popover).not.toContainText('No useful citation context')
  await expect(popover).toContainText('DOI 10.1117/12.7976703')
  await expect(popover).toContainText('22')
  await expect(popover).toContainText('IF 1.2')
  await expect(popover).toContainText('JCR Q4')
})

test('render packet hidden locate does not leak a visible locate chip', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=render-packet-hidden-locate')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('render-packet-hidden-locate')
  await expect(page.locator('body')).toContainText('This answer should not expose a hidden locate target.')
  await expect(page.locator('.kb-prov-locate-chip')).toHaveCount(0)
})

test('citation popover ignores stale async metadata after switching citations', async ({ page }) => {
  await page.route('**/api/references/citation-meta', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({}),
    })
  })
  await page.route('**/api/references/bibliometrics', async (route) => {
    const payload = route.request().postDataJSON() as { source_path?: string } | undefined
    const meta = (payload && typeof payload === 'object' && 'meta' in payload)
      ? (payload as { meta?: { sourcePath?: string, source_path?: string } }).meta
      : undefined
    const sourcePath = String(meta?.sourcePath || meta?.source_path || payload?.source_path || '')
    if (sourcePath.includes('slow-a')) {
      await new Promise((resolve) => setTimeout(resolve, 500))
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          title: 'Slow Metadata A',
          doi: '10.0000/slow-a',
          doi_url: 'https://doi.org/10.0000/slow-a',
        }),
      })
      return
    }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        title: 'Fast Metadata B',
        doi: '10.0000/fast-b',
        doi_url: 'https://doi.org/10.0000/fast-b',
      }),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=citation-hover-race')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('citation-hover-race')
  const citeChips = page.locator('.kb-cite-chip-sysb')
  await expect(citeChips).toHaveCount(2)
  await citeChips.nth(0).click()
  await expect(page.locator('.kb-cite-pop')).toBeVisible()
  await expect(page.locator('.kb-cite-pop')).toHaveClass(/kb-cite-pop-system-b/)
  await citeChips.nth(1).click()
  await expect(page.locator('.kb-cite-pop')).toContainText('Fast Metadata B')
  await page.waitForTimeout(650)
  await expect(page.locator('.kb-cite-pop')).toContainText('Fast Metadata B')
  await expect(page.locator('.kb-cite-pop')).not.toContainText('Slow Metadata A')
})

test('system A citation popover shows source location, evidence quote, and opens strict reader target', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=system-a-citation-popover')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('system-a-citation-popover')
  const citeChip = page.locator('.kb-cite-chip').first()
  await expect(citeChip).toBeVisible()
  await expect(citeChip).toHaveText('1')

  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await expect(popover).toHaveClass(/kb-cite-pop-system-a/)
  const compactMeta = page.getByTestId('citation-popover-system-a-compact-meta')
  await expect(compactMeta).toContainText('2. Method')
  await expect(compactMeta).not.toContainText('Fixture Paper / 2. Method')
  await expect(compactMeta).not.toContainText('sentence')
  await expect(page.getByTestId('citation-popover-system-a-location')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-a-evidence')).toContainText('Given a set of input multi-view images')
  await expect(page.getByTestId('citation-popover-system-a-claim')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-a-support')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-binding-status')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-card-quality')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-card-warning')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-a-source')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-a-anchor-kind')).toHaveCount(0)
  await expect(popover).toContainText('Fixture Paper')
  await expect(popover).toContainText('位置')
  await expect(popover).toContainText('2. Method')
  await expect(popover).not.toContainText('Fixture Paper / 2. Method')
  await expect(popover).toContainText('原文证据')
  await expect(popover).toContainText('Given a set of input multi-view images')
  await expect(popover).not.toContainText('Method section states the exact mechanism')

  await popover.getByRole('button', { name: '打开答案依据' }).click()
  const payload = page.getByTestId('message-list-open-payload')
  await expect(payload).toContainText('"blockId": "p-method-1"')
  await expect(payload).toContainText('"anchorId": "a-p-method-1"')
  await expect(payload).toContainText('"anchorKind": "sentence"')
  await expect(payload).toContainText('"strictLocate": true')
})

test('citation shelf persists under project scope across message-list conversations', async ({ page }) => {
  await mockReaderDoc(page)
  await mockEmptyCitationShelf(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=system-a-citation-popover')

  const citeChip = page.locator('.kb-cite-chip').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').last().click()
  await expect(page.getByTestId('citation-shelf')).toHaveClass(/translate-x-0/)
  await expect(page.getByTestId('citation-shelf-item')).toHaveCount(1)

  await page.waitForFunction(() => (
    window.localStorage.getItem('kb_cite_shelf:project:message-list-regression-project') || ''
  ).includes('Fixture Paper'))

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=required-fallback-anchor')
  await expect(page.getByTestId('message-list-test-scenario')).toContainText('required-fallback-anchor')
  await expect(page.getByTestId('citation-shelf-item')).toHaveCount(1)
  await expect(page.getByTestId('citation-shelf-item')).toContainText('Fixture Paper')
})

test('citation shelf restores backend project basket over stale empty local snapshot', async ({ page }) => {
  await mockReaderDoc(page)
  const patchPayloads = await mockProjectCitationShelf(page, [
    {
      key: 'backend-ref',
      anchor: 'backend-ref-anchor',
      main: 'Backend Project Paper',
      title: 'Backend Project Paper',
      sourceName: 'Backend Project Paper.pdf',
      sourcePath: READER_REGRESSION_SOURCE_PATH,
      raw: 'Backend persisted reference entry.',
      citeFmt: 'Backend persisted reference entry.',
      shelfItemKind: 'reference',
      shelfOrigin: 'reader_references',
      shelfExcerpt: 'Backend persisted reference entry.',
      shelfExcerptLabel: 'Reference entry',
      traceConvId: 'previous-conversation',
    },
  ])
  await page.addInitScript(() => {
    window.localStorage.setItem('kb_cite_shelf:project:message-list-regression-project', JSON.stringify({
      version: 4,
      revision: 99,
      updatedAt: Date.now() + 60000,
      open: false,
      items: [],
    }))
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=required-fallback-anchor')
  await expect(page.getByTestId('citation-shelf')).toHaveClass(/translate-x-0/)
  await expect(page.getByTestId('citation-shelf-item')).toHaveCount(1)
  await expect(page.getByTestId('citation-shelf-item')).toContainText('Backend Project Paper')
  await page.waitForTimeout(450)
  expect(patchPayloads.some((payload) => Array.isArray(payload.items) && payload.items.length === 0 && payload.allow_empty_overwrite === false)).toBe(false)

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=system-a-citation-popover')
  await expect(page.getByTestId('message-list-test-scenario')).toContainText('system-a-citation-popover')
  await expect(page.getByTestId('citation-shelf-item')).toHaveCount(1)
  await expect(page.getByTestId('citation-shelf-item')).toContainText('Backend Project Paper')
})

test('citation shelf ignores stale metadata repair after project scope switch', async ({ page }) => {
  await mockReaderDoc(page)
  await page.route('**/api/library/quality/sources', async (route) => {
    const payload = route.request().postDataJSON() as { sources?: Array<{ source_path?: string, source_name?: string }> }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        requested: payload.sources?.length || 0,
        review_count: 0,
        items: (payload.sources || []).map((source) => ({
          source_path: source.source_path || '',
          source_name: source.source_name || '',
          conversion_quality: { status: 'good', has_review_issue: false, score: 98, issues: [] },
        })),
      }),
    })
  })

  const weakQuality = {
    contract_version: 1,
    ok: false,
    status: 'error',
    score: 42,
    missing_fields: ['doi', 'authors'],
    issues: [{ code: 'missing_doi', label: 'Missing DOI', field: 'doi', severity: 'warning' }],
    repairable: true,
    retryable: true,
  }
  const readyQuality = {
    contract_version: 1,
    ok: true,
    status: 'ready',
    score: 100,
    missing_fields: [],
    issues: [],
    repairable: true,
    retryable: false,
    doi: '10.0000/fresh-b',
  }
  const shelfItem = (title: string, ready: boolean): Record<string, unknown> => ({
    key: 'shared-scope-ref',
    anchor: 'shared-scope-ref',
    main: title,
    title,
    sourceName: title,
    sourcePath: READER_REGRESSION_SOURCE_PATH,
    raw: `${title}.`,
    citeFmt: `${title}.`,
    shelfItemKind: 'reference',
    shelfOrigin: 'reader_references',
    metadataQuality: ready ? readyQuality : weakQuality,
    metadata_quality: ready ? readyQuality : weakQuality,
    metadataRepairStatus: ready ? 'ready' : 'retryable',
    metadata_repair_status: ready ? 'ready' : 'retryable',
    bibliometricsChecked: ready,
    bibliometrics_checked: ready,
    doi: ready ? '10.0000/fresh-b' : '',
    doiUrl: ready ? 'https://doi.org/10.0000/fresh-b' : '',
    doi_url: ready ? 'https://doi.org/10.0000/fresh-b' : '',
  })
  const projectItems = new Map<string, Array<Record<string, unknown>>>([
    ['stale-project-a', [shelfItem('Project A Original Title', false)]],
    ['stale-project-b', [shelfItem('Fresh Project B Paper', true)]],
  ])
  const projectOpen = new Map<string, boolean>([
    ['stale-project-a', true],
    ['stale-project-b', true],
  ])

  await page.route('**/api/chat/citation-shelf**', async (route) => {
    const request = route.request()
    const url = new URL(request.url())
    const payload = request.method() === 'PATCH'
      ? request.postDataJSON() as { project_id?: string | null; items?: unknown[]; open?: boolean } | undefined
      : undefined
    const projectId = String(url.searchParams.get('project_id') || payload?.project_id || 'stale-project-a')
    if (request.method() === 'PATCH') {
      if (Array.isArray(payload?.items)) {
        projectItems.set(projectId, payload.items.filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object')))
      }
      projectOpen.set(projectId, Boolean(payload?.open))
    } else if (request.method() === 'DELETE') {
      projectItems.set(projectId, [])
      projectOpen.set(projectId, false)
    }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        version: 1,
        scope: 'project',
        scope_id: projectId,
        project_id: projectId,
        items: projectItems.get(projectId) || [],
        open: projectOpen.get(projectId) ?? true,
        revision: 11,
        created_at: 1710000000,
        updated_at: 1710000100,
      }),
    })
  })

  let repairRequests = 0
  await page.route('**/api/references/shelf/metadata/repair', async (route) => {
    repairRequests += 1
    const payload = route.request().postDataJSON() as { items?: Array<Record<string, unknown>> }
    const items = Array.isArray(payload.items) ? payload.items : []
    await new Promise((resolve) => setTimeout(resolve, 650))
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        requested: items.length,
        ready: items.length,
        partial: 0,
        retryable: 0,
        failed: 0,
        changed: items.length,
        persisted: 0,
        export_ready: items.length,
        unresolved: 0,
        impact: {
          requested: items.length,
          ready_before: 0,
          ready_after: items.length,
          ready_delta: items.length,
          export_ready_before: 0,
          export_ready_after: items.length,
          export_ready_delta: items.length,
          unresolved_after: 0,
          summary_export_ready_after: items.length,
          changed: items.length,
          persisted: 0,
          before_avg_score: 42,
          after_avg_score: 100,
          score_delta: 58,
          fixed_issue_codes: [{ name: 'missing_doi', count: 1 }],
          remaining_issue_codes: [],
          changed_fields: [{ name: 'title', count: 1 }],
          repair_sources: [{ name: 'reference_index', count: 1 }],
        },
        items: items.map((item, idx) => ({
          key: String(item.key || `stale-${idx}`),
          ok: true,
          changed: true,
          changed_fields: ['title', 'doi'],
          repair_status: 'repaired',
          retryable: false,
          fixed_issue_codes: ['missing_doi'],
          remaining_issue_codes: [],
          repair_sources: ['reference_index'],
          after: readyQuality,
          meta: {
            ...item,
            title: 'STALE PROJECT A REPAIRED TITLE',
            main: 'STALE PROJECT A REPAIRED TITLE',
            doi: '10.0000/stale-a',
            doi_url: 'https://doi.org/10.0000/stale-a',
            metadata_quality: readyQuality,
            metadata_repair_status: 'repaired',
            metadata_changed_fields: ['title', 'doi'],
            metadata_repair_sources: ['reference_index'],
          },
        })),
      }),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=weak-system-b-popover&project=stale-project-a&switchProject=stale-project-b')
  await expect(page.getByTestId('message-list-current-project')).toContainText('stale-project-a')
  await expect(page.getByTestId('citation-shelf')).toHaveClass(/translate-x-0/)
  await expect(page.getByTestId('citation-shelf-item-title')).toContainText('Project A Original Title')
  await expect.poll(() => repairRequests).toBeGreaterThan(0)

  await page.getByTestId('message-list-switch-project-scope').click()
  await expect(page.getByTestId('message-list-current-project')).toContainText('stale-project-b')
  await expect(page.getByTestId('citation-shelf-item-title')).toContainText('Fresh Project B Paper')
  await page.waitForTimeout(800)
  await expect(page.getByTestId('citation-shelf-item-title')).toContainText('Fresh Project B Paper')
  await expect(page.getByTestId('citation-shelf')).not.toContainText('STALE PROJECT A REPAIRED TITLE')
  await expect(page.getByTestId('citation-shelf-repair-impact')).toHaveCount(0)
})

test('citation shelf item exposes source trail and can jump back to the answer', async ({ page }) => {
  await mockReaderDoc(page)
  await mockEmptyCitationShelf(page)
  await page.route('**/api/library/quality/sources', async (route) => {
    const payload = route.request().postDataJSON() as { sources?: Array<{ source_path?: string, source_name?: string }> }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        requested: payload.sources?.length || 0,
        review_count: 0,
        items: (payload.sources || []).map((source) => ({
          source_path: source.source_path || '',
          source_name: source.source_name || '',
          conversion_quality: { status: 'good', has_review_issue: false, score: 98, issues: [] },
        })),
      }),
    })
  })
  await page.route('**/api/references/shelf/metadata/repair', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ ok: true, requested: 0, ready: 0, partial: 0, failed: 0, items: [] }),
    })
  })
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=system-a-citation-popover')

  const citeChip = page.locator('.kb-cite-chip').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').last().click()
  await expect(popover).toBeHidden()

  const item = page.getByTestId('citation-shelf-item').first()
  await expect(item).toBeVisible()
  await expect(item).toHaveAttribute('aria-expanded', 'false')
  await expect(page.getByTestId('citation-shelf-source-trail')).toHaveCount(0)
  await expandFocusedShelfDetails(page)
  await expect(page.getByTestId('citation-shelf-source-trail')).toHaveCount(0)
  await openShelfOrganizeTools(page)

  const trail = page.getByTestId('citation-shelf-source-trail')
  await expect(trail).toBeVisible()
  await expect(trail).toContainText('Fixture Paper')
  await expect(trail).toContainText('2. Method')
  await expect(trail).toContainText(/#1|1/)
  await expect(page.getByTestId('citation-shelf-trail-open-source')).toBeVisible()
  await expect(page.getByTestId('citation-shelf-trail-open-message')).toBeVisible()

  await page.getByTestId('citation-shelf-trail-open-message').click()
  await expect(page.locator('[data-msg-id="1"]')).toHaveClass(/is-shelf-jump/)

  await item.getByTestId('citation-shelf-item-title').click()
  await expect(item).toHaveAttribute('aria-expanded', 'false')
  await expect(page.getByTestId('citation-shelf-source-trail')).toHaveCount(0)
  await item.getByTestId('citation-shelf-item-title').click()
  await expect(item).toHaveAttribute('aria-expanded', 'true')
  await expect(page.getByTestId('citation-shelf-source-trail')).toBeVisible()

  await page.locator('.kb-shelf-advanced-toggle').click()
  await page.getByTestId('citation-shelf-scope-paper').click()
  await expect(page.getByTestId('citation-shelf-item')).toHaveCount(1)
})

test('historical System B shelf item opens local full text and preserves citation discovery source', async ({ page }) => {
  await mockReaderDoc(page)
  const discoverySource = 'F:\\fixture\\NatPhoton-2019-Principles.en.md'
  await mockProjectCitationShelf(page, [
    {
      key: 'historical-system-b-library-match',
      main: '3D single-pixel video',
      num: 17,
      anchor: 'kb-cite-history-17',
      sourceName: 'NatPhoton-2019-Principles.en.md',
      sourcePath: discoverySource,
      raw: 'Zhang Y et al. 3D single-pixel video. J. Opt. 2016.',
      citeFmt: 'Zhang Y et al. 3D single-pixel video. J. Opt. 2016.',
      isInpaper: true,
      title: '3D single-pixel video',
      authors: 'Zhang Y, Edgar M, Sun B, et al',
      venue: 'Journal of Optics',
      year: '2016',
      doi: '10.1088/2040-8978/18/3/035203',
      doiUrl: 'https://doi.org/10.1088/2040-8978/18/3/035203',
      citationRoute: 'system_b',
      shelfItemKind: 'reference',
      shelfOrigin: 'reader_cross_reference',
      headingPath: 'Applications and future potential',
      locationLabel: 'Applications and future potential / p. 6',
      citationContext: 'The NatPhoton source cites 3D single-pixel video for photometric stereo [17].',
      bibliometricsChecked: true,
      libraryMatchStatus: 'in_library',
      libraryMatchConfidence: 0.99,
      libraryMatchMethod: 'doi',
      libraryMatchReason: 'doi_exact',
      libraryMatchPath: READER_REGRESSION_SOURCE_PATH,
      libraryMatchTitle: READER_REGRESSION_SOURCE_NAME,
      metadataQuality: { ok: true, status: 'ready', score: 100, issues: [] },
      tags: [],
      note: '',
    },
  ])

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=weak-system-b-popover&reader=1')
  const item = page.getByTestId('citation-shelf-item')
  await expect(item).toHaveCount(1)
  await expect(item.getByTestId('citation-shelf-library-match')).toContainText(/Library full text|库内全文/)

  await item.getByTestId('citation-shelf-open-source').click()
  await expect.poll(async () => {
    const raw = await page.getByTestId('message-list-open-payload').textContent()
    return JSON.parse(raw || '{}').sourcePath
  }).toBe(READER_REGRESSION_SOURCE_PATH)

  await openShelfOrganizeTools(page)
  await expandFocusedShelfDetails(page)
  await expect(item.getByTestId('citation-shelf-trace-row-fulltext')).toContainText(READER_REGRESSION_SOURCE_NAME)
  await expect(item.getByTestId('citation-shelf-trace-row-source')).toContainText('NatPhoton-2019-Principles.en.md')
  await expect(item.getByTestId('citation-shelf-trail-open-full-text')).toBeVisible()
  await expect(item.getByTestId('citation-shelf-trail-open-source')).toBeVisible()

  await item.getByTestId('citation-shelf-trail-open-source').click()
  await expect.poll(async () => {
    const raw = await page.getByTestId('message-list-open-payload').textContent()
    const payload = JSON.parse(raw || '{}')
    return { sourcePath: payload.sourcePath, snippet: payload.snippet }
  }).toEqual({
    sourcePath: discoverySource,
    snippet: 'The NatPhoton source cites 3D single-pixel video for photometric stereo [17].',
  })
})

test('historical System B shelf and async backfill hide a misbound summary from public exports', async ({ page }) => {
  const boydTitle = 'Distributed optimization and statistical learning via the alternating direction method of multipliers'
  const scinerfSummary = 'SCINeRF reconstructs a neural radiance field from one snapshot compressive image.'
  await mockProjectCitationShelf(page, [
    {
      key: 'historical-boyd-misbound-summary',
      main: boydTitle,
      num: 4,
      anchor: 'historical-boyd-r4',
      sourceName: '',
      sourcePath: 'F:\\private\\research\\CVPR-2024-SCINeRF.en.md',
      raw: `[4] Boyd et al. ${boydTitle}. Foundations and Trends in Machine Learning, 2011. doi:10.1561/2200000016.`,
      citeFmt: `[4] Boyd et al. ${boydTitle}. Foundations and Trends in Machine Learning, 2011. doi:10.1561/2200000016.`,
      isInpaper: true,
      citationRoute: 'system_b',
      shelfItemKind: 'reference',
      shelfOrigin: 'reader_references',
      title: boydTitle,
      authors: 'Stephen Boyd; Neal Parikh; Eric Chu; Borja Peleato; Jonathan Eckstein',
      venue: 'Foundations and Trends in Machine Learning',
      year: '2011',
      doi: '10.1561/2200000016',
      doiUrl: 'https://doi.org/10.1561/2200000016',
      summaryLine: scinerfSummary,
      summarySource: 'abstract',
      summaryProvider: 'crossref',
      bibliometricsChecked: true,
      libraryMatchStatus: 'not_in_library',
      metadataQuality: { ok: true, status: 'ready', score: 100, missing_fields: [], issues: [] },
      metadataExportAcceptance: { export_ready: true, missing_fields: [], issue_codes: [] },
      tags: [],
      note: '=HYPERLINK("https://example.invalid","open")',
    },
  ])
  let bibliometricsRequests = 0
  await page.route('**/api/references/bibliometrics', async (route) => {
    bibliometricsRequests += 1
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        title: 'SCINeRF: Neural Radiance Fields from a Snapshot Compressive Image',
        doi: '10.1109/cvpr52733.2024.01469',
        external_title: 'SCINeRF: Neural Radiance Fields from a Snapshot Compressive Image',
        external_doi: '10.1109/cvpr52733.2024.01469',
        summary_line: scinerfSummary,
        summary_source: 'abstract',
        summary_provider: 'crossref',
        summary_quality: { ok: true, status: 'grounded', score: 96 },
        bibliometrics_checked: true,
      }),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=weak-system-b-popover')
  const item = page.getByTestId('citation-shelf-item').filter({ hasText: boydTitle })
  await expect(item).toHaveCount(1)
  await expandFocusedShelfDetails(page)
  await expect(item.getByTestId('citation-shelf-summary')).not.toContainText(scinerfSummary)
  await expect.poll(() => bibliometricsRequests).toBeGreaterThan(0)
  await expect(item.getByTestId('citation-shelf-summary')).not.toContainText(scinerfSummary)

  await page.locator('.kb-shelf-advanced-toggle').click()
  await page.getByTestId('citation-shelf-add-visible').click()
  await page.getByTestId('citation-shelf-export-selected').click()

  const markdownDownloadPromise = page.waitForEvent('download')
  await page.getByTestId('citation-shelf-export-main-md').click()
  const markdownPath = await (await markdownDownloadPromise).path()
  expect(markdownPath).not.toBeNull()
  if (markdownPath) {
    const markdown = await readFile(markdownPath, 'utf8')
    expect(markdown).toContain(boydTitle)
    expect(markdown).not.toContain(scinerfSummary)
    expect(markdown).toContain('CVPR-2024-SCINeRF.en.md')
    expect(markdown).not.toContain('F:\\private\\research')
  }

  await expect(page.getByTestId('citation-shelf-export-main-csv').locator('xpath=..')).toContainText(/Download|下载/)
  const csvDownloadPromise = page.waitForEvent('download')
  await page.getByTestId('citation-shelf-export-main-csv').click()
  const csvPath = await (await csvDownloadPromise).path()
  expect(csvPath).not.toBeNull()
  if (csvPath) {
    const csv = await readFile(csvPath, 'utf8')
    expect(csv).toContain(boydTitle)
    expect(csv).not.toContain(scinerfSummary)
    expect(csv).toContain('CVPR-2024-SCINeRF.en.md')
    expect(csv).not.toContain('F:\\private\\research')
    expect(csv).toContain("'=HYPERLINK")
  }
})

test('citation shelf migrates legacy conversation storage into project shelf', async ({ page }) => {
  await mockEmptyCitationShelf(page)
  await page.addInitScript(() => {
    window.localStorage.setItem('kb_cite_shelf:message-list-regression:system-a-citation-popover', JSON.stringify({
      version: 4,
      revision: 1,
      updatedAt: Date.now(),
      open: true,
      items: [
        {
          key: 'legacy-migrated-ref',
          main: 'Legacy Migrated Paper',
          num: 1,
          anchor: 'legacy-migrated-ref',
          sourceName: 'Legacy Source',
          sourcePath: 'legacy-source.md',
          traceConvId: 'message-list-regression:system-a-citation-popover',
          raw: 'Legacy Migrated Paper. Journal of Migration. 2024. doi:10.1234/legacy.1',
          citeFmt: '[1] Legacy Migrated Paper. Journal of Migration. 2024. doi:10.1234/legacy.1',
          isInpaper: false,
          title: 'Legacy Migrated Paper',
          authors: 'Doe J',
          venue: 'Journal of Migration',
          year: '2024',
          doi: '10.1234/legacy.1',
          tags: ['legacy'],
          note: 'from legacy conversation shelf',
        },
      ],
    }))
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=system-a-citation-popover')
  await expect(page.getByTestId('citation-shelf-item')).toHaveCount(1)
  await expect(page.getByTestId('citation-shelf-item')).toContainText('Legacy Source')

  const storageState = await page.evaluate(() => ({
    project: window.localStorage.getItem('kb_cite_shelf:project:message-list-regression-project'),
    legacy: window.localStorage.getItem('kb_cite_shelf:message-list-regression:system-a-citation-popover'),
  }))
  expect(storageState.project || '').toContain('Legacy Migrated Paper')
  expect(storageState.legacy).toBeNull()
})

test('citation shelf reflects actual reader locate result after opening source', async ({ page }) => {
  await mockReaderDoc(page)
  let locateQualityCalls = 0
  await page.route('**/api/library/quality/reader-locate', async (route) => {
    locateQualityCalls += 1
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        item: {},
        summary: {
          available: true,
          status: 'good',
          summary: { total: 1, exact: 1, block: 0, degraded: 0, failed: 0, repairable: 0, strict_miss: 0, affected_sources: 1 },
          top_failures: [],
          recommended_sources: [],
        },
      }),
    })
  })
  await page.route('**/api/library/quality/sources', async (route) => {
    const payload = route.request().postDataJSON() as { sources?: Array<{ source_path?: string, source_name?: string }> }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        requested: payload.sources?.length || 0,
        review_count: 0,
        items: (payload.sources || []).map((source) => ({
          source_path: source.source_path || '',
          source_name: source.source_name || '',
          conversion_quality: { status: 'good', has_review_issue: false, score: 98, issues: [] },
        })),
      }),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=system-a-citation-popover&reader=1')
  await expect(page.getByTestId('message-list-test-scenario')).toContainText('system-a-citation-popover')

  const citeChip = page.locator('.kb-cite-chip').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').last().click()
  await expect(page.getByTestId('citation-shelf')).toHaveClass(/translate-x-0/)
  await expect(page.getByTestId('citation-shelf-source-open-quality')).toHaveCount(0)
  await expect(popover).toBeHidden()

  await page.getByTestId('citation-shelf-open-source').click()
  await expect(page.getByTestId('reader-locate-resolution')).toHaveText(/Exact target|Bound block|精确命中|绑定块/)
  await page.waitForTimeout(500)
  expect(locateQualityCalls).toBe(0)
  await expect(page.getByTestId('citation-shelf-source-open-quality')).toHaveCount(0)

  await page.locator('.kb-shelf-advanced-toggle').click()
  await page.getByTestId('citation-shelf-add-visible').click()
  await page.getByTestId('citation-shelf-export-selected').click()
  const csvDownloadPromise = page.waitForEvent('download')
  await page.getByTestId('citation-shelf-export-main-csv').click()
  const csvDownload = await csvDownloadPromise
  const csvPath = await csvDownload.path()
  expect(csvPath, 'CSV export should produce a downloadable file').not.toBeNull()
  if (csvPath) {
    const csv = await readFile(csvPath, 'utf8')
    expect(csv).toContain('title,authors,year,venue,doi,source,heading_path,location_label,page_start,page_end,excerpt,answer_claim,why_collected,note,tags,reference_num,citation_count,journal_if,journal_quartile,conference_tier,conference_ccf,summary')
    expect(csv).not.toContain('source_quality_status')
    expect(csv).not.toContain('source_quality_issues')
    expect(csv).not.toContain('source_open_status')
    expect(csv).not.toContain('trace_conversation_id')
    expect(csv).not.toContain('library_match_method')
    expect(csv).not.toContain('summary_quality_score')
  }
})

test('citation shelf recovers and persists a stale source locator without user repair', async ({ page }) => {
  await mockReaderDoc(page)
  const patchPayloads = await mockProjectCitationShelf(page, [{
    key: 'stale-source-locator',
    main: 'Fixture Paper / 2. Method',
    num: 1,
    anchor: 'stale-source-locator',
    sourceName: READER_REGRESSION_SOURCE_NAME,
    sourcePath: READER_REGRESSION_SOURCE_PATH,
    raw: 'Given a set of input multi-view images, NeRF transfers the pixels of the input images into rays.',
    citeFmt: 'Given a set of input multi-view images, NeRF transfers the pixels of the input images into rays.',
    isInpaper: false,
    citationRoute: 'system_a',
    title: 'Fixture Paper / 2. Method',
    headingPath: 'Fixture Paper / 2. Method',
    evidenceQuote: 'Given a set of input multi-view images, NeRF transfers the pixels of the input images into rays.',
    evidenceSource: 'retrieval_hit',
    blockId: 'p-method-stale',
    anchorId: 'a-p-method-stale',
    anchorKind: 'paragraph',
    bibliometricsChecked: true,
    metadataQuality: { ok: true, status: 'ready', score: 100, missing_fields: [], issues: [] },
    metadataExportAcceptance: { export_ready: true, missing_fields: [], issue_codes: [] },
    tags: [],
    note: '',
  }])
  let sourceRepairCalls = 0
  await page.route('**/api/library/quality/repair', async (route) => {
    sourceRepairCalls += 1
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ ok: true, requested: 1, repaired: 0, items: [] }),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=system-a-citation-popover&reader=1')
  const item = page.getByTestId('citation-shelf-item')
  await expect(item).toHaveCount(1)
  await item.getByTestId('citation-shelf-open-source').click()

  await expect.poll(async () => {
    const raw = await page.getByTestId('message-list-open-payload').textContent()
    const payload = JSON.parse(raw || '{}')
    return {
      locateMode: payload.locateMode,
      blockId: payload.blockId || '',
      strictLocate: payload.strictLocate,
    }
  }, { timeout: 15_000 }).toEqual({
    locateMode: 'heuristic',
    blockId: '',
    strictLocate: false,
  })
  await expect(page.locator('.kb-reader-content mark')).toContainText(
    'Given a set of input multi-view images, NeRF transfers the pixels of the input images into rays.',
    { timeout: 15_000 },
  )
  await expect.poll(() => patchPayloads.some((payload) => (
    Array.isArray(payload.items)
    && payload.items.some((entry) => {
      const record = entry as Record<string, unknown>
      return record.key === 'stale-source-locator'
        && record.blockId === 'p-method-1'
        && record.anchorId === 'a-p-method-1'
    })
  )), { timeout: 15_000 }).toBe(true)
  expect(sourceRepairCalls).toBe(0)
  await expect(item.getByTestId('citation-shelf-open-source')).toHaveAttribute(
    'title',
    /Open source|Open full text|打开原文|打开全文/,
  )

  await item.getByTestId('citation-shelf-open-source').click()
  await expect.poll(async () => {
    const raw = await page.getByTestId('message-list-open-payload').textContent()
    const payload = JSON.parse(raw || '{}')
    return {
      locateMode: payload.locateMode || '',
      blockId: payload.blockId,
      anchorId: payload.anchorId,
      strictLocate: payload.strictLocate,
    }
  }).toEqual({
    locateMode: '',
    blockId: 'p-method-1',
    anchorId: 'a-p-method-1',
    strictLocate: true,
  })
})

test('citation shelf batch-recovers same-paper locators before opening and keeps them after reload', async ({ page }) => {
  await mockReaderDoc(page)
  const methodQuote = 'Given a set of input multi-view images, NeRF transfers the pixels of the input images into rays.'
  const conclusionQuote = 'Our method achieves stable reconstruction from a single snapshot.'
  const initialItems = [
    {
      key: 'batch-stale-method',
      main: 'Fixture Paper / 2. Method',
      num: 1,
      anchor: 'batch-stale-method',
      sourceName: READER_REGRESSION_SOURCE_NAME,
      sourcePath: READER_REGRESSION_SOURCE_PATH,
      raw: methodQuote,
      citeFmt: methodQuote,
      isInpaper: false,
      citationRoute: 'system_a',
      title: 'Fixture Paper / 2. Method',
      headingPath: 'Fixture Paper / 2. Method',
      evidenceQuote: methodQuote,
      evidenceSource: 'retrieval_hit',
      blockId: 'stale-method-block',
      anchorId: 'stale-method-anchor',
      anchorKind: 'paragraph',
      bibliometricsChecked: true,
      metadataQuality: { ok: true, status: 'ready', score: 100, missing_fields: [], issues: [] },
      metadataExportAcceptance: { export_ready: true, missing_fields: [], issue_codes: [] },
      tags: [],
      note: '',
    },
    {
      key: 'batch-stale-conclusion',
      main: 'Fixture Paper / 3. Conclusion',
      num: 2,
      anchor: 'batch-stale-conclusion',
      sourceName: READER_REGRESSION_SOURCE_NAME,
      sourcePath: READER_REGRESSION_SOURCE_PATH,
      raw: conclusionQuote,
      citeFmt: conclusionQuote,
      isInpaper: false,
      citationRoute: 'system_a',
      title: 'Fixture Paper / 3. Conclusion',
      headingPath: 'Fixture Paper / 3. Conclusion',
      evidenceQuote: conclusionQuote,
      evidenceSource: 'retrieval_hit',
      blockId: 'stale-conclusion-block',
      anchorId: 'stale-conclusion-anchor',
      anchorKind: 'paragraph',
      bibliometricsChecked: true,
      metadataQuality: { ok: true, status: 'ready', score: 100, missing_fields: [], issues: [] },
      metadataExportAcceptance: { export_ready: true, missing_fields: [], issue_codes: [] },
      tags: [],
      note: '',
    },
  ]
  const patchPayloads = await mockProjectCitationShelf(page, initialItems)
  const maintenancePayloads: Array<{ items?: Array<Record<string, unknown>> }> = []
  await page.route('**/api/references/shelf/reader-locators/maintain', async (route) => {
    const payload = route.request().postDataJSON() as { items?: Array<Record<string, unknown>> }
    maintenancePayloads.push(payload)
    const requested = Array.isArray(payload.items) ? payload.items : []
    const locatorByKey: Record<string, Record<string, unknown>> = {
      'batch-stale-method': {
        block_id: 'p-method-1',
        anchor_id: 'a-p-method-1',
        anchor_kind: 'paragraph',
        heading_path: 'Fixture Paper / 2. Method',
        page_start: 2,
        page_end: 2,
      },
      'batch-stale-conclusion': {
        block_id: 'p-conclusion-1',
        anchor_id: 'a-p-conclusion-1',
        anchor_kind: 'paragraph',
        heading_path: 'Fixture Paper / 3. Conclusion',
        page_start: 3,
        page_end: 3,
      },
    }
    const results = requested.map((item) => {
      const key = String(item.key || '')
      const locator = locatorByKey[key] || {}
      const changed = String(item.block_id || '') !== String(locator.block_id || '')
      return {
        key,
        ok: true,
        changed,
        status: changed ? 'recovered' : 'ready',
        reason: changed ? 'unique_evidence_quote' : 'identity_valid',
        source_path: item.source_path,
        source_relocated: false,
        locator,
      }
    })
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        requested: requested.length,
        ready: requested.length,
        changed: results.filter((item) => item.changed).length,
        unresolved: 0,
        model_calls: 0,
        items: results,
      }),
    })
  })

  const path = '/__message_list_test__?scenario=system-a-citation-popover&reader=1'
  await openMessageListRegressionPage(page, path)
  await expect(page.getByTestId('citation-shelf-item')).toHaveCount(2)
  await expect.poll(() => maintenancePayloads.some((payload) => payload.items?.length === 2)).toBe(true)
  await expect.poll(() => patchPayloads.some((payload) => {
    if (!Array.isArray(payload.items) || payload.items.length !== 2) return false
    const byKey = new Map(payload.items.map((entry) => {
      const record = entry as Record<string, unknown>
      return [String(record.key || ''), record]
    }))
    return byKey.get('batch-stale-method')?.blockId === 'p-method-1'
      && byKey.get('batch-stale-conclusion')?.blockId === 'p-conclusion-1'
  }), { timeout: 15_000 }).toBe(true)

  await page.reload()
  await expect(page.getByTestId('message-list-test-scenario')).toContainText('system-a-citation-popover', {
    timeout: INTERNAL_ROUTE_READY_TIMEOUT_MS,
  })
  await expect(page.getByTestId('citation-shelf-item')).toHaveCount(2)
  await page.getByTestId('citation-shelf-open-source').nth(1).click()
  await expect.poll(async () => {
    const raw = await page.getByTestId('message-list-open-payload').textContent()
    const payload = JSON.parse(raw || '{}')
    return {
      blockId: payload.blockId,
      anchorId: payload.anchorId,
      strictLocate: payload.strictLocate,
      locateMode: payload.locateMode || '',
    }
  }).toEqual({
    blockId: 'p-conclusion-1',
    anchorId: 'a-p-conclusion-1',
    strictLocate: true,
    locateMode: '',
  })
})

test('citation shelf does not call source quality maintenance APIs for ordinary users', async ({ page }) => {
  await mockReaderDoc(page)
  await page.unroute('**/api/library/quality/sources').catch(() => {})
  let locateQualityCalls = 0
  let sourceQualityCalls = 0
  let sourceRepairCalls = 0
  await page.route('**/api/library/quality/reader-locate', async (route) => {
    locateQualityCalls += 1
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ ok: true, item: {}, summary: {} }),
    })
  })
  await page.route('**/api/library/quality/sources', async (route) => {
    sourceQualityCalls += 1
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ ok: true, requested: 0, review_count: 0, items: [] }),
    })
  })
  await page.route('**/api/library/quality/repair', async (route) => {
    sourceRepairCalls += 1
    await route.fulfill({
      status: 404,
      contentType: 'application/json',
      body: JSON.stringify({ detail: 'Not found' }),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=system-a-citation-popover&reader=1')
  await expect(page.getByTestId('message-list-test-scenario')).toContainText('system-a-citation-popover')
  const citeChip = page.locator('.kb-cite-chip').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').last().click()
  await expect(page.getByTestId('citation-shelf')).toHaveClass(/translate-x-0/)

  await page.waitForTimeout(700)
  expect(locateQualityCalls).toBe(0)
  expect(sourceQualityCalls).toBe(0)
  expect(sourceRepairCalls).toBe(0)
  await openShelfOrganizeTools(page)
  await expandFocusedShelfDetails(page)
  await expect(page.getByTestId('citation-shelf-source-open-quality')).toHaveCount(0)
})

test('citation shelf automatically repairs an unreadable source for ordinary users', async ({ page }) => {
  let sourceRepairCalls = 0
  await page.route('**/api/library/quality/repair', async (route) => {
    sourceRepairCalls += 1
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        requested: 1,
        repaired: 0,
        needs_reindex: false,
        items: [],
      }),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=system-a-citation-popover&reader=1')
  const citeChip = page.locator('.kb-cite-chip').first()
  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').last().click()
  const openSource = page.getByTestId('citation-shelf-open-source')
  await openSource.click()

  await expect.poll(() => sourceRepairCalls, { timeout: 15_000 }).toBe(1)
  await expect(page.getByTestId('citation-shelf-source-open-quality')).toHaveCount(0)
  await expect(openSource).toHaveAttribute('title', /Open source|打开原文/)
})

test('citation shelf advances source repair run and refreshes repaired locate state', async ({ page }) => {
  await page.addInitScript(() => {
    window.sessionStorage.setItem('kb.internal.showQualityDiagnostics', '1')
  })
  await page.route('**/api/references/citation-meta', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({}),
    })
  })
  await page.route('**/api/references/bibliometrics', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({}),
    })
  })
  await page.route('**/api/references/reader/doc', async (route) => {
    await route.fulfill({
      status: 404,
      contentType: 'application/json',
      body: JSON.stringify({ detail: 'reader source block index is stale' }),
    })
  })
  await page.route('**/api/library/quality/reader-locate', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        item: {},
        summary: {
          available: true,
          status: 'warning',
          summary: { total: 1, exact: 0, block: 0, degraded: 0, failed: 1, repairable: 1, strict_miss: 1, affected_sources: 1 },
          top_failures: [],
          recommended_sources: [],
        },
      }),
    })
  })

  let repaired = false
  let repairCalls = 0
  let advanceCalls = 0
  await page.route('**/api/library/quality/sources', async (route) => {
    const payload = route.request().postDataJSON() as { sources?: Array<{ source_path?: string, source_name?: string }> }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        requested: payload.sources?.length || 0,
        review_count: 0,
        items: (payload.sources || []).map((source) => ({
          source_path: source.source_path || '',
          source_name: source.source_name || '',
          pdf_path: '',
          md_path: source.source_path || '',
          md_exists: true,
          conversion_quality: {
            status: 'good',
            label: 'Ready',
            score: 98,
            summary: 'Ready',
            has_review_issue: false,
            issues: [],
            metrics: {},
            conversion_report: repaired
              ? {
                  available: true,
                  latest_repair_attempt: {
                    event: 'reader_locate_reindex_required',
                    status: 'reindex_pending',
                    action: 'reindex',
                    source: 'reader_locate_quality',
                    extra: { reader_locate_problem_count: 1 },
                  },
                }
              : { available: true, latest_repair_attempt: null },
          },
        })),
      }),
    })
  })
  await page.route('**/api/library/quality/repair', async (route) => {
    repairCalls += 1
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        repair_run_id: 'reader-locate-run-1',
        repair_run: {
          run_id: 'reader-locate-run-1',
          status: 'reindex_pending',
          phase: 'reindex_pending',
          created_at: 1,
          updated_at: 1,
          requested: 1,
          enqueued: 0,
          repaired: 0,
          failed: 0,
          skipped_busy: 0,
          needs_reindex: true,
          target_names: ['Fixture Paper'],
          target_sources: [READER_REGRESSION_SOURCE_PATH],
          detail: 'Reader locate source anchors need index refresh.',
        },
        requested: 1,
        enqueued: 0,
        repaired: 0,
        needs_reindex: true,
        skipped_busy: 0,
        failed: 0,
        impact: {
          requested: 1,
          repaired: 0,
          improved: 0,
          enqueued: 0,
          skipped_busy: 0,
          failed: 0,
          needs_reindex: true,
          reader_locate_reindex: 1,
          before_avg_score: 98,
          after_avg_score: 98,
          score_delta: 0,
        },
        items: [{
          source_path: READER_REGRESSION_SOURCE_PATH,
          source_name: 'Fixture Paper',
          pdf_name: '',
          pdf_path: '',
          md_path: READER_REGRESSION_SOURCE_PATH,
          ok: true,
          enqueued: false,
          skipped_busy: false,
          error: '',
          task_id: '',
          reader_locate_reindex_required: true,
        }],
      }),
    })
  })
  await page.route('**/api/library/quality/repair-runs/*/advance', async (route) => {
    advanceCalls += 1
    repaired = true
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        advanced: true,
        waiting: false,
        item: {
          run_id: 'reader-locate-run-1',
          status: 'completed',
          phase: 'verification_passed',
          created_at: 1,
          updated_at: 2,
          requested: 1,
          enqueued: 0,
          repaired: 0,
          failed: 0,
          skipped_busy: 0,
          needs_reindex: true,
          reindexed: true,
          target_names: ['Fixture Paper'],
          target_sources: [READER_REGRESSION_SOURCE_PATH],
          verification: { type: 'reader_locate_repair', status: 'passed', quality_ok: true },
          detail: 'Reader locate verification passed.',
        },
        reindex: { ok: true },
        detail: 'quality repair run advanced',
      }),
    })
  })
  await page.route('**/api/library/reindex', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ ok: true }),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=system-a-citation-popover&reader=1')
  await expect(page.getByTestId('message-list-test-scenario')).toContainText('system-a-citation-popover')

  const citeChip = page.locator('.kb-cite-chip').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').last().click()
  await expect(page.getByTestId('citation-shelf')).toHaveClass(/translate-x-0/)
  await expect(popover).toBeHidden()

  await openShelfOrganizeTools(page)
  await expandFocusedShelfDetails(page)
  await page.getByTestId('citation-shelf-open-source').click()
  await expect.poll(() => repairCalls).toBeGreaterThan(0)
  await expect.poll(() => advanceCalls).toBeGreaterThan(0)
  await expandFocusedShelfDetails(page)
  await expect(page.getByTestId('citation-shelf-source-open-quality')).toContainText('已修复，重新校验')
  await expect(page.getByTestId('citation-shelf-source-open-quality')).toHaveClass(/is-partial/)
})

test('citation shelf hydrates persisted quality-center metadata on open', async ({ page }) => {
  await page.route('**/api/references/citation-meta', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({}),
    })
  })
  await page.route('**/api/library/quality/sources', async (route) => {
    const payload = route.request().postDataJSON() as { sources?: Array<{ source_path?: string, source_name?: string }> }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        requested: payload.sources?.length || 0,
        review_count: 0,
        items: (payload.sources || []).map((source) => ({
          source_path: source.source_path || '',
          source_name: source.source_name || '',
          conversion_quality: { status: 'good', has_review_issue: false, score: 98, issues: [] },
        })),
      }),
    })
  })
  let bibliometricsRequests = 0
  await page.route('**/api/references/bibliometrics', async (route) => {
    bibliometricsRequests += 1
    const payload = route.request().postDataJSON() as { meta?: Record<string, unknown> } | undefined
    const meta = payload?.meta || {}
    if (bibliometricsRequests === 1) {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({}),
      })
      return
    }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ...meta,
        title: 'The missing cone problem and low-pass distortion in optical serial sectioning microscopy',
        authors: 'Macias-Garza F, Bovik A C, Diller K R',
        venue: 'IEEE Transactions on Acoustics, Speech, and Signal Processing',
        year: '1988',
        doi: '10.1109/TASSP.1988.1164940',
        doi_url: 'https://doi.org/10.1109/TASSP.1988.1164940',
        journal_if: '1.2',
        journal_quartile: 'Q3',
        journal_if_source: 'fixture',
        citation_count: 42,
        citation_source: 'Crossref',
        summary_line: 'The abstract explains how missing spatial frequencies create low-pass distortion in optical serial sectioning microscopy.',
        summary_source: 'abstract',
        summary_provider: 'crossref',
        summary_quality: { contract_version: 1, ok: true, status: 'grounded', score: 94, source: 'abstract', provider: 'crossref', issues: [], export_ready: true },
        bibliometrics_checked: true,
        metadata_quality: { contract_version: 1, ok: true, status: 'ready', score: 100, missing_fields: [], issues: [], repairable: true, retryable: false, doi: '10.1109/TASSP.1988.1164940' },
        metadata_repair_status: 'ready',
        metadata_changed_fields: ['title', 'authors', 'venue', 'year', 'doi', 'doi_url'],
        metadata_repair_sources: ['reference_index'],
      }),
    })
  })
  let repairRequests = 0
  await page.route('**/api/references/shelf/metadata/repair', async (route) => {
    repairRequests += 1
    const payload = route.request().postDataJSON() as { items?: Array<Record<string, unknown>> }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(shelfMetadataRepairFixture(payload.items || [], false)),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=weak-system-b-popover')
  await expect(page.getByTestId('message-list-test-scenario')).toContainText('weak-system-b-popover')
  const citeChip = page.locator('.kb-cite-chip-sysb').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await expect.poll(() => bibliometricsRequests).toBeGreaterThan(0)
  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').nth(2).click()
  const shelf = page.getByTestId('citation-shelf')
  await expect(shelf).toHaveClass(/translate-x-0/)
  await expect.poll(() => bibliometricsRequests).toBeGreaterThan(1)
  await expect(page.getByTestId('citation-shelf-item-title')).toContainText('The missing cone problem')
  await expect(page.getByTestId('citation-shelf-item-venue')).toContainText('IEEE Transactions on Acoustics, Speech, and Signal Processing')
  await expect(page.getByTestId('citation-shelf-item-venue')).toContainText('1988')
  await expect(page.getByTestId('citation-shelf-item-venue')).toContainText('IF 1.2')
  await expect(page.getByTestId('citation-shelf-item-venue')).toContainText('JCR Q3')
  await expect(page.getByTestId('citation-shelf-item-venue')).toContainText('被引 42')
  await expandFocusedShelfDetails(page)
  await expect(page.getByTestId('citation-shelf-item-venue')).toContainText('IF 1.2')
  await expect(page.getByTestId('citation-shelf-item-venue')).toContainText('JCR Q3')
  await expect(page.getByTestId('citation-shelf-item-venue')).toContainText('被引 42')
  await expect(shelf.locator('.kb-shelf-doi-link')).toContainText('10.1109/TASSP.1988.1164940')
  await openShelfOrganizeTools(page)
  await expect(page.getByTestId('citation-shelf-readiness')).toContainText(/1\/1/)
  await expect(shelf.locator('.kb-shelf-quality-chip')).toHaveCount(0)
  await expect(shelf.getByTestId('citation-shelf-repair')).toHaveCount(0)
  await expect(page.getByTestId('citation-shelf-summary-quality')).toHaveCount(0)
  expect(repairRequests).toBeLessThanOrEqual(1)
})

test('citation shelf exposes retry when abstract providers fail transiently', async ({ page }) => {
  await page.route('**/api/references/citation-meta', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: '{}' })
  })
  await page.route('**/api/references/bibliometrics', async (route) => {
    const payload = route.request().postDataJSON() as { meta?: Record<string, unknown> } | undefined
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ...(payload?.meta || {}),
        summary_line: '',
        summary_source: '',
        summary_provider: '',
        summary_fetch_status: 'retryable',
        summary_fetch_providers: {
          crossref: 'not_provided',
          semantic_scholar: 'failed',
        },
        bibliometrics_checked: true,
      }),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=weak-system-b-popover')
  const citeChip = page.locator('.kb-cite-chip-sysb').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').nth(2).click()
  await expect(page.getByTestId('citation-shelf')).toHaveClass(/translate-x-0/)
  await expandFocusedShelfDetails(page)
  await expect(page.getByTestId('citation-shelf-summary-retry')).toBeVisible()
})

test('citation popover upgrades to waited LLM polish when it is ready', async ({ page }) => {
  await mockReaderDoc(page)
  let observedWaitSeconds = 0
  let observedPolishCalls = 0
  await page.route('**/api/references/citation-card-polish', async (route) => {
    observedPolishCalls += 1
    const payload = route.request().postDataJSON() as { wait_s?: number } | undefined
    observedWaitSeconds = Number(payload?.wait_s || 0)
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        citation_card_polish_status: 'full',
        citation_card_polish_source: 'llm',
        citation_card_polish_checked: true,
        card_takeaway: 'LLM polished: this evidence explains how multi-view images become a checkable reconstruction basis.',
        card_view: {
          version: 1,
          route: 'system_a',
          kind: 'answer_evidence',
          header: { kicker: '答案依据', title: 'Fixture Paper', subtitle: '2. Method' },
          sections: [
            {
              id: 'takeaway',
              label: 'LLM section',
              text: 'LLM polished: this evidence explains how multi-view images become a checkable reconstruction basis.',
              kind: 'insight',
              hint: '',
              tone: 'primary',
            },
            { id: 'locator', label: '原文位置', text: '2. Method', kind: 'locator', hint: '', tone: '' },
            {
              id: 'evidence',
              label: '原文证据',
              text: 'Given a set of input multi-view images, the method builds a reconstruction basis.',
              kind: 'quote',
              hint: '',
              tone: '',
            },
          ],
          summary: 'LLM polished: this evidence explains how multi-view images become a checkable reconstruction basis.',
          quality: { label: 'polished', score: 0.9, flags: [], warning: '' },
        },
      }),
    })
  })
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=system-a-citation-popover')

  const citeChip = page.locator('.kb-cite-chip').first()
  await expect(citeChip).toBeVisible()
  await page.waitForTimeout(350)
  expect(observedPolishCalls).toBe(0)
  await citeChip.click()

  await expect(page.getByTestId('citation-popover-system-a-takeaway')).toContainText('LLM section')
  await expect(page.getByTestId('citation-popover-system-a-takeaway')).toContainText('LLM polished')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).toContainText('Given a set of input multi-view images')
  expect(observedPolishCalls).toBe(1)
  expect(observedWaitSeconds).toBeGreaterThan(0)
})

test('citation popover and shelf prefer card_view over legacy fallback fields', async ({ page }) => {
  await mockReaderDoc(page)
  await page.route('**/api/references/shelf/metadata/repair', async (route) => {
    const payload = route.request().postDataJSON() as { items?: Array<Record<string, unknown>> }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(shelfMetadataRepairFixture(payload.items || [], false)),
    })
  })
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=card-view-priority-popover')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('card-view-priority-popover')
  const citeChip = page.locator('.kb-cite-chip').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()

  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await expect(popover).toContainText('Clean Card Title')
  await expect(popover).toContainText('Clean Method Section')
  await expect(page.getByTestId('citation-popover-system-a-takeaway')).toContainText('Key point')
  await expect(page.getByTestId('citation-popover-system-a-takeaway')).toContainText('Polished card-view takeaway')
  await expect(page.getByTestId('citation-popover-system-a-compact-meta')).toContainText('Clean Method Section')
  await expect(page.getByTestId('citation-popover-system-a-location')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-a-evidence')).toContainText('Source evidence')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).toContainText('ray tracing operation')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).toContainText('wave propagation of distance -z')
  await expect(page.getByTestId('citation-popover-system-a-support')).toContainText('Why it supports the answer')
  await expect(page.getByTestId('citation-popover-system-a-support')).toContainText('ray-tracing and wave-propagation mechanism')
  await expect(popover).not.toContainText('Legacy fallback takeaway')
  await expect(popover).not.toContainText('Legacy markdown evidence')

  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').nth(2).click()
  const shelfItem = page.getByTestId('citation-shelf-item').filter({ hasText: 'Clean Card Title' })
  await expect(shelfItem).toHaveCount(1)
  await shelfItem.getByTestId('citation-shelf-item-title').click()
  const shelfSummary = shelfItem.getByTestId('citation-shelf-summary')
  await expect(shelfSummary).toContainText('证据说明')
  await expect(shelfSummary).toContainText('证据卡片')
  await expect(shelfSummary).toContainText('Polished card-view takeaway')
  await expect(shelfItem.getByTestId('citation-shelf-summary-quality')).toHaveCount(0)
})

test('citation popover keeps compact evidence while reader receives the continuous locator passage', async ({ page }) => {
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=card-view-priority-popover')

  const citeChip = page.locator('.kb-cite-chip').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()

  const popover = page.locator('.kb-cite-pop')
  const evidence = page.getByTestId('citation-popover-system-a-evidence')
  await expect(evidence).toContainText('ray tracing operation')
  await expect(evidence).toContainText('wave propagation of distance -z')
  await expect(evidence).not.toContainText('continuous source paragraph')

  await popover.locator('.kb-cite-pop-action-primary').click()
  const payload = page.getByTestId('message-list-open-payload')
  await expect(payload).toContainText('continuous source paragraph')
  await expect(payload).toContainText('ray tracing operation')
  await expect(payload).toContainText('wave propagation of distance -z')
  await expect(payload).toContainText('"blockId": "p-card-view-priority-method"')
  await expect(payload).toContainText('"anchorId": "a-card-view-priority-method"')
  await expect(payload).toContainText('"anchorKind": "paragraph"')
  await expect(payload).toContainText('"strictLocate": true')
})

test('citation shelf export auto-completes metadata before download', async ({ page }) => {
  await mockReaderDoc(page)
  await page.route('**/api/library/quality/sources', async (route) => {
    const payload = route.request().postDataJSON() as { sources?: Array<{ source_path?: string, source_name?: string }> }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        requested: payload.sources?.length || 0,
        review_count: 0,
        items: (payload.sources || []).map((source) => ({
          source_path: source.source_path || '',
          source_name: source.source_name || '',
          conversion_quality: { status: 'good', has_review_issue: false, score: 96, issues: [] },
        })),
      }),
    })
  })

  let repairCalls = 0
  await page.route('**/api/references/shelf/metadata/repair', async (route) => {
    repairCalls += 1
    const payload = route.request().postDataJSON() as { items?: Array<Record<string, unknown>> }
    const items = Array.isArray(payload.items) ? payload.items : []
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(shelfMetadataRepairFixture(items, repairCalls >= 2)),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=weak-system-b-popover')
  await expect(page.getByTestId('message-list-test-scenario')).toContainText('weak-system-b-popover')

  const citeChip = page.locator('.kb-cite-chip-sysb').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()

  const firstRepairRequest = page.waitForRequest('**/api/references/shelf/metadata/repair')
  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').nth(2).click()
  await firstRepairRequest

  const shelf = page.getByTestId('citation-shelf')
  await expect(shelf).toHaveClass(/translate-x-0/)
  await openShelfOrganizeTools(page)
  await expect(shelf.getByTestId('citation-shelf-repair')).toBeVisible()
  await expect(popover).toBeHidden()

  await page.locator('.kb-shelf-advanced-toggle').click()
  await page.getByTestId('citation-shelf-add-visible').click()
  await expect(page.getByTestId('citation-shelf-batch-count')).toContainText('1')
  await page.getByTestId('citation-shelf-export-selected').click()
  const exportRepairRequest = page.waitForRequest('**/api/references/shelf/metadata/repair')
  const bibDownloadPromise = page.waitForEvent('download')
  await page.getByTestId('citation-shelf-export-main-bib').click()
  const exportRepairPayload = (await exportRepairRequest).postDataJSON() as { items?: Array<Record<string, unknown>> }
  expect(exportRepairPayload.items).toHaveLength(1)
  const bibDownload = await bibDownloadPromise
  const bibPath = await bibDownload.path()
  expect(bibPath, 'BibTeX export should produce a downloadable file').not.toBeNull()
  if (bibPath) {
    const bib = await readFile(bibPath, 'utf8')
    expect(bib).toContain('title={The missing cone problem and low-pass distortion in optical serial sectioning microscopy}')
    expect(bib).toContain('author={Macias-Garza F and Bovik A C and Diller K R}')
    expect(bib).toContain('journal={IEEE Transactions on Acoustics, Speech, and Signal Processing}')
    expect(bib).toContain('doi={10.1109/tassp.1988.1164940}')
  }
  await expandFocusedShelfDetails(page)
  await expect(shelf.locator('.kb-shelf-doi-link')).toContainText('10.1109/TASSP.1988.1164940')
  await expect(page.getByTestId('citation-shelf-export-preflight')).toHaveCount(0)
})

test('citation shelf export omits rejected metadata when automatic repair is unavailable', async ({ page }) => {
  await mockReaderDoc(page)
  let repairCalls = 0
  await page.route('**/api/references/shelf/metadata/repair', async (route) => {
    repairCalls += 1
    const payload = route.request().postDataJSON() as { items?: Array<Record<string, unknown>> }
    const items = Array.isArray(payload.items) ? payload.items : []
    if (repairCalls === 1) {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(shelfMetadataRepairFixture(items, false)),
      })
      return
    }
    await route.fulfill({
      status: 503,
      contentType: 'application/json',
      body: JSON.stringify({ detail: 'temporary repair outage' }),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=weak-system-b-popover')
  const citeChip = page.locator('.kb-cite-chip-sysb').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()

  const initialRepairRequest = page.waitForRequest('**/api/references/shelf/metadata/repair')
  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').nth(2).click()
  await initialRepairRequest

  await expect(page.getByTestId('citation-shelf')).toHaveClass(/translate-x-0/)
  await page.locator('.kb-shelf-advanced-toggle').click()
  await page.getByTestId('citation-shelf-add-visible').click()
  await page.getByTestId('citation-shelf-export-selected').click()

  const failedRepairResponse = page.waitForResponse('**/api/references/shelf/metadata/repair')
  const bibDownloadPromise = page.waitForEvent('download')
  await page.getByTestId('citation-shelf-export-main-bib').click()
  expect((await failedRepairResponse).status()).toBe(503)
  const bibDownload = await bibDownloadPromise
  const bibPath = await bibDownload.path()
  expect(bibPath, 'BibTeX export should continue with safe fields').not.toBeNull()
  if (bibPath) {
    const bib = await readFile(bibPath, 'utf8')
    expect(bib).toContain('file={NatPhoton-2025-Structured detection for simultaneous super-resolution and optical sectioning in laser scanning microscopy.pdf}')
    expect(bib).not.toContain('10.1117/12.7976703')
    expect(bib).not.toContain('author={')
    expect(bib).not.toContain('journal={')
    expect(bib).not.toContain('volume={')
    expect(bib).not.toMatch(/pending|failed|retryable|待核验|核验失败/i)
  }
  await expect(page.getByTestId('citation-shelf-export-preflight')).toHaveCount(0)
  await expect(page.locator('.ant-message')).not.toContainText(/自动补全暂时失败|auto-complete is temporarily unavailable/i)
})

test('citation shelf copy auto-completes metadata before writing clipboard citations', async ({ page }) => {
  await mockReaderDoc(page)
  await page.context().grantPermissions(['clipboard-read', 'clipboard-write'])
  let repairCalls = 0
  await page.route('**/api/references/shelf/metadata/repair', async (route) => {
    repairCalls += 1
    const payload = route.request().postDataJSON() as { items?: Array<Record<string, unknown>> }
    const items = Array.isArray(payload.items) ? payload.items : []
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(shelfMetadataRepairFixture(items, repairCalls >= 2)),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=weak-system-b-popover')
  await expect(page.getByTestId('message-list-test-scenario')).toContainText('weak-system-b-popover')

  const citeChip = page.locator('.kb-cite-chip-sysb').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()

  const firstRepairRequest = page.waitForRequest('**/api/references/shelf/metadata/repair')
  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').nth(2).click()
  await firstRepairRequest

  const shelf = page.getByTestId('citation-shelf')
  await expect(shelf).toHaveClass(/translate-x-0/)
  await openShelfOrganizeTools(page)
  await page.locator('.kb-shelf-advanced-toggle').click()
  await page.getByTestId('citation-shelf-add-visible').click()
  await expect(page.getByTestId('citation-shelf-batch-count')).toContainText('1')
  await page.getByTestId('citation-shelf-export-selected').click()

  const copyRepairRequest = page.waitForRequest('**/api/references/shelf/metadata/repair')
  await page.getByTestId('citation-shelf-export-copy-bibtex').click()
  const copyRepairPayload = (await copyRepairRequest).postDataJSON() as { items?: Array<Record<string, unknown>> }
  expect(copyRepairPayload.items?.length || 0).toBeGreaterThan(0)

  await expect.poll(async () => page.evaluate(() => navigator.clipboard.readText())).toContain(
    'title={The missing cone problem and low-pass distortion in optical serial sectioning microscopy}',
  )
  const copied = await page.evaluate(() => navigator.clipboard.readText())
  expect(copied).toContain('author={Macias-Garza F and Bovik A C and Diller K R}')
  expect(copied).toContain('journal={IEEE Transactions on Acoustics, Speech, and Signal Processing}')
  expect(copied).toContain('doi={10.1109/tassp.1988.1164940}')
  expect(copied).not.toContain('[Unknown Authors]')
  expect(copied).not.toContain('20xx')
})

test('citation shelf consumes metadata repair quality and clears review chips', async ({ page }) => {
  await mockReaderDoc(page)
  await page.route('**/api/library/quality/sources', async (route) => {
    const payload = route.request().postDataJSON() as { sources?: Array<{ source_path?: string, source_name?: string }> }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        requested: payload.sources?.length || 0,
        review_count: 0,
        items: (payload.sources || []).map((source) => ({
          source_path: source.source_path || '',
          source_name: source.source_name || '',
          conversion_quality: { status: 'good', has_review_issue: false, score: 96, issues: [] },
        })),
      }),
    })
  })
  let repairRequestCount = 0
  await page.route('**/api/references/shelf/metadata/repair', async (route) => {
    repairRequestCount += 1
    const payload = route.request().postDataJSON() as { items?: Array<Record<string, unknown>> }
    const items = Array.isArray(payload.items) ? payload.items : []
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        requested: items.length,
        ready: items.length,
        partial: 0,
        retryable: 0,
        failed: 0,
        changed: items.length,
        persisted: 1,
        export_ready: items.length,
        unresolved: 0,
        acceptance: {
          contract_version: 1,
          requested: items.length,
          quality_ok: true,
          metadata_ready_before: 0,
          metadata_ready_after: items.length,
          metadata_ready_delta: items.length,
          export_ready_before: 0,
          export_ready_after: items.length,
          export_ready_delta: items.length,
          summary_export_ready_after: items.length,
          retryable: 0,
          failed: 0,
          unresolved_after: 0,
          remaining_fields: [],
          remaining_issue_codes: [],
        },
        verification: {
          type: 'shelf_metadata_repair',
          status: 'passed',
          quality_ok: true,
          target_count: items.length,
          metadata_ready_after: items.length,
          export_ready_after: items.length,
          changed: items.length,
          retryable: 0,
          failed: 0,
          unresolved_after: 0,
          detail: `Metadata export verified for ${items.length}/${items.length} shelf items.`,
        },
        impact: {
          requested: items.length,
          ready_before: 0,
          ready_after: items.length,
          ready_delta: items.length,
          export_ready_before: 0,
          export_ready_after: items.length,
          export_ready_delta: items.length,
          unresolved_after: 0,
          summary_export_ready_after: items.length,
          changed: items.length,
          persisted: 1,
          before_avg_score: 44,
          after_avg_score: 100,
          score_delta: 56,
          fixed_issue_codes: [
            { name: 'weak_or_missing_title', count: 1 },
            { name: 'missing_doi', count: 1 },
          ],
          remaining_issue_codes: [],
          changed_fields: [
            { name: 'title', count: 1 },
            { name: 'doi', count: 1 },
          ],
          repair_sources: [{ name: 'reference_index', count: 1 }],
        },
        items: items.map((item, idx) => ({
          key: String(item.key || item.anchor || `repair-${idx}`),
          ok: true,
          changed: true,
          changed_fields: ['title', 'authors', 'venue', 'year', 'doi', 'doi_url'],
          repair_status: 'repaired',
          retryable: false,
          fixed_issue_codes: ['weak_or_missing_title', 'missing_doi', 'missing_authors', 'missing_venue'],
          remaining_issue_codes: [],
          repair_sources: ['reference_index'],
          before: { contract_version: 1, ok: false, status: 'error', score: 44, missing_fields: ['doi'], issues: [{ code: 'missing_doi', label: 'Missing DOI', field: 'doi', severity: 'warning' }], repairable: true, retryable: true },
          after: { contract_version: 1, ok: true, status: 'ready', score: 100, missing_fields: [], issues: [], repairable: true, retryable: false, doi: '10.1109/TASSP.1988.1164940' },
          meta: {
            ...item,
            title: 'The missing cone problem and low-pass distortion in optical serial sectioning microscopy',
            authors: 'Macias-Garza F, Bovik A C, Diller K R',
            venue: 'IEEE Transactions on Acoustics, Speech, and Signal Processing',
            year: '1988',
            doi: '10.1109/TASSP.1988.1164940',
            doi_url: 'https://doi.org/10.1109/TASSP.1988.1164940',
            journal_if: '1.2',
            journal_quartile: 'Q3',
            journal_if_source: 'fixture',
            summary_line: 'The abstract explains how missing spatial frequencies create low-pass distortion in optical serial sectioning microscopy.',
            summary_source: 'abstract',
            summary_provider: 'crossref',
            summary_quality: { contract_version: 1, ok: true, status: 'grounded', score: 94, source: 'abstract', provider: 'crossref', issues: [], export_ready: true },
            bibliometrics_checked: true,
            metadata_quality: { contract_version: 1, ok: true, status: 'ready', score: 100, missing_fields: [], issues: [], repairable: true, retryable: false, doi: '10.1109/TASSP.1988.1164940' },
            metadata_repair_status: 'repaired',
            metadata_changed_fields: ['title', 'authors', 'venue', 'year', 'doi', 'doi_url'],
            metadata_repair_sources: ['reference_index'],
          },
          persisted: idx === 0,
          persisted_targets: idx === 0 ? ['reference_index'] : [],
        })),
      }),
    })
  })

  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=weak-system-b-popover')
  await expect(page.getByTestId('message-list-test-scenario')).toContainText('weak-system-b-popover')

  const citeChip = page.locator('.kb-cite-chip-sysb').first()
  await expect(citeChip).toBeVisible()
  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()

  const repairRequest = page.waitForRequest('**/api/references/shelf/metadata/repair')
  await popover.locator('.kb-cite-pop-add').click()
  await popover.locator('.kb-cite-pop-open-shelf').nth(2).click()
  await expect.poll(async () => {
    const payload = (await repairRequest).postDataJSON() as { items?: Array<Record<string, unknown>> }
    return payload.items?.length || 0
  }).toBeGreaterThan(0)

  const shelf = page.getByTestId('citation-shelf')
  await expect(shelf).toHaveClass(/translate-x-0/)
  await expect(page.getByTestId('citation-shelf-item-title')).toContainText('The missing cone problem')
  await expandFocusedShelfDetails(page)
  await expect(page.locator('.kb-shelf-doi-link')).toContainText('10.1109/TASSP.1988.1164940')
  await openShelfOrganizeTools(page)
  await expect(page.getByTestId('citation-shelf-readiness')).toContainText(/1\/1/)
  await expect(page.getByTestId('citation-shelf-repair-impact')).toContainText(/已自动补全|Auto-completed/)
  await expect(shelf.locator('.kb-shelf-quality-chip')).toHaveCount(0)
  await expect(shelf.getByTestId('citation-shelf-repair')).toHaveCount(0)
  await expect(page.getByTestId('citation-shelf-summary-quality')).toHaveCount(0)
  await expect(page.getByTestId('citation-shelf-source-open-quality')).toHaveCount(0)
  const repairCountAfterAutoFill = repairRequestCount

  await expect(popover).toBeHidden()
  await page.getByTestId('citation-shelf-open-source').click()
  const openPayload = page.getByTestId('message-list-open-payload')
  await expect(openPayload).toContainText(READER_REGRESSION_SOURCE_PATH)
  await expect(openPayload).toContainText('"strictLocate": false')

  await page.locator('.kb-shelf-advanced-toggle').click()
  await page.getByTestId('citation-shelf-add-visible').click()
  await expect(page.getByTestId('citation-shelf-batch-count')).toContainText('1')
  await expect(page.getByTestId('citation-shelf-export-preflight')).toHaveCount(0)
  await page.getByTestId('citation-shelf-export-selected').click()

  const bibDownloadPromise = page.waitForEvent('download')
  await page.getByTestId('citation-shelf-export-main-bib').click()
  const bibDownload = await bibDownloadPromise
  expect(bibDownload.suggestedFilename()).toMatch(/^cite_shelf_selected_\d{8}_\d{4}\.bib$/)
  const bibPath = await bibDownload.path()
  expect(bibPath, 'BibTeX export should produce a downloadable file').not.toBeNull()
  if (bibPath) {
    const bib = await readFile(bibPath, 'utf8')
    expect(bib).toContain('title={The missing cone problem and low-pass distortion in optical serial sectioning microscopy}')
    expect(bib).toContain('author={Macias-Garza F and Bovik A C and Diller K R}')
    expect(bib).toContain('journal={IEEE Transactions on Acoustics, Speech, and Signal Processing}')
    expect(bib).toContain('doi={10.1109/tassp.1988.1164940}')
  }

  const risDownloadPromise = page.waitForEvent('download')
  await page.getByTestId('citation-shelf-export-main-ris').click()
  const risDownload = await risDownloadPromise
  expect(risDownload.suggestedFilename()).toMatch(/^cite_shelf_selected_\d{8}_\d{4}\.ris$/)
  const risPath = await risDownload.path()
  expect(risPath, 'RIS export should produce a downloadable file').not.toBeNull()
  if (risPath) {
    const ris = await readFile(risPath, 'utf8')
    expect(ris).toContain('TI  - The missing cone problem and low-pass distortion in optical serial sectioning microscopy')
    expect(ris).toContain('AU  - Macias-Garza F')
    expect(ris).toContain('AU  - Bovik A C')
    expect(ris).toContain('AU  - Diller K R')
    expect(ris).toContain('JO  - IEEE Transactions on Acoustics, Speech, and Signal Processing')
    expect(ris).toContain('DO  - 10.1109/tassp.1988.1164940')
    expect(ris).toContain('UR  - https://doi.org/10.1109/TASSP.1988.1164940')
  }

  const csvDownloadPromise = page.waitForEvent('download')
  await page.getByTestId('citation-shelf-export-main-csv').click()
  const csvDownload = await csvDownloadPromise
  expect(csvDownload.suggestedFilename()).toMatch(/^cite_shelf_selected_\d{8}_\d{4}\.csv$/)
  const csvPath = await csvDownload.path()
  expect(csvPath, 'CSV export should produce a downloadable file').not.toBeNull()
  if (csvPath) {
    const csv = await readFile(csvPath, 'utf8')
    expect(csv).toContain('title,authors,year,venue,doi,source,heading_path,location_label,page_start,page_end,excerpt,answer_claim,why_collected,note,tags,reference_num,citation_count,journal_if,journal_quartile,conference_tier,conference_ccf,summary')
    expect(csv).not.toContain('source_quality_status')
    expect(csv).not.toContain('source_quality_issues')
    expect(csv).not.toContain('source_open_status')
    expect(csv).not.toContain('trace_conversation_id')
    expect(csv).not.toContain('library_match_method')
    expect(csv).not.toContain('summary_quality_score')
    expect(csv).toContain('The missing cone problem and low-pass distortion in optical serial sectioning microscopy')
    expect(csv).toContain('Macias-Garza F, Bovik A C, Diller K R')
    expect(csv).toContain('IEEE Transactions on Acoustics, Speech, and Signal Processing')
    expect(csv).toContain('10.1109/tassp.1988.1164940')
    expect(csv).toContain('This citation should support the discussion of three-dimensional microscopic imaging limits.')
  }

  if (!(await page.getByTestId('citation-shelf-export-panel').isVisible().catch(() => false))) {
    await page.getByTestId('citation-shelf-export-toggle').click()
  }
  await page.getByTestId('citation-shelf-export-scope-all').click()
  const mdDownloadPromise = page.waitForEvent('download')
  await page.getByTestId('citation-shelf-export-main-md').click()
  const mdDownload = await mdDownloadPromise
  expect(mdDownload.suggestedFilename()).toMatch(/^cite_shelf_all_\d{8}_\d{4}\.md$/)
  const mdPath = await mdDownload.path()
  expect(mdPath, 'Markdown export should produce a downloadable file').not.toBeNull()
  if (mdPath) {
    const md = await readFile(mdPath, 'utf8')
    expect(md).toContain('## 1. The missing cone problem and low-pass distortion in optical serial sectioning microscopy')
    expect(md).toContain('DOI: 10.1109/tassp.1988.1164940')
  }
  expect(repairRequestCount).toBe(repairCountAfterAutoFill + 4)
})

test('old repeated system A citations use clicked answer line and clean markdown source', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=repeated-system-a-old-packet')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('repeated-system-a-old-packet')
  const citeChips = page.locator('.kb-cite-chip')
  await expect(citeChips).toHaveCount(3)

  await citeChips.nth(0).click()
  let popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await expect(page.getByTestId('citation-popover-system-a-claim')).toContainText('自适应采样策略')
  await expect(page.getByTestId('citation-popover-system-a-claim')).not.toContainText('实际系统搭建')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).toContainText('Foveated single-pixel imaging')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).not.toContainText('##')

  await page.keyboard.press('Escape')
  await citeChips.nth(1).click()
  popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await expect(page.getByTestId('citation-popover-system-a-claim')).toContainText('实际系统搭建')
  await expect(page.getByTestId('citation-popover-system-a-claim')).not.toContainText('自适应采样策略')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).not.toContainText('##')
})

test('old low-quality system A card hides label claim and strips paper metadata from evidence', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=low-quality-system-a-old-packet')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('low-quality-system-a-old-packet')
  const citeChip = page.locator('.kb-cite-chip').first()
  await expect(citeChip).toBeVisible()

  await citeChip.click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await expect(page.getByTestId('citation-popover-system-a-claim')).toHaveCount(0)
  await expect(page.getByTestId('citation-popover-system-a-takeaway')).toContainText('单像素成像可以覆盖')
  await expect(page.getByTestId('citation-popover-system-a-takeaway')).not.toContainText('Deep learning review')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).toContainText('Single-pixel imaging technology can capture')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).toContainText('limited image quality')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).not.toContainText('Kai Song')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).not.toContainText('Yaoxing')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).not.toContainText('Advances and Challenges')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).not.toContainText('\\')
})

test('old fragmentary system A card starts from a readable evidence sentence', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=fragmentary-system-a-old-packet')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('fragmentary-system-a-old-packet')
  const citeChip = page.locator('.kb-cite-chip').first()
  await expect(citeChip).toBeVisible()

  await citeChip.click()
  await expect(page.getByTestId('citation-popover-system-a-takeaway')).toContainText('DMD')
  await expect(page.getByTestId('citation-popover-system-a-takeaway')).toContainText('单像素相机')
  const evidence = page.getByTestId('citation-popover-system-a-evidence')
  await expect(evidence).toContainText('A DMD can be used to spatially filter light')
  await expect(evidence).not.toContainText('rson can be described')
  await expect(evidence).not.toContainText('targeted questions')
  await expect(evidence).not.toContainText('Computational imaging configurations')
  await expect(evidence).not.toContainText('a, Single-pixel camera configuration')
})

test('plain numeric citations become clickable from refs hits when cite details are absent', async ({ page }) => {
  test.setTimeout(60_000)
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=plain-citation-refs-fallback')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('plain-citation-refs-fallback')
  const citeChips = page.locator('.kb-cite-chip')
  await expect(citeChips).toHaveCount(2)
  await expect(citeChips.nth(0)).toHaveText('1')
  await expect(citeChips.nth(1)).toHaveText('2')

  await citeChips.nth(0).click()
  await expect(page.locator('.kb-cite-pop')).toHaveClass(/kb-cite-pop-system-a/)
  await expect(page.locator('.kb-cite-pop')).toContainText('Deep Learning SPI Review')
  const firstClaim = page.getByTestId('citation-popover-system-a-claim')
  await expect(firstClaim).toContainText('deep learning SPI improves reconstruction quality')
  await expect(firstClaim).not.toContainText('[1]')
  await expect(firstClaim).not.toContainText('PILN uses')
  expect((await firstClaim.innerText()).length).toBeLessThan(220)
  await expect(page.getByTestId('citation-popover-system-a-evidence')).toContainText('improves reconstruction quality')

  await page.keyboard.press('Escape')
  await expect(page.locator('.kb-cite-pop')).toHaveCount(0)
  await citeChips.nth(1).click()
  await expect(page.locator('.kb-cite-pop')).toContainText('PILN Paper')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).toContainText('part-based image-loop network')
})

test('plain citation fallback drops unresolved members from mixed brackets', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=plain-citation-refs-partial')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('plain-citation-refs-partial')
  const assistant = page.locator('.kb-msg-bubble-assistant').last()
  const citeChips = assistant.locator('.kb-cite-chip')
  await expect(citeChips).toHaveCount(3)
  await expect(citeChips).toHaveText(['1', '2', '1'])
  await expect(assistant).not.toContainText('[1, 99, 2]')
  await expect(assistant).not.toContainText('[0,1]')
  await expect(assistant).not.toContainText('99')
  await expect(assistant).not.toContainText('0,')

  await citeChips.nth(1).click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await expect(popover).not.toContainText('[1, 99, 2]')
  await expect(popover).not.toContainText('[0,1]')
  await expect(popover).not.toContainText('99')
  await expect(popover).not.toContainText('0,')
})

test('guide refs remain renderable when only the bound source was filtered out', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=guide-filter-empty-external')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('guide-filter-empty-external')
  await expect(page.locator('.kb-refs-panel')).toBeVisible()
  await page.locator('.kb-refs-panel .ant-collapse-header').click()
  await expect(page.getByTestId('refs-panel-guide-filter-note')).toContainText('已过滤当前阅读指导文献')
  await expect(page.locator('.kb-prov-locate-chip')).toHaveCount(0)
})

test('refs show progress without provisional cards while assistant is still streaming', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=live-user-pending-refs')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('live-user-pending-refs')
  await expect(page.locator('.kb-refs-panel')).toBeVisible()
  await page.locator('.kb-refs-panel .ant-collapse-header').click()
  await expect(page.getByTestId('refs-panel-pending-progress')).toBeVisible()
  await expect(page.getByTestId('refs-panel-pending-progress')).toContainText('系统正在完成来源定位与证据绑定')
  await expect(page.locator('.kb-ref-title')).toHaveCount(0)
  await expect(page.locator('.kb-ref-action')).toHaveCount(0)
  await expect(page.locator('.kb-ref-score')).toHaveCount(0)
})

test('negative evidence-note locate is suppressed instead of showing a misleading jump', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=negative-evidence-locate')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('negative-evidence-locate')
  await expect(page.locator('body')).toContainText('does not mention ADMM')
  await expect(page.locator('.kb-prov-locate-chip')).toHaveCount(0)
})

test('normal multi-doc answer suppresses ambiguous inline locate buttons without structured bindings', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=normal-multi-doc-ambiguous-inline-locate')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('normal-multi-doc-ambiguous-inline-locate')
  await expect(page.locator('body')).toContainText('DOC-1')
  await expect(page.locator('body')).toContainText('DOC-2')
  await expect(page.locator('.kb-md-locate-inline-btn')).toHaveCount(0)
})

test('CJK-adjacent strong markdown renders as emphasis without leaking delimiters', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=cjk-adjacent-strong')

  await expect(page.getByTestId('message-list-test-scenario')).toContainText('cjk-adjacent-strong')
  const assistant = page.locator('.kb-msg-bubble-assistant').last()
  await expect(assistant.locator('.kb-markdown strong')).toHaveText([
    '快照压缩成像（CASSI）',
    '显著降低系统复杂度',
    '三维场景表示',
  ])
  await expect(assistant).not.toContainText('**')
  await expect(assistant).toContainText('快照压缩成像（CASSI）的物理原理')
  await expect(assistant).toContainText('深度学习能够显著降低系统复杂度')
})

test('keyboard chat citation can close and return to the original chip', async ({ page }) => {
  await mockReaderDoc(page)
  await openMessageListRegressionPage(page, '/__message_list_test__?scenario=render-packet-contract')
  const chip = page.locator('.kb-cite-chip-sysb').first()
  await expect(chip).toHaveAttribute('aria-haspopup', 'dialog')
  await chip.focus()
  await chip.press('Enter')
  const card = page.locator('.kb-cite-pop')
  await expect(card).toHaveRole('dialog')
  await expect(card).toBeVisible()
  await expect.poll(() => card.evaluate(el => el.contains(document.activeElement))).toBe(true)
  await expect(chip).toHaveAttribute('aria-expanded', 'true')
  await page.keyboard.press('Escape')
  await expect(card).toBeHidden()
  await expect(chip).toBeFocused()
  await expect(chip).not.toHaveAttribute('aria-expanded', 'true')
})
