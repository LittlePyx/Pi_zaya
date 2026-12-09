import { expect, test, type Route } from '@playwright/test'
import {
  installAppShellMocks,
  installEmptyCitationShelfMock,
  installIdleReferenceMocks,
} from './mockAppShell'

async function fulfillJson(route: Route, body: unknown, status = 200) {
  await route.fulfill({
    status,
    contentType: 'application/json',
    body: JSON.stringify(body),
  })
}

function defaultSettingsPayload(uiLocale: 'zh' | 'en' = 'en') {
  return {
    has_api_key: true,
    has_text_api_key: true,
    has_vision_api_key: false,
    vision_uses_text_fallback: true,
    model: 'qwen-plus',
    base_url: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    text_model: 'qwen-plus',
    text_base_url: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    prefs: {
      ui_locale: uiLocale,
      refs_card_locale: 'auto',
      theme: 'light',
      top_k: 6,
      temperature: 0.2,
      max_tokens: 1200,
      deep_read: false,
      show_context: false,
      answer_contract_v1: true,
      answer_depth: 'auto',
      answer_output_mode: 'auto',
    },
    llm_readiness: {
      status: 'ready',
      providers: {
        text: { configured: true, status: 'ready', model: 'qwen-plus' },
        vision: { configured: false, status: 'fallback' },
      },
    },
  }
}

test('sidebar deep search finds historical message hits and opens the matched conversation', async ({ page }) => {
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  await installAppShellMocks(page, {
    rootConversations: [
      { id: 'conv-current', title: 'Active Session', created_at: 100, updated_at: 200, project_id: null },
    ],
  })

  await page.route('**/api/settings', async (route) => {
    await fulfillJson(route, defaultSettingsPayload('en'))
  })
  await page.route('**/api/retrieval/local-semantic/status', async (route) => {
    await fulfillJson(route, { state: 'not_installed', available: false })
  })
  await page.route('**/api/conversations/search**', async (route) => {
    const url = new URL(route.request().url())
    const q = url.searchParams.get('q') || ''
    if (q.toLowerCase().includes('poisson')) {
      await fulfillJson(route, {
        query: q,
        items: [
          {
            conversation_id: 'conv-archived-hit',
            title: 'Archived Optical Bench QA',
            project_id: null,
            updated_at: 150,
            archived: true,
            mode: 'paper_guide',
            bound_source_name: 'NatPhoton-2024-Poisson.pdf',
            match_scope: 'message',
            snippet: '…Poisson measurement noise reaches 34.80 dB PSNR…',
          },
        ],
      })
      return
    }
    await fulfillJson(route, { query: q, items: [] })
  })
  await page.route('**/api/conversations/conv-current**', async (route) => {
    const url = route.request().url()
    if (url.includes('/messages_page')) {
      await fulfillJson(route, { messages: [], has_more_before: false, oldest_loaded_id: null, total_count: 0 })
      return
    }
    if (url.includes('/refs') || url.includes('/reader-state') || url.includes('/research-state')) {
      await fulfillJson(route, {})
      return
    }
    await fulfillJson(route, { id: 'conv-current', title: 'Active Session', created_at: 100, updated_at: 200 })
  })
  await page.route('**/api/conversations/conv-archived-hit**', async (route) => {
    const url = route.request().url()
    if (url.includes('/messages_page')) {
      await fulfillJson(route, {
        messages: [
          { id: 1, conv_id: 'conv-archived-hit', role: 'user', content: 'How does Poisson noise behave?', created_at: 140 },
          {
            id: 2,
            conv_id: 'conv-archived-hit',
            role: 'assistant',
            content: 'Poisson measurement noise reaches 34.80 dB PSNR.',
            created_at: 145,
            meta: {
              agent_source_summary: {
                kind: 'local_kb',
                should_show: true,
                excluded_page_sources: [
                  {
                    source_name: 'PaperDegraded',
                    source_path: 'library/PaperDegraded.en.md',
                    excluded_pages: [5, 6],
                  },
                ],
              },
            },
          },
        ],
        has_more_before: false,
        oldest_loaded_id: 1,
        total_count: 2,
      })
      return
    }
    if (url.includes('/refs') || url.includes('/reader-state') || url.includes('/research-state')) {
      await fulfillJson(route, {})
      return
    }
    await fulfillJson(route, {
      id: 'conv-archived-hit',
      title: 'Archived Optical Bench QA',
      created_at: 130,
      updated_at: 150,
      archived: true,
    })
  })

  await page.goto('/?conversation=conv-current')
  const searchInput = page.locator('.kb-sider-search-input input')
  await searchInput.fill('Poisson')

  const panel = page.getByTestId('sidebar-deep-search-panel')
  await expect(panel).toBeVisible()
  await expect(panel).toContainText('Archived Optical Bench QA')
  await expect(panel).toContainText('34.80 dB PSNR')

  await page.getByTestId('sidebar-deep-search-hit').first().click()
  await expect(page).toHaveURL(/conversation=conv-archived-hit/)

  const excludedNotice = page.getByTestId('assistant-excluded-pages-notice')
  await expect(excludedNotice).toBeVisible()
  await expect(excludedNotice).toContainText('PaperDegraded (pages 5, 6)')
  await expect(page.getByTestId('assistant-excluded-pages-library-link')).toHaveAttribute('href', '/library')
})

test('research notes workspace exports BibTeX for linked library papers', async ({ page }) => {
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  await installAppShellMocks(page)

  let bibtexRequests = 0
  const noteRecord = {
    id: 'note-bib-1',
    project_id: null,
    source_conv_id: null,
    title: 'Single Photon Evidence',
    content_markdown: '## Findings\n\nTransformer reaches 34.80 dB.',
    source_state: {
      version: 1,
      links: [
        {
          kind: 'source',
          label: 'NatCommun 2023',
          source_path: 'db/NatCommun-2023-Transformer.en.md',
          source_name: 'NatCommun-2023-Transformer.pdf',
          evidence_quote: 'Transformer reaches 34.80 dB.',
          block_id: 'blk-1',
        },
      ],
    },
    tags: ['SPAD'],
    pinned: false,
    archived: false,
    revision: 1,
    created_at: 100,
    updated_at: 120,
  }

  await page.route('**/api/settings', async (route) => {
    await fulfillJson(route, defaultSettingsPayload('en'))
  })
  await page.route('**/api/chat/research-notes**', async (route) => {
    const request = route.request()
    const url = new URL(request.url())
    if (url.pathname.endsWith('/evidence-maintenance')) {
      await fulfillJson(route, { ok: true, checked: 0, updated: 0, items: [] })
      return
    }
    if (request.method() === 'GET' && url.pathname === '/api/chat/research-notes') {
      await fulfillJson(route, [{ ...noteRecord, content_markdown: '' }])
      return
    }
    if (request.method() === 'GET' && url.pathname === '/api/chat/research-notes/note-bib-1') {
      await fulfillJson(route, noteRecord)
      return
    }
    await fulfillJson(route, {})
  })
  await page.route('**/api/chat/research-note/evidence-context', async (route) => {
    await fulfillJson(route, { status: 'unavailable', reason: 'converted_markdown_missing' })
  })
  await page.route('**/api/chat/research-note/export-bibtex', async (route) => {
    bibtexRequests += 1
    await route.fulfill({
      status: 200,
      contentType: 'application/x-bibtex; charset=utf-8',
      headers: {
        'Content-Disposition': 'attachment; filename="Single Photon Evidence.bib"',
        'X-KB-Bibtex-Count': '1',
      },
      body: '@article{ref_2023_transformer,\n  title = {Transformer}\n}\n',
    })
  })

  await page.goto('/notes')
  const exportBtn = page.getByTestId('research-note-export-bibtex')
  await expect(exportBtn).toBeVisible()
  await expect(exportBtn).toBeEnabled()
  await exportBtn.click()
  await expect.poll(() => bibtexRequests).toBe(1)
})

test('internal settings drawer displays SQLite storage footprint and runs dry-run compaction estimate', async ({ page }) => {
  await page.addInitScript(() => {
    window.sessionStorage.setItem('kb.internal.showSettingsDiagnostics', '1')
  })
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  await installAppShellMocks(page)

  let dryRunCalls = 0
  await page.route('**/api/settings', async (route) => {
    await fulfillJson(route, defaultSettingsPayload('en'))
  })
  await page.route('**/api/retrieval/local-semantic/status', async (route) => {
    await fulfillJson(route, { state: 'not_installed', available: false })
  })
  await page.route('**/api/user-issues/remote/status', async (route) => {
    await fulfillJson(route, { enabled: false, configured: false, pending_count: 0 })
  })
  await page.route('**/api/maintenance/status', async (route) => {
    await fulfillJson(route, {
      data_protection: { enabled: true, status: 'ok', backup_count: 2 },
      auto_backup: { enabled: true, strict: false, min_interval_s: 300 },
      backups: { count: 2, keep: 30 },
      storage: {
        total_disk_bytes: 52428800,
        total_reclaimable_bytes: 10485760,
        databases: {
          chat: {
            name: 'chat',
            exists: true,
            size_bytes: 41943040,
            wal_size_bytes: 10485760,
            shm_size_bytes: 0,
            total_disk_bytes: 52428800,
            page_size: 4096,
            page_count: 10240,
            freelist_count: 0,
            reclaimable_bytes: 10485760,
            fragmentation_ratio: 0,
          },
        },
      },
    })
  })
  await page.route('**/api/maintenance/databases/compact', async (route) => {
    dryRunCalls += 1
    await fulfillJson(route, {
      ok: true,
      status: 'dry_run',
      dry_run: true,
      targets: ['chat'],
      reclaimed_bytes: 10485760,
      items: [],
    })
  })

  await page.goto('/')
  await page.getByLabel('Open settings').click()
  await page.locator('details.kb-settings-advanced > summary').click()

  const card = page.getByTestId('settings-storage-maintenance-card')
  await expect(card).toBeVisible()
  await expect(card).toContainText('50.0 MB')
  await expect(card).toContainText('10.0 MB')

  await page.getByTestId('settings-storage-dry-run-btn').click()
  await expect.poll(() => dryRunCalls).toBe(1)
  await expect(card).toContainText('Estimated reclaimable space: 10.0 MB')
})
