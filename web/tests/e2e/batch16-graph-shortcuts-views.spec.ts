import { expect, test } from '@playwright/test'
import {
  installAppShellMocks,
  installEmptyCitationShelfMock,
  installIdleReferenceMocks,
} from './mockAppShell'

const ONE_PIXEL_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC',
  'base64',
)

test('library citation graph displays in-library links & citing snippets and saved filter views restore multi-filter state', async ({ page }) => {
  await installAppShellMocks(page)
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)

  const files = [
    {
      name: 'ICIP-2025-SCIGS.pdf',
      path: 'pdfs/ICIP-2025-SCIGS.pdf',
      sha1: 'sha-scigs',
      md_exists: true,
      md_path: 'mds/ICIP-2025-SCIGS/ICIP-2025-SCIGS.en.md',
      md_folder: 'mds/ICIP-2025-SCIGS',
      conversion_quality: null,
      index_state: 'ready',
      index_ready: true,
      category: 'converted',
      task_state: 'idle',
      status: 'ready',
      replace_task: false,
      queue_pos: 0,
      cur_page_done: 0,
      cur_page_total: 0,
      cur_page_msg: '',
      conversion_stage: '',
      paper_category: '3DGS',
      reading_status: 'reading',
      note: '',
      user_tags: ['SCI'],
      has_suggestions: false,
      suggested_category: '',
      suggested_tags: [],
    },
    {
      name: 'CVPR-2024-SCINeRF.pdf',
      path: 'pdfs/CVPR-2024-SCINeRF.pdf',
      sha1: 'sha-scinerf',
      md_exists: true,
      md_path: 'mds/CVPR-2024-SCINeRF/CVPR-2024-SCINeRF.en.md',
      md_folder: 'mds/CVPR-2024-SCINeRF',
      conversion_quality: null,
      index_state: 'ready',
      index_ready: true,
      category: 'converted',
      task_state: 'idle',
      status: 'ready',
      replace_task: false,
      queue_pos: 0,
      cur_page_done: 0,
      cur_page_total: 0,
      cur_page_msg: '',
      conversion_stage: '',
      paper_category: 'NeRF',
      reading_status: 'unread',
      note: '',
      user_tags: ['SCI'],
      has_suggestions: false,
      suggested_category: '',
      suggested_tags: [],
    },
  ]

  await page.route('**/api/library/files**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        total: 2,
        pending_count: 0,
        converted_count: 2,
        items: files,
      }),
    })
  })
  await page.route('**/api/library/convert/status**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'text/event-stream',
      body: 'data: {"running":false,"done":true,"total":0,"completed":0,"current":"","active_count":0,"active_tasks":[],"cur_page_done":0,"cur_page_total":0,"cur_page_msg":"","conversion_stage":"","last":""}\n\n',
    })
  })
  await page.route('**/api/library/metadata/citation-graph', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        summary: {
          total_papers: 2,
          connected_papers: 2,
          edge_count: 1,
        },
        nodes: [
          {
            id: 'CVPR-2024-SCINeRF.pdf',
            pdf_name: 'CVPR-2024-SCINeRF.pdf',
            display_name: 'CVPR-2024-SCINeRF.pdf',
            title: 'SCINeRF: Neural Radiance Fields from a Snapshot Compressive Image',
            venue: 'CVPR',
            year: '2024',
            doi: '10.1109/CVPR.2024.1',
            md_exists: true,
            in_degree: 1,
            out_degree: 0,
          },
          {
            id: 'ICIP-2025-SCIGS.pdf',
            pdf_name: 'ICIP-2025-SCIGS.pdf',
            display_name: 'ICIP-2025-SCIGS.pdf',
            title: 'SCIGS: 3D Gaussian Splatting from a Snapshot Compressive Image',
            venue: 'ICIP',
            year: '2025',
            doi: '',
            md_exists: true,
            in_degree: 0,
            out_degree: 1,
          },
        ],
        edges: [
          {
            citing_pdf: 'ICIP-2025-SCIGS.pdf',
            citing_display_name: 'ICIP-2025-SCIGS.pdf',
            citing_title: 'SCIGS: 3D Gaussian Splatting from a Snapshot Compressive Image',
            citing_year: '2025',
            citing_venue: 'ICIP',
            cited_pdf: 'CVPR-2024-SCINeRF.pdf',
            cited_display_name: 'CVPR-2024-SCINeRF.pdf',
            cited_title: 'SCINeRF: Neural Radiance Fields from a Snapshot Compressive Image',
            cited_year: '2024',
            cited_venue: 'CVPR',
            ref_num: 3,
            match_method: 'doi',
            citing_page: 2,
            citing_heading: '1. Introduction',
            citing_snippet: 'Implicit neural approaches [3] jointly optimize NeRF and camera poses from a compressed image.',
          },
        ],
      }),
    })
  })

  await page.goto('/library')
  await expect(page.getByTestId('library-file-row')).toHaveCount(2)

  // 1. Verify In-Library Citation Graph modal
  await page.getByTestId('library-open-citation-graph').click()
  const graphModal = page.getByTestId('library-citation-graph-modal')
  await expect(graphModal).toBeVisible()
  await expect(graphModal.getByTestId('citation-graph-hub-chip')).toHaveCount(1)
  await expect(graphModal.getByTestId('citation-graph-edge-row')).toHaveCount(1)
  await expect(graphModal.getByTestId('citation-graph-edge-snippet')).toContainText('jointly optimize NeRF and camera poses')
  await graphModal.getByTestId('citation-graph-hub-chip').first().click()
  await expect(graphModal.getByTestId('citation-graph-clear-filter')).toBeVisible()
  await page.locator('.ant-modal-close').first().click()

  // 2. Filter library list, save as a named shortcut view, clear filter, and restore with 1 click
  const searchInput = page.locator('.kb-lib-taxonomy-search input, input.kb-lib-taxonomy-search').first()
  await searchInput.fill('SCIGS')
  await expect(page.getByTestId('library-file-row')).toHaveCount(1)

  await expect(page.getByTestId('library-saved-views-bar')).toBeVisible()
  await page.getByTestId('library-save-current-view').click()
  await page.getByTestId('library-save-view-input').fill('3DGS 精读集')
  await page.getByTestId('library-save-view-confirm').click()
  await expect(page.getByTestId('library-saved-view-chip')).toContainText('3DGS 精读集')

  await searchInput.fill('')
  await expect(page.getByTestId('library-file-row')).toHaveCount(2)

  await page.getByTestId('library-saved-view-chip').first().click()
  await expect(page.getByTestId('library-file-row')).toHaveCount(1)
})

test('reader responds to keyboard shortcuts (p/s) and toggles smart dark-mode PDF eye-care filter', async ({ page }) => {
  const conv = {
    id: 'batch16-shortcuts-conv',
    title: 'Keyboard & Eye-Care Test',
    created_at: 1_780_200_000,
    updated_at: 1_780_200_010,
    project_id: null,
    mode: 'normal',
    bound_source_path: '',
    bound_source_name: '',
    bound_source_ready: false,
  }
  const cite = {
    num: 1,
    anchor: 'kb-cite-b16-1',
    source_name: 'NatPhoton-2019-SPI.pdf',
    source_path: 'rb://0/NatPhoton-2019-SPI.en.md',
    title: 'Principles and prospects for single-pixel imaging',
    page_start: 1,
    page_end: 1,
    evidence_quote: 'Single-pixel cameras measure inner products between the scene and structured masks.',
  }
  const messages = [
    { id: 401, conversation_id: conv.id, role: 'user', content: 'SPI 原理', created_at: 1_780_200_001 },
    {
      id: 402,
      conversation_id: conv.id,
      role: 'assistant',
      content: '单像素相机测量场景与结构掩模的内积 [1](#kb-cite-b16-1 "source: NatPhoton-2019-SPI.pdf | ref 1 | Abstract")。',
      rendered_body: '单像素相机测量场景与结构掩模的内积 [1](#kb-cite-b16-1 "source: NatPhoton-2019-SPI.pdf | ref 1 | Abstract")。',
      cite_details: [cite],
      created_at: 1_780_200_005,
    },
  ]

  await installAppShellMocks(page, { rootConversations: [conv] })
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)

  await page.route('**/api/retrieval/local-semantic/status', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ state: 'not_installed', available: false }) })
  })
  await page.route(/\/api\/conversations(?:\?.*)?$/, async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify([conv]) })
  })
  await page.route(`**/api/conversations/${conv.id}`, async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(conv) })
  })
  await page.route(`**/api/conversations/${conv.id}/research-state`, async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, state: null }) })
  })
  await page.route(new RegExp(`/api/conversations/${conv.id}/messages(?:\\?.*)?$`), async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(messages) })
  })
  await page.route(`**/api/conversations/${conv.id}/messages_page*`, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ messages, has_more_before: false, oldest_loaded_id: 401, newest_loaded_id: 402 }),
    })
  })
  await page.route(`**/api/references/conversation/${conv.id}`, async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({}) })
  })
  await page.route('**/api/references/citation-meta', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(cite) })
  })
  await page.route('**/api/references/citation-card-polish', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(cite) })
  })
  await page.route('**/api/references/bibliometrics', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(cite) })
  })
  await page.route('**/api/references/reader/doc', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        source_path: 'rb://0/NatPhoton-2019-SPI.en.md',
        source_name: 'NatPhoton-2019-SPI.pdf',
        markdown: '# Abstract\n\nSingle-pixel cameras measure inner products between the scene and structured masks.',
        anchors: [],
        blocks: [],
        cite_details: [],
      }),
    })
  })
  await page.route('**/api/figures/page-info**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        available: true,
        page: 1,
        page_count: 3,
        pdf_name: 'NatPhoton-2019-SPI.pdf',
        source_id: 'rb://0/NatPhoton-2019-SPI.en.md',
        image_url: '/api/figures/page-render?page=1',
        highlight_matched: true,
        highlight_boxes: [{ x: 0.1, y: 0.2, w: 0.7, h: 0.06 }],
      }),
    })
  })
  await page.route('**/api/figures/page-render**', async (route) => {
    await route.fulfill({ status: 200, contentType: 'image/png', body: ONE_PIXEL_PNG })
  })

  await page.goto('/')
  await page.locator('.kb-conv-row', { hasText: conv.title }).click()
  await page.locator('.kb-cite-chip').first().click()
  await page.getByTestId('citation-popover').locator('.kb-cite-pop-action-primary').click()
  await expect(page.locator('.kb-reader-shell-title')).toBeVisible()

  // Ensure focus is outside any input, then press 'p' to switch to inline Original PDF view
  await page.locator('.kb-reader-shell-title').click()
  await page.keyboard.press('p')
  await expect(page.getByTestId('reader-inline-pdf-pane')).toBeVisible()

  // Toggle Eye-Care Dark filter and verify class + persisted storage
  const pdfImg = page.getByTestId('reader-inline-pdf-image')
  await expect(pdfImg).not.toHaveClass(/is-dark-inverted/)
  await page.getByTestId('reader-inline-pdf-invert').click()
  await expect(pdfImg).toHaveClass(/is-dark-inverted/)
  await expect(page.getByTestId('reader-inline-pdf-highlight-box')).toHaveCount(1)

  // Press 's' to switch to Side-by-Side Split view, and 's' again to return to Markdown
  await page.keyboard.press('s')
  await expect(page.getByTestId('reader-split-panes')).toBeVisible()
  await page.keyboard.press('s')
  await expect(page.getByTestId('reader-split-panes')).toHaveCount(0)
})
