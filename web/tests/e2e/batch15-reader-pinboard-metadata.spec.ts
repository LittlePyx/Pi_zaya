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

test('reader switches inline Markdown/PDF/Split modes and pins cross-paper blocks into Pinboard for chat comparison', async ({ page }) => {
  const conv = {
    id: 'batch15-reader-conv',
    title: 'SCINeRF vs SCIGS comparison',
    created_at: 1_780_100_000,
    updated_at: 1_780_100_010,
    project_id: null,
    mode: 'normal',
    bound_source_path: '',
    bound_source_name: '',
    bound_source_ready: false,
  }

  const citeScinerf = {
    num: 1,
    anchor: 'kb-cite-b15-1',
    source_name: 'CVPR-2024-SCINeRF.pdf',
    source_path: 'rb://0/CVPR-2024-SCINeRF.en.md',
    title: 'SCINeRF: Neural Radiance Fields from a Snapshot Compressive Image',
    authors: 'Li et al.',
    year: '2024',
    venue: 'CVPR',
    heading_path: 'Experiments / Quantitative Results',
    page_start: 1,
    page_end: 1,
    block_id: 'blk-table-1',
    anchor_id: 'tbl-1',
    anchor_kind: 'table',
    answer_claim: 'SCINeRF reports quantitative PSNR across synthetic SCI scenes.',
    evidence_quote: 'SCINeRF achieves 31.42 dB PSNR on Cozy2room.',
  }

  const messages = [
    {
      id: 301,
      conversation_id: conv.id,
      role: 'user',
      content: 'SCINeRF 的定量结果如何？',
      created_at: 1_780_100_001,
    },
    {
      id: 302,
      conversation_id: conv.id,
      role: 'assistant',
      content: 'SCINeRF 在合成 SCI 场景上的定量结果见表 1 [1](#kb-cite-b15-1 "source: CVPR-2024-SCINeRF.pdf | ref 1 | Quantitative Results")。',
      rendered_body: 'SCINeRF 在合成 SCI 场景上的定量结果见表 1 [1](#kb-cite-b15-1 "source: CVPR-2024-SCINeRF.pdf | ref 1 | Quantitative Results")。',
      cite_details: [citeScinerf],
      created_at: 1_780_100_005,
    },
  ]

  await page.addInitScript(() => {
    window.localStorage.setItem(
      'kb:cross-paper-compare-board:v1',
      JSON.stringify([
        {
          id: 'rb://0/icip-2025-scigs.en.md::tbl-2',
          sourcePath: 'rb://0/ICIP-2025-SCIGS.en.md',
          sourceName: 'ICIP-2025-SCIGS.pdf',
          kind: 'table',
          label: 'Table 2',
          number: 2,
          page: 3,
          headingPath: 'Experiments / Dynamic 3D Comparison',
          snippet: '| Method | Bear SSIM |\n| SCIGS | 0.9137 |',
          addedAt: 1_780_100_000,
        },
      ]),
    )
  })

  await installAppShellMocks(page, { rootConversations: [conv] })
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)

  await page.route('**/api/retrieval/local-semantic/status', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ state: 'not_installed', available: false }),
    })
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
      body: JSON.stringify({ messages, has_more_before: false, oldest_loaded_id: 301, newest_loaded_id: 302 }),
    })
  })
  await page.route(`**/api/references/conversation/${conv.id}`, async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({}) })
  })
  await page.route('**/api/references/citation-meta', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(citeScinerf) })
  })
  await page.route('**/api/references/citation-card-polish', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(citeScinerf) })
  })
  await page.route('**/api/references/bibliometrics', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(citeScinerf) })
  })
  await page.route('**/api/references/reader/doc', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        source_path: 'rb://0/CVPR-2024-SCINeRF.en.md',
        source_name: 'CVPR-2024-SCINeRF.pdf',
        markdown: [
          '<!-- kb_page: 1 -->',
          '# Quantitative Results',
          '',
          'Table 1. Synthetic SCI benchmark comparison.',
          '',
          '| Method | Cozy2room PSNR |',
          '| --- | --- |',
          '| SCINeRF | 31.42 dB |',
        ].join('\n'),
        anchors: [
          {
            anchor_id: 'tbl-1',
            block_id: 'blk-table-1',
            kind: 'table',
            heading_path: 'Experiments / Quantitative Results',
            text: 'SCINeRF achieves 31.42 dB PSNR on Cozy2room.',
            number: 1,
          },
        ],
        blocks: [
          {
            block_id: 'blk-table-1',
            anchor_id: 'tbl-1',
            kind: 'table',
            heading_path: 'Experiments / Quantitative Results',
            text: '| Method | Cozy2room PSNR | | SCINeRF | 31.42 dB |',
            raw_text: '| Method | Cozy2room PSNR |\n| SCINeRF | 31.42 dB |',
            number: 1,
            page_start: 1,
            page_end: 1,
            line_start: 6,
            line_end: 8,
            order_index: 1,
          },
        ],
        cite_details: [],
      }),
    })
  })
  await page.route('**/api/figures/page-info**', async (route) => {
    const url = new URL(route.request().url())
    const p = Math.max(1, Math.min(4, Number(url.searchParams.get('page') || '1')))
    const hasHighlight = Boolean((url.searchParams.get('highlight_text') || '').trim())
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        available: true,
        page: p,
        page_count: 4,
        pdf_name: 'CVPR-2024-SCINeRF.pdf',
        source_id: 'rb://0/CVPR-2024-SCINeRF.en.md',
        image_url: `/api/figures/page-render?page=${p}`,
        highlight_matched: hasHighlight,
        highlight_boxes: hasHighlight ? [{ x: 0.15, y: 0.32, w: 0.7, h: 0.08 }] : [],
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

  // 1. Switch to inline Original PDF view and verify geometric highlight + zoom + page navigation
  await expect(page.getByTestId('reader-view-mode-switch')).toBeVisible()
  await page.getByTestId('reader-view-mode-pdf').click()
  await expect(page.getByTestId('reader-inline-pdf-pane')).toBeVisible()
  await expect(page.getByTestId('reader-inline-pdf-image')).toBeVisible()
  await expect(page.getByTestId('reader-inline-pdf-indicator')).toHaveText('P1 / 4')
  await expect(page.getByTestId('reader-inline-pdf-highlight-box')).toHaveCount(1)

  await page.getByTestId('reader-inline-pdf-zoom').click()
  await expect(page.getByTestId('reader-inline-pdf-zoom')).toContainText('240 DPI')
  await page.getByTestId('reader-inline-pdf-next').click()
  await expect(page.getByTestId('reader-inline-pdf-indicator')).toHaveText('P2 / 4')

  // 2. Switch to Side-by-Side Split mode and verify both Markdown and PDF panes render simultaneously
  await page.getByTestId('reader-view-mode-split').click()
  await expect(page.getByTestId('reader-split-panes')).toBeVisible()
  await expect(page.getByTestId('reader-content')).toBeVisible()
  await expect(page.getByTestId('reader-inline-pdf-pane')).toBeVisible()

  // 3. Switch back to Markdown, pin Table 1 to Cross-Paper Pinboard, and send 2-paper comparison to chat
  await page.getByTestId('reader-view-mode-markdown').click()
  const compareBtn = page.locator('[data-testid="reader-block-compare"][data-kb-reader-block-kind="table"]').first()
  await compareBtn.scrollIntoViewIfNeeded()
  await compareBtn.click({ force: true })

  const openBoardBtn = page.getByTestId('reader-open-compare-board')
  await expect(openBoardBtn).toContainText('2')
  await openBoardBtn.click()

  const boardModal = page.getByTestId('cross-paper-compare-board-modal')
  await expect(boardModal).toBeVisible()
  await expect(boardModal.getByTestId('compare-board-card')).toHaveCount(2)

  await boardModal.getByTestId('compare-board-send-chat').click()
  await expect(boardModal).toHaveCount(0)

  const chatTextarea = page.locator('textarea').first()
  await expect(chatTextarea).toHaveValue(/ICIP-2025-SCIGS\.pdf[\s\S]*CVPR-2024-SCINeRF\.pdf/)
})

test('library metadata audit workbench scans incomplete papers, fills suggestions, saves edits, and runs Crossref batch enrich', async ({ page }) => {
  await installAppShellMocks(page)
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)

  let auditItems = [
    {
      pdf_name: 'OE-2020-Single-pixel imaging 12 years on.pdf',
      display_name: 'OE-2020-Single-pixel imaging 12 years on.pdf',
      sha1: 'sha1-oe-2020',
      md_exists: true,
      status: 'incomplete',
      missing_fields: ['authors', 'doi'],
      current: {
        title: 'Single-pixel imaging 12 years on: a review',
        authors: '',
        year: '2020',
        venue: 'Optics Express',
        doi: '',
      },
      suggested: {
        authors: 'Graham M. Gibson, Steven D. Johnson, Miles J. Padgett',
        doi: '10.1364/OE.403195',
      },
      has_suggestions: true,
    },
    {
      pdf_name: 'Duarte-2008-Single-Pixel Imaging.pdf',
      display_name: 'Duarte-2008-Single-Pixel Imaging.pdf',
      sha1: 'sha1-duarte-2008',
      md_exists: true,
      status: 'incomplete',
      missing_fields: ['venue', 'doi'],
      current: {
        title: 'Single-Pixel Imaging via Compressive Sampling',
        authors: 'Marco F. Duarte, Richard G. Baraniuk',
        year: '2008',
        venue: '',
        doi: '',
      },
      suggested: {},
      has_suggestions: false,
    },
  ]

  const buildSummary = () => {
    const complete = auditItems.filter((item) => item.status === 'complete').length
    return {
      total: auditItems.length,
      complete,
      incomplete: auditItems.length - complete,
      missing_counts: { title: 0, authors: 0, year: 0, venue: 0, doi: 0 },
    }
  }

  await page.route('**/api/library/files*', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        total: 2,
        pending_count: 0,
        converted_count: 2,
        items: [],
      }),
    })
  })
  await page.route('**/api/library/convert/status*', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'text/event-stream',
      body: 'data: {"running":false,"done":true,"total":0,"completed":0,"current":"","active_count":0,"active_tasks":[],"cur_page_done":0,"cur_page_total":0,"cur_page_msg":"","conversion_stage":"","last":""}\n\n',
    })
  })
  await page.route('**/api/library/metadata/audit', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ ok: true, summary: buildSummary(), items: auditItems }),
    })
  })
  await page.route('**/api/library/metadata/save', async (route) => {
    const body = route.request().postDataJSON() as Record<string, string>
    auditItems = auditItems.map((item) => {
      if (item.pdf_name !== body.pdf_name) return item
      const nextCur = {
        title: body.title || item.current.title,
        authors: body.authors || '',
        year: body.year || item.current.year,
        venue: body.venue || item.current.venue,
        doi: body.doi || '',
      }
      const missing = (['title', 'authors', 'year', 'venue', 'doi'] as const).filter((k) => !nextCur[k])
      return {
        ...item,
        current: nextCur,
        missing_fields: [...missing],
        status: missing.length === 0 ? 'complete' : 'incomplete',
      }
    })
    const saved = auditItems.find((item) => item.pdf_name === body.pdf_name) || null
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ ok: true, item: saved, summary: buildSummary() }),
    })
  })
  await page.route('**/api/library/metadata/enrich', async (route) => {
    auditItems = auditItems.map((item) => ({
      ...item,
      status: 'complete',
      missing_fields: [],
      current: {
        ...item.current,
        venue: item.current.venue || 'IEEE Signal Processing Magazine',
        doi: item.current.doi || '10.1109/MSP.2007.914730',
      },
    }))
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        applied: true,
        updated_count: 1,
        crossref_hits: 1,
        results: [],
        audit: { ok: true, summary: buildSummary(), items: auditItems },
      }),
    })
  })

  await page.goto('/library')
  await page.getByTestId('library-open-metadata-audit').click()

  const modal = page.getByTestId('library-metadata-audit-modal')
  await expect(modal).toBeVisible()
  await expect(modal.getByTestId('metadata-audit-row')).toHaveCount(2)

  // Fill local suggestions on row 1 and save
  const firstRow = modal.getByTestId('metadata-audit-row').first()
  await firstRow.getByTestId('metadata-audit-apply-suggestion').click()
  await expect(firstRow.getByTestId('metadata-input-doi')).toHaveValue('10.1364/OE.403195')
  await firstRow.getByTestId('metadata-audit-save-row').click()

  // Row 1 becomes complete so Incomplete filter now shows only Row 2
  await expect(modal.getByTestId('metadata-audit-row')).toHaveCount(1)

  // Run Crossref batch enrich on remaining incomplete paper
  await modal.getByTestId('metadata-audit-enrich-crossref').click()
  await expect(modal.getByTestId('metadata-audit-row')).toHaveCount(0)
})
