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

test('long chat folds early turns, reader exposes backlinks + subpanel zoom + dual-page spread, and unified task capsule tracks active jobs', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await installAppShellMocks(page, {
    rootConversations: [
      {
        id: 'conv-long-b18',
        title: '30 轮超长单像素成像研讨',
        project_id: null,
        bound_source_path: '',
        bound_source_name: '',
        bound_source_ready: false,
        created_at: 1,
        updated_at: 2,
      },
    ],
  })
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)

  // Build 26 turns (52 messages -> >42 rows) to trigger long-conversation folding
  const manyMessages = Array.from({ length: 52 }, (_, idx) => {
    const turn = Math.floor(idx / 2) + 1
    const isUser = idx % 2 === 0
    if (isUser) {
      return {
        id: idx + 1,
        conv_id: 'conv-long-b18',
        role: 'user',
        content: `第 ${turn} 轮追问：图 2 子图 (b) 的采样率与延迟指标是多少？`,
        created_at: idx + 1,
      }
    }
    const isLast = idx === 51
    return {
      id: idx + 1,
      conv_id: 'conv-long-b18',
      role: 'assistant',
      content: isLast
        ? '图 2 (b) 显示在 6.25% 采样率下采集耗时为 0.033 s [1]。'
        : `第 ${turn} 轮回答：公式 $\\min_x \\|Ax - y\\|_2^2 + \\lambda \\|x\\|_1$ 收敛稳定。`,
      created_at: idx + 1,
      ...(isLast
        ? {
            rendered_content:
              '图 2 (b) 显示在 6.25% 采样率下采集耗时为 0.033 s [1](#kb-cite-b18-1)。',
            cite_details: [
              {
                num: 1,
                display_num: 1,
                anchor: 'kb-cite-b18-1',
                citation_route: 'system_a',
                raw: 'LSA-2025-SPI.pdf',
                source_name: 'LSA-2025-SPI.pdf',
                source_path: 'mds/LSA-2025-SPI/LSA-2025-SPI.en.md',
                title: 'Generalizing single-pixel imaging in real-world degradations',
                venue: 'Light Science & Applications',
                year: '2025',
                page_start: 4,
                page_end: 4,
                block_id: 'blk-fig-2',
                anchor_id: 'anc-fig-2',
                heading_path: 'Results / Figure 2',
                anchor_kind: 'figure',
                evidence_quote: 'Fig. 2. (a) Optical DMD illumination path; (b) PSNR vs sampling ratio at 0.033 s.',
              },
            ],
          }
        : {}),
    }
  })

  await page.route('**/api/conversations/conv-long-b18/messages**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        messages: manyMessages,
        has_more_before: false,
      }),
    })
  })
  await page.route('**/api/conversations/conv-long-b18/refs**', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({}) })
  })
  await page.route('**/api/references/conversation/conv-long-b18*', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: '{}' })
  })
  await page.route('**/api/references/reader/doc**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        source_path: 'mds/LSA-2025-SPI/LSA-2025-SPI.en.md',
        source_name: 'LSA-2025-SPI.pdf',
        markdown:
          '<!-- kb_page: 4 -->\n# Results\n![Fig. 2](./assets/fig2.png)\n\n**Fig. 2.** (a) Optical DMD illumination path; (b) PSNR vs sampling ratio at 0.033 s.\n\n<!-- kb_page: 5 -->\n# Discussion\nCross-page analysis of Figure 2.',
        blocks: [
          {
            block_id: 'blk-fig-2',
            anchor_id: 'anc-fig-2',
            kind: 'figure',
            number: 2,
            heading_path: 'Results / Figure 2',
            text: 'Fig. 2. (a) Optical DMD illumination path; (b) PSNR vs sampling ratio at 0.033 s.',
            raw_text: 'Fig. 2. (a) Optical DMD illumination path; (b) PSNR vs sampling ratio at 0.033 s.',
            page_start: 4,
            page_end: 4,
          },
        ],
        anchors: [],
      }),
    })
  })
  await page.route('**/api/references/reader/backlinks**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        source_path: 'mds/LSA-2025-SPI/LSA-2025-SPI.en.md',
        source_pdf: 'LSA-2025-SPI.pdf',
        total_count: 2,
        notes: [
          {
            note_id: 'note-1',
            title: '退化建模光路核验笔记',
            tags: ['SPI'],
            pages: [4],
            anchors: [{ page_start: 4, heading_path: 'Results / Figure 2', snippet: 'DMD optical path calibration.' }],
          },
        ],
        matrices: [
          {
            matrix_id: 'mat-1',
            project_id: 'p-1',
            project_name: 'SPI 对比项目',
            title: '深度学习 SPI 证据对比表',
            quality_status: 'verified',
            pages: [4],
            anchors: [{ field: 'key_result', page_start: 4, heading_path: 'Results', snippet: '0.033 s at 6.25% ratio.' }],
          },
        ],
      }),
    })
  })
  await page.route('**/api/figures/page-info**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        available: true,
        page: 4,
        page_count: 8,
        pdf_name: 'LSA-2025-SPI.pdf',
        source_id: 'LSA-2025-SPI',
        image_url: '/api/figures/page-render?source_path=LSA-2025-SPI&page=4&dpi=160',
        highlight_matched: true,
        highlight_boxes: [{ x: 0.1, y: 0.2, w: 0.7, h: 0.15 }],
        subpanels: [
          { label: 'a', description: 'Optical DMD illumination path', box: { x: 0.06, y: 0.12, w: 0.42, h: 0.3 } },
          { label: 'b', description: 'PSNR vs sampling ratio curves', box: { x: 0.52, y: 0.12, w: 0.42, h: 0.3 } },
        ],
      }),
    })
  })
  await page.route('**/api/figures/page-render**', async (route) => {
    await route.fulfill({ status: 200, contentType: 'image/png', body: ONE_PIXEL_PNG })
  })

  await page.goto('/?conversation=conv-long-b18')

  // 1. Long conversation history fold bar works
  const foldBar = page.getByTestId('message-history-fold-bar')
  await expect(foldBar).toBeVisible()
  await expect(foldBar).toContainText('已折叠早期')
  await page.getByTestId('message-history-expand-all').click()
  await expect(foldBar).toHaveCount(0)

  // 2. Open Reader -> Backlinks button & modal work
  const lastAssistant = page.locator('.kb-msg-bubble-assistant').last()
  await lastAssistant.scrollIntoViewIfNeeded()
  await lastAssistant.locator('a[href^="#kb-cite-"]').first().hover()
  const popover = page.getByTestId('citation-popover')
  await expect(popover).toBeVisible()
  await popover.getByRole('button', { name: /打开答案依据|Open evidence/i }).click()

  const backlinksBtn = page.getByTestId('reader-open-backlinks')
  await expect(backlinksBtn).toBeVisible()
  await expect(backlinksBtn).toContainText('反向链接 (2)')
  await backlinksBtn.click()
  const backlinksModal = page.getByTestId('reader-backlinks-modal')
  await expect(backlinksModal).toContainText('退化建模光路核验笔记')
  await expect(backlinksModal).toContainText('深度学习 SPI 证据对比表')
  await page.getByTestId('reader-backlinks-close').click()

  // 3. Open PDF Page Inspector -> Subpanel (b) zoom & Dual-page spread work
  await page.getByTestId('reader-open-pdf-page').click()
  await expect(page.getByTestId('reader-block-inspector-modal')).toBeVisible()
  await expect(page.getByTestId('reader-pdf-subpanel-bar')).toBeVisible()
  await page.getByTestId('reader-pdf-subpanel-b').click()
  await expect(page.getByTestId('reader-pdf-subpanel-zoom')).toBeVisible()
  await expect(page.getByTestId('reader-pdf-subpanel-zoom')).toContainText('PSNR vs sampling ratio curves')

  await page.getByTestId('reader-pdf-dual-page-toggle').click()
  await expect(page.getByTestId('reader-pdf-dual-page-spread')).toBeVisible()
  await expect(page.getByTestId('reader-pdf-companion-page-image')).toBeVisible()
})

test('large 80-paper library uses virtual list with instant filtering and unified task capsule reflects active background conversion', async ({ page }) => {
  await installAppShellMocks(page)
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)

  const files = Array.from({ length: 80 }, (_, idx) => ({
    name: `Paper-${String(idx + 1).padStart(3, '0')}-${idx === 42 ? 'Hadamard-SPI' : 'Optics'}.pdf`,
    path: `pdfs/Paper-${idx + 1}.pdf`,
    sha1: `sha-${idx + 1}`,
    md_exists: true,
    md_path: `mds/Paper-${idx + 1}/Paper-${idx + 1}.en.md`,
    md_folder: `mds/Paper-${idx + 1}`,
    conversion_quality: null,
    index_state: 'ready',
    index_ready: true,
    category: 'converted',
    task_state: idx === 0 ? 'running' : 'idle',
    status: 'ready',
    replace_task: false,
    queue_pos: 0,
    cur_page_done: idx === 0 ? 3 : 0,
    cur_page_total: idx === 0 ? 10 : 0,
    cur_page_msg: '',
    reading_status: 'unread',
    paper_category: idx % 2 === 0 ? 'Single-Pixel Imaging' : 'SCI',
    user_tags: ['DMD'],
    has_suggestions: false,
    is_unread: true,
  }))

  await page.route('**/api/library/files*', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        scope: '200',
        counts: {
          total_view: 80,
          total_all: 80,
          pending: 0,
          converted: 80,
          queued: 2,
          running: 1,
          reconverting: 0,
          quality_review: 0,
          quality_ready: 80,
          index_ready: 80,
        },
        items: files,
      }),
    })
  })
  await page.route('**/api/library/quality-overview*', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ summary: {}, items: [], priority_actions: [] }),
    })
  })
  await page.route('**/api/library/citation-graph*', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ total_docs: 80, total_edges: 0, isolated_docs: 80, hubs: [], nodes: [], edges: [] }),
    })
  })

  await page.goto('/library')

  // Virtual list is active for 80 papers (>= 60 threshold)
  await expect(page.getByTestId('library-virtual-list')).toBeVisible()

  // Unified background task capsule appears and expands cleanly
  const capsulePill = page.getByTestId('unified-task-capsule-pill')
  await expect(capsulePill).toBeVisible()
  await expect(capsulePill).toContainText('PDF 转换入库')
  await capsulePill.click()
  await expect(page.getByTestId('unified-task-capsule-panel')).toBeVisible()

  // Instant keyword filtering narrows 80 papers down to 1 matching paper
  const searchInput = page.locator('.kb-lib-taxonomy-search input, input.kb-lib-taxonomy-search').first()
  await searchInput.fill('Hadamard-SPI')
  await expect(page.locator('.kb-lib-file-list')).toContainText('Paper-043-Hadamard-SPI.pdf')
})
