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

test('multi-paper chat renders distinct citations, cleans popover & evidence map, widens split reader dock, and wraps composer toolbar without clipping', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 })
  await installAppShellMocks(page, {
    rootConversations: [
      {
        id: 'conv-batch17',
        title: '深度学习单像素成像范式与跨论文对比',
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

  const docPath = 'mds/OE-2017/OE-2017-Comparison.en.md'
  await page.route('**/api/references/reader/doc**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        source_path: docPath,
        source_name: 'OE-2017-Comparison.pdf',
        markdown: [
          '<!-- kb_page: 7 -->',
          '# 2. Comparison of theory',
          'Hadamard basis patterns are binary black-and-white patterns naturally suited for high-speed DMD illumination.',
        ].join('\n\n'),
        anchors: [
          {
            anchor_id: 'sec-2-p1',
            block_id: 'blk-p7-1',
            kind: 'paragraph',
            heading_path: '2. Comparison of theory',
            text: 'Hadamard basis patterns are binary black-and-white patterns naturally suited for high-speed DMD illumination.',
            page: 7,
          },
        ],
        blocks: [
          {
            block_id: 'blk-p7-1',
            anchor_id: 'sec-2-p1',
            kind: 'paragraph',
            heading_path: '2. Comparison of theory',
            text: 'Hadamard basis patterns are binary black-and-white patterns naturally suited for high-speed DMD illumination.',
            raw_text: 'Hadamard basis patterns are binary black-and-white patterns naturally suited for high-speed DMD illumination.',
            page_start: 7,
            page_end: 7,
            number: 0,
          },
        ],
      }),
    })
  })
  await page.route('**/api/references/reader/page-Boxes**', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ boxes: [] }) })
  })
  await page.route('**/api/references/reader/page-boxes**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        page: 7,
        highlight_boxes: [{ x: 0.12, y: 0.25, w: 0.72, h: 0.08 }],
      }),
    })
  })
  await page.route('**/api/references/reader/page-render**', async (route) => {
    await route.fulfill({ status: 200, contentType: 'image/png', body: ONE_PIXEL_PNG })
  })

  await page.route('**/api/conversations/conv-batch17/messages**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        messages: [
          {
            id: 101,
            conv_id: 'conv-batch17',
            role: 'user',
            content: '请结合多篇文献对比深度学习单像素成像范式与 Hadamard/Fourier 调制特性。',
            created_at: 1,
          },
          {
            id: 102,
            conv_id: 'conv-batch17',
            role: 'assistant',
            content: [
              'Hadamard 二值图案天然适合 DMD 高速调制 [1]。',
              'LSA-2025 进一步对真实退化与图案噪声传播建模 [2]。',
              'SCIGS 则引入显式 3DGS 基元变换网络重建三维场景 [3]。',
            ].join('\n\n'),
            rendered_content: [
              'Hadamard 二值图案天然适合 DMD 高速调制 [1](#kb-cite-oe-1)。',
              'LSA-2025 进一步对真实退化与图案噪声传播建模 [2](#kb-cite-lsa-2)。',
              'SCIGS 则引入显式 3DGS 基元变换网络重建三维场景 [3](#kb-cite-scigs-3)。',
            ].join('\n\n'),
            cite_details: [
              {
                num: 1,
                display_num: 1,
                anchor: 'kb-cite-oe-1',
                citation_route: 'system_a',
                source_name: 'OE-2017-Comparison.pdf',
                source_path: docPath,
                title: 'Hadamard single-pixel imaging versus Fourier single-pixel imaging',
                venue: 'Optics Express',
                year: '2017',
                doi: '10.1364/OE.25.019619',
                heading_path: '2. Comparison of theory',
                card_locator: '2. Comparison of theory · p. 7 · paragraph',
                anchor_kind: 'paragraph',
                page_start: 7,
                page_end: 7,
                block_id: 'blk-p7-1',
                anchor_id: 'sec-2-p1',
                card_claim: 'SPI 用单个点探测器采集场景，再通过计算成像方法重建图像 1。',
                card_quality_flags: ['occurrence_specific_claim'],
                evidence_quote: 'Hadamard basis patterns are binary black-and-white patterns naturally suited for high-speed DMD illumination.',
              },
              {
                num: 2,
                display_num: 2,
                anchor: 'kb-cite-lsa-2',
                citation_route: 'system_a',
                source_name: 'LSA-2025-Comprehensive compensation.pdf',
                source_path: 'mds/LSA-2025/LSA-2025.en.md',
                title: 'Comprehensive compensation of real-world degradations for robust single-pixel imaging',
                venue: 'Light Science & Applications',
                year: '2025',
                doi: '10.1038/s41377-025-02021-7',
                heading_path: 'Abstract',
                anchor_kind: 'paragraph',
                page_start: 1,
                page_end: 1,
                evidence_quote: 'Pattern-dependent global noise propagation and object jitter modelling methods for SPI are proposed.',
              },
              {
                num: 3,
                display_num: 3,
                anchor: 'kb-cite-scigs-3',
                citation_route: 'system_a',
                source_name: 'ICIP-2025-SCIGS.pdf',
                source_path: 'mds/ICIP-2025-SCIGS/ICIP-2025-SCIGS.en.md',
                title: 'SCIGS: 3D Gaussians Splatting from a Snapshot Compressive Image',
                venue: 'ICIP',
                year: '2025',
                heading_path: '3. Method',
                anchor_kind: 'paragraph',
                page_start: 3,
                page_end: 3,
                evidence_quote: 'We propose SCIGS, an explicit 3D Gaussian Splatting variant.',
              },
            ],
            meta: {
              agent_trace: {
                status: 'done',
                question_type: 'multi_paper_comparison',
                summary: { query_scope: 'library' },
                verification: { status: 'grounded', total_claims: 3, supported_claims: 3, unsupported_claims: 0 },
                research_run: {
                  status: 'verified',
                  source_policy: 'local_only',
                  evidence_matrix: [
                    {
                      paper: 'ICIP-2025-SCIGS.en.md',
                      source_name: 'ICIP-2025-SCIGS.en.md',
                      source_path: 'mds/ICIP-2025-SCIGS/ICIP-2025-SCIGS.en.md',
                      method: '[Source passage 1: Method] ![Figure 2](./assets/fig2.png) Explicit 3DGS with pose embeddings.',
                      key_result: 'Table 2.',
                      limitation: 'Not identified in retrieved evidence.',
                      evidence_quote: 'Table 2.',
                      citation: '[3]',
                      heading_path: '4. Experiments',
                      support_status: 'grounded',
                    },
                  ],
                },
              },
            },
            created_at: 2,
          },
        ],
        has_more_before: false,
      }),
    })
  })
  await page.route('**/api/conversations/conv-batch17/refs**', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({}) })
  })

  await page.goto('/?conversation=conv-batch17')

  // 1. Verify distinct inline badges [1], [2], [3]
  const assistantBubble = page.locator('.kb-msg-bubble-assistant').first()
  await expect(assistantBubble).toContainText('Hadamard 二值图案天然适合 DMD 高速调制')
  const citeLinks = assistantBubble.locator('a[href^="#kb-cite-"]')
  await expect(citeLinks).toHaveCount(3)
  await expect(citeLinks.nth(0)).toContainText('1')
  await expect(citeLinks.nth(1)).toContainText('2')
  await expect(citeLinks.nth(2)).toContainText('3')

  // 2. Hover [1] and verify CitationPopover strips redundant "· paragraph" and trailing bare "1。"
  await citeLinks.nth(0).hover()
  const popover = page.getByTestId('citation-popover')
  await expect(popover).toBeVisible()
  await expect(popover).not.toContainText('· paragraph')
  await expect(popover).not.toContainText('重建图像 1。')
  await expect(popover).toContainText('重建图像。')

  // 3. Open Reader from popover, verify default dock width (~392px), switch to 同屏对照 and verify auto-widening (>= 660px)
  await popover.getByRole('button', { name: /打开答案依据|Open evidence/i }).click()
  const sideDock = page.locator('.kb-chat-side-dock')
  await expect(sideDock).toBeVisible()
  const normalBox = await sideDock.boundingBox()
  expect(normalBox?.width ?? 0).toBeLessThan(500)

  await page.getByTestId('reader-view-mode-split').click()
  await expect.poll(async () => (await sideDock.boundingBox())?.width ?? 0, { timeout: 3000 }).toBeGreaterThanOrEqual(660)

  // Verify bottom chat composer toolbar does not horizontally overflow its container even when split reader is wide
  const toolbarOverflow = await page.locator('.kb-chat-toolbar').evaluate((el) => el.scrollWidth - el.clientWidth)
  expect(toolbarOverflow).toBeLessThanOrEqual(2)

  // Switch back to Markdown and verify dock smoothly restores compact width
  await page.getByTestId('reader-view-mode-markdown').click()
  await expect.poll(async () => (await sideDock.boundingBox())?.width ?? 0, { timeout: 3000 }).toBeLessThan(500)

  // 4. Expand 依据与来源 and verify Evidence Map sanitizes .en.md, [Source passage...], "Table 2.", and English fallback
  await assistantBubble.getByText(/依据与来源|Sources/i).first().click()
  const matrix = assistantBubble.getByTestId('agent-evidence-matrix')
  await expect(matrix).toBeVisible()
  await expect(matrix).toContainText('ICIP-2025-SCIGS.pdf')
  await expect(matrix).not.toContainText('.en.md')
  await expect(matrix).not.toContainText('Source passage')
  await expect(matrix).not.toContainText('Not identified in retrieved evidence')
  await expect(matrix).not.toContainText('Table 2.')
})
