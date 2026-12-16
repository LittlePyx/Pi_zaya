import { expect, test, type Page } from '@playwright/test'
import { installAppShellMocks, installEmptyCitationShelfMock, installIdleReferenceMocks } from './mockAppShell'

async function openStudy(page: Page, fault = '') {
  const id = 'local-image-lookups'
  await installAppShellMocks(page, {
    rootConversations: [{ id, title: 'Interleaved equations', project_id: null, created_at: 1, updated_at: 2 }],
  })
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  const line = '- **Detector** · Equation (9b) · page 7 · source image'
  const body = '## Evidence\n\n' + (fault === 'edited' ? line.replace('9b', '9a') : line)
  const image = { kind: 'equation', block_id: 'blk_faa1_36', anchor_id: 'eq_19', order_index: 1,
    line_start: 3, line_end: 3, conversion_fallback_kind: 'equation_image', equation_tag: '9b',
    asset_name: 'page_7_eq_2.png', page_start: 7, page_end: 7 }
  const slot = { claim_type: 'formula_location_claim', cite_policy: 'locate_only', evidence_quote: '',
    candidate_hits: [1], source_name: 'Detector', source_path: 'Detector.md', page_start: 7, page_end: 7,
    block_id: image.block_id, anchor_id: image.anchor_id, anchor_kind: 'equation', equation_tag: image.equation_tag,
    image_sha256: fault === 'changed' ? 'a'.repeat(64) : '2ee3a559a264ae69ba20486b90954d8671383393c7521e473bbf4eb0b1018ca8' }
  const packet = { version: 1, answer_markdown: body, rendered_body: body, rendered_content: body, cite_details: [] }
  const ref = { slot: 1, page: fault === 'wrong-page' ? 8 : 7, tag: '9b', line }
  const meta = { local_evidence_only: true, refs_user_msg_id: fault === 'owner' ? 4 : 1,
    answer_quality: { has_hits: true, minimum_ok: true, citation_plan: {
      source: 'local_evidence_turn', system_a_enabled: true, system_b_enabled: false, slots: [slot],
    } },
    local_equation_locations: fault === 'duplicate' ? [ref, ref] : [ref],
    canonical_hit_paths: ['Detector.md'], paper_guide_contracts: { render_packet: packet },
  }
  await page.route('**/api/conversations/local-image-lookups/messages**', route => route.fulfill({
    json: { messages: [
      { id: 1, role: 'user', content: 'Where is Eq. (9b)?', created_at: 1 },
      { id: 2, role: 'assistant', content: body, created_at: 2, refs_user_msg_id: 1, meta },
    ], has_more_before: false },
  }))
  const url = '/api/references/asset?path=kb-source%2F0%2FDetector%2Fassets%2Fpage_7_eq_2.png&v=abc'
  await page.route('**/api/references/asset?**', route => route.fulfill({
    contentType: 'image/png', body: Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAACgAAAAOCAIAAADSackRAAAALklEQVR4nGMs7yhnGAjANCC2MoxaTEfARE/LkMGoxXQDTPSzChWMWkw3MGBBDQALwAGSuU6GtAAAAABJRU5ErkJggg==', 'base64'),
  }))
  const png = '![Equation (9b) from the original PDF](' + url + ')'
  const markdown = [
    fault === 'marker' ? '<!-- kb_page: 6 -->' : '<!-- kb_page: 7 -->',
    fault === 'asset' ? png.replace('eq_2.png', 'eq_3.png')
      : fault === 'twice' ? png + '\n\n' + png : fault === 'retag' ? png.replace('9b', '9a') : png,
    '$$\nx = 3\n$$', '<!-- kb_page: 8 -->', 'This is the following page.',
  ].join('\n\n')
  const blocks = [image, { kind: 'equation', block_id: 'real-katex', anchor_id: 'eq_20',
    order_index: 2, line_start: 5, line_end: 7, text: 'x = 3', page_start: 7, page_end: 7 }]
  await page.route('**/api/references/reader/doc', route => route.fulfill({
    json: { ok: true, markdown, source_name: 'Detector', source_path: 'Detector.md', anchors: blocks, blocks },
  }))
  await page.goto('/?conversation=' + id)
  await expect(page.locator('.kb-markdown-chat').last()).toContainText('source image')
  return page.getByTestId('local-equation-locations')
}

test('open the printed formula without creating a citation or moving a neighboring KaTeX block', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 812 })
  const study = await openStudy(page)
  const action = study.getByRole('button', { name: /9b/ })
  await expect(action).toBeVisible()
  expect(await study.evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
  await expect(page.locator('.kb-markdown-chat a.kb-cite-chip')).toHaveCount(0)
  await action.press('Enter')
  const reader = page.getByTestId('reader-content')
  await expect(reader.locator('.kb-reader-focus[data-kb-block-id="blk_faa1_36"]')).toBeVisible()
  await expect(reader.locator('[data-kb-block-id="blk_faa1_36"] img')).toHaveAttribute('alt', /Equation \(9b\)/)
  await expect(reader.locator('.katex-display[data-kb-block-id="real-katex"]')).toBeVisible()
})

for (const fault of ['asset', 'changed', 'marker', 'twice', 'retag']) {
  test('unverified image cannot borrow a neighboring KaTeX equation: ' + fault, async ({ page }) => {
    const action = await openStudy(page, fault)
    await action.getByRole('button').click()
    const reader = page.getByTestId('reader-content')
    await expect(reader.locator('.katex-display[data-kb-block-id="real-katex"]')).toBeVisible()
    await expect(page.getByText(/无法核对原式图片|could not verify the original equation image/i).first()).toBeVisible()
    await expect(reader.locator('.kb-reader-focus')).toHaveCount(0)
  })
}

for (const fault of ['wrong-page', 'owner', 'edited', 'duplicate']) {
  test('a stale equation location is not actionable: ' + fault, async ({ page }) => {
    await expect(await openStudy(page, fault)).toHaveCount(0)
  })
}
