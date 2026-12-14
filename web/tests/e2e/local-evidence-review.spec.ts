import { expect, test, type Page } from '@playwright/test'
import { installAppShellMocks, installEmptyCitationShelfMock, installIdleReferenceMocks } from './mockAppShell'

async function openExcerptReview(page: Page, mode: 'valid' | 'stale' | 'empty') {
  const id = 'local-subquestions'
  const prompt = 'What is the latency? How often was the detector sampled? What was the wavelength?'
  await installAppShellMocks(page, {
    rootConversations: [{ id, title: 'Detector', project_id: null, created_at: 1, updated_at: 2 }],
  })
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  const cards = mode === 'empty' ? [] : [
    'Detector latency was 10 ms during the experiment.',
    'Calibration used a nominal sample frequency of 250 Hz.',
  ].map((quote, i) => ({
    num: 1, anchor: `kb-cite-local-2-${i}-${i + 1}`, citation_route: 'system_a',
    page_start: i + 3, page_end: i + 3, binding_status: 'grounded', title: 'Detector specifications',
    source_name: 'Detector', source_path: 'Detector.md', evidence_source: 'local_evidence_excerpt',
    reader_evidence_quote: quote, evidence_quote: quote, card_evidence: quote,
  }))
  const body = cards.map(c => `- ${c.evidence_quote} [1](#${c.anchor}).`).join('\n') || 'No local evidence.'
  const missing = (question: string) => ({ question, status: 'missing', reason: 'absent', anchors: [] })
  const review = mode === 'empty' ? [missing('What is the latency'), missing('How often was the detector sampled')] : [
    { question: 'What is the latency', status: 'matched', reason: '', anchors: [cards[0].anchor] },
    { question: 'How often was the detector sampled', status: 'partial', reason: 'condition',
      anchors: [mode === 'stale' ? 'kb-cite-local-100-1-2' : cards[1].anchor] },
    missing('What was the wavelength'),
  ]
  const packet = { version: 1, answer_markdown: body, rendered_body: body, rendered_content: body, cite_details: cards }
  await page.route('**/api/conversations/local-subquestions/messages**', route => route.fulfill({
    json: { messages: [
      { id: 1, role: 'user', content: prompt, created_at: 1 },
      { id: 2, role: 'assistant', content: body, created_at: 2, meta: {
        local_evidence_only: true, local_evidence_review: review, paper_guide_contracts: { render_packet: packet },
      } },
    ], has_more_before: false },
  }))
  await page.goto('/?conversation=' + id)
  await expect(page.locator('.kb-markdown-chat').last()).toContainText(mode === 'empty' ? 'No local evidence' : 'Detector latency')
  return page.getByTestId('local-evidence-review')
}

test('subquestion review uses the exact occurrence even when citations share a paper number', async ({ page }) => {
  const review = await openExcerptReview(page, 'valid')
  await expect(review.locator('summary')).toContainText(/3 问中有 1 问|1 of 3/)
  await expect(review.locator('ol')).not.toBeVisible()
  await review.locator('summary').press('Enter')
  await expect(review.getByRole('listitem')).toHaveCount(3)
  await expect(review.locator('li').last().getByRole('button')).toHaveCount(0)
  const second = review.locator('li').nth(1)
  await expect(second).toContainText(/实验条件待核对|Check conditions/)
  await expect(second.getByRole('button')).toContainText(/摘录 2 · 第 4 页|Excerpt 2 · p\. 4/)
  await second.getByRole('button').click()
  const evidence = page.getByTestId('citation-popover-system-a-evidence')
  await expect(evidence).toContainText('250 Hz')
  await expect(evidence).not.toContainText('10 ms')
})

test('review never substitutes a same-number citation for a stale anchor', async ({ page }) => {
  await expect(await openExcerptReview(page, 'stale')).toHaveCount(0)
})

test('an empty review contains no source actions even on a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 812 })
  const review = await openExcerptReview(page, 'empty')
  await review.locator('summary').click()
  await expect(review.locator('[data-review-status="missing"]')).toHaveCount(2)
  await expect(review.getByRole('button')).toHaveCount(0)
  expect(await review.evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
})
