import { createHash } from 'node:crypto'
import { expect, test, type Page } from '@playwright/test'
import { installAppShellMocks, installEmptyCitationShelfMock, installIdleReferenceMocks } from './mockAppShell'

type ExtraPage = 'other' | 'wrong-paper' | 'wrong-owner' | 'cited' | 'stale-link' | 'same-page' | 'same-text' | 'duplicate-slot' | 'duplicate-marker' | 'missing-marker' | 'wrong-text'

async function openExcerptReview(page: Page, mode: 'valid' | 'stale' | 'empty' | 'printed', extra?: ExtraPage) {
  const id = 'local-subquestions'
  const prompt = 'What is the latency? How often was the detector sampled? What was the wavelength?'
  await installAppShellMocks(page, {
    rootConversations: [{ id, title: 'Detector', project_id: null, created_at: 1, updated_at: 2 }],
  })
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  const cards = mode === 'empty' ? [] : [
    mode === 'printed' ? 'Detector latency [1] was measured at 10 ms using two clocks [3, 17–20].'
      : 'Detector latency was 10 ms during the experiment.',
    'Calibration used a nominal sample frequency of 250 Hz.',
    ...(extra ? ['Light levels varied during calibration.', 'The test involved three research groups.'] : []),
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
  const quote = 'The second filter uses a wavelength of 490 nm during calibration.'
  const pageNo = extra === 'same-page' ? 3 : 7
  const slots = [...cards.map((card, i) => ({ ...card, candidate_hits: [i + 1] })), {
    source_path: extra === 'wrong-paper' ? 'Another.md' : 'Detector.md',
    evidence_quote: extra === 'same-text' ? cards[0].evidence_quote : quote,
    candidate_hits: [5], page_start: pageNo, page_end: pageNo,
  }]
  const supplemental = extra ? {
    refs_user_msg_id: extra === 'wrong-owner' ? 3 : 1,
    answer_quality: { has_hits: true, minimum_ok: true, citation_plan: {
      source: 'local_evidence_turn', system_a_enabled: true, system_b_enabled: false, slots,
    } },
    local_evidence_other_pages: [{
      source_anchor: extra === 'stale-link' ? 'kb-cite-local-3-0-1' : cards[0].anchor,
      slot: extra === 'cited' ? 1 : 5, page: extra === 'cited' ? 3 : pageNo,
    }, ...(extra === 'duplicate-slot' ? [{ source_anchor: cards[0].anchor, slot: 5, page: pageNo }] : [])],
  } : {}
  if (extra) {
    const pages = Array.from({ length: extra === 'missing-marker' ? 6 : 7 }, (_, i) =>
      `<!-- kb_page: ${i + 1} -->\n\n${(i === 6 && extra !== 'wrong-text') || i === 0 ? quote : 'Page ' + (i + 1) + ' of the detector study.'}`)
    if (extra === 'duplicate-marker') pages.push('<!-- kb_page: 7 -->\n\nDifferent text on another page.')
    await page.route('**/api/references/reader/doc', route => route.fulfill({
      json: { ok: true, source_path: 'Detector.md', source_name: 'Detector',
        markdown: pages.join('\n\n'), anchors: [], blocks: [] },
    }))
  }
  const packet = { version: 1, answer_markdown: body, rendered_body: body, rendered_content: body, cite_details: cards }
  await page.route('**/api/conversations/local-subquestions/messages**', route => route.fulfill({
    json: { messages: [
      { id: 1, role: 'user', content: prompt, created_at: 1 },
      { id: 2, role: 'assistant', content: body, created_at: 2, refs_user_msg_id: 1, meta: {
        ...supplemental, local_evidence_only: true, local_evidence_review: review, paper_guide_contracts: { render_packet: packet },
      } },
    ], has_more_before: false },
  }))
  await page.goto('/?conversation=' + id)
  await expect(page.locator('.kb-markdown-chat').last()).toContainText(mode === 'empty' ? 'No local evidence' : 'Detector latency')
  return page.getByTestId('local-evidence-review')
}

test('subquestion review uses the exact occurrence even when citations share a paper number', async ({ page }) => {
  const review = await openExcerptReview(page, 'valid')
  await expect(review.locator('summary')).toContainText(
    /共 3 问 · 词项匹配 1 · 待核对 1 · 未见线索 1|3 questions · 1 with matching terms · 1 to review · 1 with no clues/,
  )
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

test('numbers printed inside an excerpt are plain text even when they coincide with a clickable paper number', async ({ page }) => {
  await openExcerptReview(page, 'printed')
  const body = page.locator('.kb-markdown-chat').last()
  await expect(body).toContainText('Detector latency [1] was measured at 10 ms using two clocks [3, 17–20].')
  await expect(body.locator('.kb-cite-chip')).toHaveCount(2)
  await expect(body.locator('.kb-cite-chip-sysb, .kb-cite-link-orphan')).toHaveCount(0)
  await body.locator('.kb-cite-chip').first().click()
  await expect(page.getByTestId('citation-popover-system-a-evidence')).toContainText('10 ms')
})

test('review never substitutes a same-number citation for a stale anchor', async ({ page }) => {
  await expect(await openExcerptReview(page, 'stale')).toHaveCount(0)
})

test('an empty review contains no source actions even on a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 812 })
  const review = await openExcerptReview(page, 'empty')
  await expect(review.locator('summary')).toContainText(/共 2 问 · 未见线索 2|2 questions · 2 with no clues/)
  await expect(review.locator('summary')).not.toContainText(/词项匹配|matching terms|待核对|to review/)
  await review.locator('summary').click()
  await expect(review.locator('[data-review-status="missing"]')).toHaveCount(2)
  await expect(review.getByRole('button')).toHaveCount(0)
  expect(await review.evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
})

test('a saved extra page is a manual reader action without a fifth citation or a fabricated match', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 812 })
  const review = await openExcerptReview(page, 'valid', 'other')
  await expect(review.getByTestId('local-review-pages')).toBeHidden()
  await review.locator('summary').press('Enter')
  await expect(review.locator('li').last()).toHaveAttribute('data-review-status', 'missing')
  await expect(review.locator('li').last().getByRole('button')).toHaveCount(0)
  await expect(page.locator('.kb-markdown-chat a.kb-cite-chip')).toHaveCount(4)
  await expect(page.locator('.kb-markdown-chat').last()).not.toContainText('490 nm')
  const extra = review.getByTestId('local-review-pages')
  await expect(extra).toBeVisible()
  expect(await review.evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
  await extra.getByRole('button', { name: /打开第 7 页|Open page 7/ }).press('Enter')
  const reader = page.getByTestId('reader-content')
  const match = reader.locator('mark.kb-reader-inline-hit')
  await expect(match).toHaveCount(1)
  await expect(match).toContainText('490 nm')
  expect(await match.evaluate(node => [...document.querySelectorAll('[data-kb-page-marker]')]
    .filter(marker => marker.compareDocumentPosition(node) & Node.DOCUMENT_POSITION_FOLLOWING)
    .at(-1)?.getAttribute('data-kb-page-marker'))).toBe('7')
  await expect(page.getByTestId('citation-popover')).toBeHidden()
})

for (const mode of ['missing-marker', 'duplicate-marker'] as const) {
  test(`a ${mode} cannot locate the text on a different page`, async ({ page }) => {
    const review = await openExcerptReview(page, 'valid', mode)
    await review.locator('summary').click()
    await review.getByTestId('local-review-pages').getByRole('button').click()
    const reader = page.getByTestId('reader-content')
    await expect(reader).toContainText('490 nm')
    await expect(page.getByText(/找不到唯一的原页标记|source page is missing/i).first()).toBeVisible({ timeout: 15000 })
    await expect(reader.locator('.kb-reader-inline-hit, .kb-reader-focus')).toHaveCount(0)
  })
}

test('an original page may be available when its saved text has changed', async ({ page }) => {
  const review = await openExcerptReview(page, 'valid', 'wrong-text')
  await review.locator('summary').click()
  await review.getByTestId('local-review-pages').getByRole('button').click()
  const reader = page.getByTestId('reader-content')
  await expect(reader).toContainText('Page 7 of the detector study')
  await expect(page.getByText(/未能唯一匹配完整摘录|full excerpt has no unique match/i)).toBeVisible()
  await expect(reader.locator('.kb-reader-inline-hit')).toHaveCount(0)
  await expect(reader.locator('.kb-reader-focus')).toHaveAttribute('data-kb-page-marker', '7')
})

for (const mode of ['wrong-owner', 'wrong-paper', 'cited', 'stale-link', 'same-page', 'same-text', 'duplicate-slot'] as const) {
  test(`extra page rejects ${mode} while preserving the visible review`, async ({ page }) => {
    const review = await openExcerptReview(page, 'valid', mode)
    await review.locator('summary').click()
    await expect(review.getByRole('listitem')).toHaveCount(3)
    await expect(review.getByTestId('local-review-pages')).toHaveCount(0)
  })
}

test('a numbered introduction uses the actual source marker with reversible text', async ({ page }) => {
  await page.goto('/__message_list_test__')
  const result = await page.evaluate(async () => {
    const { findPagePassage, markPagePassage } = await import('/src/components/chat/reader/readerPagePassage.ts')
    const { clearReaderInlineHits } = await import('/src/components/chat/reader/readerDomUtils.ts')
    const root = document.createElement('article')
    const item = 'The reference device was operated at low power.'
    const quote = 'Two observations: 3. ' + item
    const block = { block_id: 'blk4', anchor_id: 'li04', doc_id: 'doc', kind: 'list_item',
      page_start: 3, page_end: 3, list_marker: '3.', raw_text: item }
    root.innerHTML = '<span data-kb-page-marker="3"></span><p>Two observations:</p><ol start="3">'
      + '<li data-kb-anchor-id="li04" data-kb-block-id="blk4"><p>' + item + '</p></li><li>Second item.</li></ol>'
    document.body.append(root)
    const li = root.querySelector('li')!
    const ol = root.querySelector('ol')!
    ol.style.listStyleType = 'decimal'
    const html = root.innerHTML
    const find = (text = quote, blocks = [block]) => findPagePassage(root, 3, text, blocks)!
    const rejected = [find(quote, []), find(quote, [block, block]), find(quote, [{ ...block, page_end: 4 }]),
      find(quote, [{ ...block, raw_text: item + ' Extra content' }]), find(quote, [{ ...block, list_marker: '3)' }]),
      find(quote.replace('3.', '1.'))].map(r => r.matched)
    li.setAttribute('value', '7')
    rejected.push(find().matched)
    li.removeAttribute('value')
    const hit = find()
    if (hit.matched) markPagePassage(hit)
    const exact = [...root.querySelectorAll('mark')].map(m => m.textContent).join(' ') === quote
    const markerHidden = getComputedStyle(li).listStyleType === 'none'
    clearReaderInlineHits(root)
    const restored = root.innerHTML === html && getComputedStyle(li).listStyleType === 'decimal'
    const withoutOrdinal = find(item).matched
    ol.style.listStyleType = 'none'
    const reset = find().matched
    ol.style.listStyleType = 'upper-roman'
    rejected.push(find().matched)
    root.remove()
    return { exact, restored, markerHidden, withoutOrdinal, reset, rejected }
  })
  expect(result).toEqual({ exact: true, restored: true, markerHidden: true, withoutOrdinal: true, reset: true, rejected: Array(8).fill(false) })
})

test('whole author addresses keep their existing nodes and never match a different destination', async ({ page }) => {
  await page.goto('/__message_list_test__')
  const results = await page.evaluate(async () => {
    const { findPagePassage, markPagePassage } = await import('/src/components/chat/reader/readerPagePassage.ts')
    const { clearReaderInlineHits } = await import('/src/components/chat/reader/readerDomUtils.ts')
    const address = 'first.name+lab@example.org'
    const literal = 'Field notes Kim ' + address + ' 2025 Observations'
    const root = document.createElement('div')
    root.innerHTML = '<span data-kb-page-marker="1"></span><p>Title. Field notes</p>'
      + '<p>Kim <a href="mailto:' + address + '" target="_blank" rel="noreferrer">' + address + '</a> 2025</p>'
      + '<p>Observations on soil chemistry.</p>'
    document.body.append(root)
    const markup = root.innerHTML
    const link = root.querySelector('a')!
    let clicks = 0
    link.onclick = e => { e.preventDefault(); clicks++ }
    const find = (s = literal) => findPagePassage(root, 1, s)!
    const partial = find('Kim first.name').matched
    const hit = find()
    if (hit.matched) markPagePassage(hit)
    const exact = [...root.querySelectorAll('mark')].map(m => m.textContent).join(' ') === literal
    clearReaderInlineHits(root)
    const restored = root.innerHTML === markup && link === root.querySelector('a')
    const mismatch = ['mailto:other@example.org', 'mailto:' + address + '?subject=x', '#elsewhere'].map(href => {
      link.setAttribute('href', href)
      return find().matched
    })
    root.remove()
    return { exact, partial, restored, clicks, mismatch }
  })
  expect(results).toEqual({ exact: true, partial: false, restored: true, clicks: 0, mismatch: [false, false, false] })
})

test('a literal inside an inert reference body remains reversible without touching reference actions', async ({ page }) => {
  await page.goto('/__message_list_test__')
  const states = await page.evaluate(async () => {
    const { findPagePassage, markPagePassage } = await import('/src/components/chat/reader/readerPagePassage.ts')
    const { clearReaderInlineHits } = await import('/src/components/chat/reader/readerDomUtils.ts')
    const root = document.createElement('div')
    const quote = 'Temperature gradients in the upper ocean. 1986, 10:22-38.'
    const entry = '<p class="kb-md-reference-entry"><span class="kb-md-reference-entry-body">Other text. 14 '
      + quote + ' 15 Another entry.</span></p>'
    root.innerHTML = '<i data-kb-page-marker="8"></i>' + entry + '<i data-kb-page-marker="9"></i>' + entry
    document.body.append(root)
    const initial = root.innerHTML
    const hit = () => findPagePassage(root, 8, quote)!
    const mark = markPagePassage(hit())
    const exact = mark?.textContent === quote && mark?.parentElement === root.querySelector('span')
    clearReaderInlineHits(root)
    const restored = root.innerHTML === initial
    const p = root.querySelector('p')!
    p.setAttribute('role', 'button')
    const action = hit().matched
    p.removeAttribute('role')
    p.querySelector('span')!.hidden = true
    const hidden = hit().matched
    p.querySelector('span')!.hidden = false
    p.insertAdjacentHTML('afterend', entry)
    const repeated = hit().matched
    root.remove()
    return { exact, restored, action, hidden, repeated }
  })
  expect(states).toEqual({ exact: true, restored: true, action: false, hidden: false, repeated: false })
})

test('a printed section title can lead directly into its first paragraph on the same page', async ({ page }) => {
  await page.goto('/__message_list_test__')
  const result = await page.evaluate(async () => {
    const { findPagePassage, markPagePassage } = await import('/src/components/chat/reader/readerPagePassage.ts')
    const { clearReaderInlineHits } = await import('/src/components/chat/reader/readerDomUtils.ts')
    const root = document.createElement('article')
    const dock = document.createElement('div')
    dock.setAttribute('role', 'region')
    dock.append(root)
    document.body.append(dock)
    const marker = '<span data-kb-page-marker="4">4</span>'
    const title = '<h3>2.1. Test conditions</h3>'
    const paragraph = '<p>The measurements were taken at 290 K. The result follows.</p>'
    const quote = 'Test conditions\nThe measurements were taken at 290 K.'
    const hit = (value = quote) => findPagePassage(root, 4, value)!
    root.innerHTML = marker + title + paragraph
    const initial = root.innerHTML
    const numbered = hit('2.1. ' + quote).matched
    const suffix = hit(quote.slice(5)).matched
    const only = hit('Test conditions').matched
    const found = hit()
    if (found.matched) markPagePassage(found)
    const marks = Array.from(root.querySelectorAll('mark'), m => m.textContent)
    clearReaderInlineHits(root)
    const restored = initial === root.innerHTML
    const invalid = [
      title + '<span data-kb-page-marker="5">5</span>' + paragraph,
      title + '<figure>Image</figure>' + paragraph,
      title.replace('<h3>', '<h3 role="button">') + paragraph,
      '<div tabindex="0">' + title + paragraph + '</div>',
      title + paragraph + title + paragraph,
      title.replace('Test', 'Unrelated test') + paragraph,
    ].map(html => {
      root.innerHTML = marker + html
      return hit().matched
    })
    dock.remove()
    return { numbered, suffix, only, marks, restored, invalid }
  })
  expect(result).toEqual({
    numbered: true, suffix: false, only: false, restored: true,
    marks: ['Test conditions', 'The measurements were taken at 290 K.'],
    invalid: [false, false, false, false, false, false],
  })
})

test('table row highlighting checks every visible cell and refuses duplicate or cross-page rows', async ({ page }) => {
  await page.goto('/__message_list_test__')
  const result = await page.evaluate(async () => {
    const { findPagePassage, findTablePassage, markPagePassage } = await import('/src/components/chat/reader/readerPagePassage.ts')
    const { clearReaderInlineHits } = await import('/src/components/chat/reader/readerDomUtils.ts')
    const root = document.createElement('div')
    const first = '<tr><td>Probe A</td><td>Control</td><td>1.4</td></tr>'
    const second = '<tr><td>Probe A</td><td>Tuned</td><td>-7.2%</td></tr>'
    const literal = '| Probe A | Tuned | -7.2% |'
    root.innerHTML = '<i data-kb-page-marker="1"></i><table><tbody>' + first + second + '</tbody></table>'
      + '<i data-kb-page-marker="2"></i><table><tbody>' + second + '</tbody></table>'
    document.body.append(root)
    const table = root.querySelector('table')!
    const html = root.innerHTML
    const changed = findTablePassage(table, literal.replace('-7.2%', '7.2%'))
    const cross = findTablePassage(table, literal.replace('-7.2%', '1.4'))
    const full = findTablePassage(root, literal)
    const local = findPagePassage(root, 1, literal)!
    if (local?.matched) markPagePassage(local)
    const marks = [...root.querySelectorAll('mark')].map(m => m.textContent)
    clearReaderInlineHits(root)
    const restored = html === root.innerHTML
    table.querySelector('tbody')!.insertAdjacentHTML('beforeend', second)
    const duplicate = findPagePassage(root, 1, literal)?.matched
    table.querySelector('tbody')!.lastElementChild!.remove()
    table.querySelector('tbody')!.lastElementChild!.querySelector('td')!.hidden = true
    const hidden = findTablePassage(table, literal)
    root.remove()
    return { changed: !!changed, cross: !!cross, full: !!full, marks, restored, duplicate, hidden: !!hidden }
  })
  expect(result).toEqual({ changed: false, cross: false, full: false, marks: ['Probe A', 'Tuned', '-7.2%'],
    restored: true, duplicate: false, hidden: false })
})

test('only a literal row and a distinct same-source, same-page prose anchor can be linked', async ({ page }) => {
  await page.goto('/__message_list_test__')
  const result = await page.evaluate(async () => {
    const { validTable } = await import('/src/components/chat/localTableBinding.ts')
    const table = { anchor: 'a', prose_anchor: 'b', headers: ['Unit', 'Latency (ms)'], values: ['D', '7'],
      caption: 'Table 4. Results', note: '', check_columns: false }
    const row = { anchor: 'a', pageStart: 2, pageEnd: 2, sourcePath: 'D.md', readerEvidenceQuote: '| D | 7 |' }
    const prose = { ...row, anchor: 'b', readerEvidenceQuote: 'As shown in Table 4, ...' }
    const targets = new Map([['a', { detail: row }], ['b', { detail: prose }]])
    const correct = validTable(table, targets)
    const changed = validTable({ ...table, values: ['D', '70'] }, targets)
    row.readerEvidenceQuote = '| D | 7 | 99 |'
    const merged = validTable({ ...table, values: ['D', '7 | 99'] }, targets)
    row.readerEvidenceQuote = '| D | 7 |'
    const missing = validTable({ ...table, prose_anchor: 'x' }, targets)
    const same = validTable({ ...table, prose_anchor: 'a' }, targets)
    prose.pageEnd = 3
    const otherPage = validTable(table, targets)
    prose.pageEnd = 2
    prose.sourcePath = 'Elsewhere.md'
    const otherSource = validTable(table, targets)
    return { correct, changed, merged, missing, same, otherPage, otherSource }
  })
  expect(result).toEqual({ correct: true, changed: false, merged: false, missing: false, same: false, otherPage: false, otherSource: false })
})

test('a contiguous header and first row reopen together without borrowing columns or jumping pages', async ({ page }) => {
  await page.goto('/__message_list_test__')
  const result = await page.evaluate(async () => {
    const { findPagePassage, markPagePassage } = await import('/src/components/chat/reader/readerPagePassage.ts')
    const { clearReaderInlineHits } = await import('/src/components/chat/reader/readerDomUtils.ts')
    const root = document.createElement('div')
    const literal = '|  | Latency (ms) | Error |\r\n| :--- | ---: | --- |\r\n| Trial | 7.2 | -3.1% |'
    const head = '<thead><tr><th></th><th>Latency (ms)</th><th>Error</th></tr></thead>'
    const values = '<tr><td>Trial</td><td>7.2</td><td>-3.1%</td></tr>'
    const table = '<table>' + head + '<tbody>' + values + '</tbody></table>'
    const marker = '<i data-kb-page-marker="2"></i>'
    root.innerHTML = '<i data-kb-page-marker="1"></i>' + table + marker + table
    document.body.append(root)
    const before = root.innerHTML
    const match = (q = literal) => findPagePassage(root, 1, q)?.matched
    const { buildHighlightQueries } = await import('/src/components/chat/reader/readerDomUtils.ts')
    const queries = buildHighlightQueries(literal)
    const found = findPagePassage(root, 1, queries[0])!
    if (found.matched) markPagePassage(found)
    const highlights = [...root.querySelectorAll('mark')].map(m => [m.parentElement?.tagName, m.textContent])
    clearReaderInlineHits(root)
    const restored = before === root.innerHTML
    const changed = match(literal.replace('(ms)', '(s)'))
    const shuffled = match(literal.replace('Latency (ms) | Error', 'Error | Latency (ms)'))
    const collapsed = match(literal.replace(' | ---: ', ' '))
    const changedSign = match(literal.replace('-3.1%', '3.1%'))
    const divider = match(literal.replace('---:', '12'))
    const first = root.querySelector('table')!
    const body = first.tBodies[0]
    body.insertAdjacentHTML('afterbegin', values.replace('Trial', 'Other'))
    const second = match()
    body.rows[0].remove()
    first.tHead!.rows[0].cells[1].colSpan = 2
    const merged = match()
    first.tHead!.rows[0].cells[1].colSpan = 1
    first.tHead!.hidden = true
    const hidden = match()
    first.tHead!.hidden = false
    first.insertAdjacentHTML('afterend', table)
    const duplicate = match()
    root.innerHTML = '<i data-kb-page-marker="1"></i><table>' + head + '<tbody></tbody></table>' + marker
      + '<table><tbody>' + values + '</tbody></table>'
    const across = match()
    root.remove()
    return { highlights, restored, exact: queries.length === 1 && queries[0] === literal, invalid: [changed, shuffled, collapsed, changedSign, divider, second, merged, hidden, duplicate, across] }
  })
  expect(result.highlights).toEqual([['TH', 'Latency (ms)'], ['TH', 'Error'], ['TD', 'Trial'], ['TD', '7.2'], ['TD', '-3.1%']])
  expect(result.restored).toBe(true)
  expect(result.exact).toBe(true)
  expect(result.invalid).toEqual(Array(10).fill(false))
})


test('a bold printed caption requires the whole label and literal caption on its physical page', async ({ page }) => {
  await page.goto('/__message_list_test__')
  const result = await page.evaluate(async () => {
    const { findPagePassage, markPagePassage } = await import('/src/components/chat/reader/readerPagePassage.ts')
    const { clearReaderInlineHits } = await import('/src/components/chat/reader/readerDomUtils.ts')
    const root = document.createElement('article')
    document.body.append(root)
    const text = 'Network architecture under the revised conditions.'
    const marker = '<span data-kb-page-marker="1"></span>'
    const next = '<span data-kb-page-marker="2"></span>'
    const paragraph = '<p><strong>Figure 4.</strong> ' + text + ' Additional observations.</p>'
    const original = marker + paragraph + next + paragraph
    const quote = '**Figure 4.** ' + text
    const match = (value = quote) => findPagePassage(root, 1, value)!
    root.innerHTML = original
    const hit = match()
    if (hit.matched) markPagePassage(hit)
    const mark = root.querySelector('mark')
    const label = mark?.querySelector('strong')?.textContent
    const visible = mark?.textContent
    clearReaderInlineHits(root)
    const restored = root.innerHTML === original
    const failures = [
      match(quote.replace('4.', '14.')).matched,
      match(quote.replace('Figure', 'Table')).matched,
      match(quote.replace('revised', 'original')).matched,
      ...[
        paragraph + paragraph,
        paragraph.replace(/<\/?strong>/g, ''),
        paragraph.replace('<strong>', '<strong hidden>'),
        paragraph.replace('<strong>', '<strong role="button">'),
        paragraph.replace('<p>', '<p>A prose mention of '),
        paragraph.replace('4.</strong>', '4</strong>.'),
        paragraph.replace('Figure 4.', 'Figure 5.'),
      ].map(markup => {
        root.innerHTML = marker + markup + next + paragraph
        return match().matched
      }),
    ]
    root.innerHTML = marker + '<figcaption><strong>Table S3.</strong> ' + text + '</figcaption>'
    const supplement = match('**Table S3.** ' + text).matched
    root.remove()
    return { visible, label, restored, failures, supplement }
  })
  expect(result.visible).toBe('Figure 4. Network architecture under the revised conditions.')
  expect(result.label).toBe('Figure 4.')
  expect(result.restored).toBe(true)
  expect(result.supplement).toBe(true)
  expect(result.failures).toEqual(Array(10).fill(false))
})


test('a narrow grouped card shows the requested values before the scrollable original row', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 850 })
  const id = 'local-grouped-row'
  const anchor = 'kb-cite-local-2-0-1'
  const values = ['D12', '1.1', '25', '2.3', '60', '< $10^{-7}$', '78']
  const headers = ['Unit', ...['2 hours', '8 hours', '12 hours'].flatMap(group =>
    [group + ' / p', group + ' / n ' + '$' + '{}_{eff}$'])]
  const literal = '| ' + values.join(' | ') + ' |'
  const table = { anchor, headers, values, prose_anchor: '', column_group: '12 hours',
    check_columns: false, note: '', caption: 'Table 4. Detector measurements under each condition.' }
  const card = { num: 1, anchor, page_start: 3, page_end: 3, binding_status: 'grounded', citation_route: 'system_a',
    title: 'Detector', source_name: 'Detector', source_path: 'Detector.md', evidence_source: 'local_evidence_excerpt',
    reader_evidence_quote: literal, evidence_quote: literal, card_evidence: literal }
  const content = '- ' + literal + ' [1](#' + anchor + ').'
  const packet = { version: 1, answer_markdown: content, rendered_body: content, rendered_content: content, cite_details: [card] }
  await installAppShellMocks(page, {
    rootConversations: [{ id, title: 'Detector', project_id: null, created_at: 1, updated_at: 2 }],
  })
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  await page.route('**/api/conversations/local-grouped-row/messages**', route => route.fulfill({
    json: { messages: [
      { id: 1, role: 'user', content: 'In Table 4 what was measured for D12 at 12 hours?', created_at: 1 },
      { id: 2, role: 'assistant', content, created_at: 2, refs_user_msg_id: 1, meta: {
        local_evidence_only: true, local_evidence_tables: [table], paper_guide_contracts: { render_packet: packet },
      } },
    ], has_more_before: false },
  }))
  await page.goto('/?conversation=' + id)
  const group = page.getByTestId('local-evidence-group')
  await expect(group).toBeVisible()
  await expect(group.locator('strong')).toHaveText('D12')
  await expect(group.locator('.kb-local-group-label span')).toHaveText('12 hours')
  await expect(group.locator('dd')).toHaveText(['< 10-7', '78'])
  await expect(group.locator('sup')).toHaveText('-7')
  await expect(group.locator('sub')).toHaveText('eff')
  await expect(group.locator('p')).toHaveText(table.caption)
  await expect(group.locator('table')).toBeHidden()
  for (const width of [320, 390, 820, 1440]) {
    await page.setViewportSize({ width, height: 850 })
    await expect.poll(() => group.evaluate(root => {
      const bounds = root.getBoundingClientRect()
      return bounds.left >= 0 && bounds.right <= innerWidth && root.scrollWidth <= root.clientWidth + 1
        && [...root.querySelectorAll('dt,dd')].every(el => el.scrollWidth <= el.clientWidth + 1)
    })).toBe(true)
  }
  await page.setViewportSize({ width: 390, height: 850 })
  await group.locator('summary').press('Enter')
  await expect(group.locator('table')).toBeVisible()
  await expect(group.locator('thead th')).toHaveText(headers)
  await expect(group.locator('tbody tr > *')).toHaveText(values)
  const scroller = group.getByRole('region')
  await scroller.evaluate(el => { el.scrollLeft = el.scrollWidth })
  await expect(group.locator('tbody th')).toBeInViewport()
  await expect(group.locator('tbody td').last()).toBeInViewport()
  await group.locator('summary').press('Enter')
  await page.getByTestId('local-evidence-tables').locator('button').press('Enter')
  await expect(page.getByTestId('citation-popover-system-a-evidence')).toContainText('D12')
})

test('a grouped card cannot manufacture an unverified metric or match a similarly named column', async ({ page }) => {
  await page.goto('/__message_list_test__')
  const results = await page.evaluate(async () => {
    const { validTable, groupColumns } = await import('/src/components/chat/localTableBinding.ts')
    const table = { anchor: 'a', prose_anchor: '', column_group: '2 days', values: ['X8', '3', '17', '2', '21'],
      headers: ['Name', '12 days / p', '12 days / n', '2 days / p', '2 days / n'],
      check_columns: false, caption: 'Table 2. Measurements', note: '' }
    const detail = { sourcePath: 'D.md', pageStart: 3, pageEnd: 3, readerEvidenceQuote: '| X8 | 3 | 17 | 2 | 21 |' }
    const targets = new Map([['a', { detail }]])
    const invalid = [
      { column_group: 'days' }, { column_group: '' }, { column_group: 2 }, { check_columns: true },
      { headers: [...table.headers.slice(0, 4), '2 days / wrong'] },
      { headers: [...table.headers.slice(0, 4), '2 days / p'] },
      { headers: [0, 1, 3, 2, 4].map(i => table.headers[i]) },
      { values: ['X8', '3', '17', '21', '2'] },
    ]
    return { correct: validTable(table, targets), selected: groupColumns(table),
      anyInvalid: invalid.some(change => validTable({ ...table, ...change }, targets)) }
  })
  expect(results).toEqual({ correct: true, selected: [3, 4], anyInvalid: false })
})


test('parameter rows keep a blank header, signed offsets and literal evidence on narrow screens', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 850 })
  const id = 'local-parameter-row'
  const anchor = 'kb-cite-local-2-0-1'
  const values = ['Offset (x ' + '$' + '{}_{eff}$)', '$−0.36^{+0.12}_{−0.03}$ m']
  const literal = '| ' + values.join(' | ') + ' |'
  const table = { anchor, headers: ['Measurement', ''], values, prose_anchor: '', parameter_row: true,
    check_columns: true, note: '', caption: 'Table III. Derived quantities for ASK125.' }
  const card = { num: 1, anchor, page_start: 2, page_end: 2, binding_status: 'grounded', citation_route: 'system_a',
    title: 'Sensors', source_name: 'Sensors', source_path: 'Sensors.md', evidence_source: 'local_evidence_excerpt',
    reader_evidence_quote: literal, evidence_quote: literal, card_evidence: literal }
  const content = '- ' + literal + ' [1](#' + anchor + ').'
  const packet = { version: 1, answer_markdown: content, rendered_body: content, rendered_content: content, cite_details: [card] }
  await installAppShellMocks(page, {
    rootConversations: [{ id, title: 'Sensors', project_id: null, created_at: 1, updated_at: 2 }],
  })
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  await page.route('**/api/conversations/local-parameter-row/messages**', route => route.fulfill({
    json: { messages: [
      { id: 1, role: 'user', content: 'What is the Offset in Table III?', created_at: 1 },
      { id: 2, role: 'assistant', content, created_at: 2, refs_user_msg_id: 1, meta: {
        local_evidence_only: true, local_evidence_tables: [table], paper_guide_contracts: { render_packet: packet },
      } },
    ], has_more_before: false },
  }))
  await page.goto('/?conversation=' + id)
  const review = page.getByTestId('local-evidence-tables')
  const grid = review.locator('[data-parameter="true"]')
  await expect(grid).toBeVisible()
  await expect(grid.locator('thead th')).toHaveText(['Measurement', ''])
  await expect(grid.locator('caption')).toHaveText(table.caption)
  await expect(grid.locator('tbody th sub')).toHaveText('eff')
  await expect(grid.locator('td [role=math]')).toHaveAttribute('title', values[1])
  await expect(grid.locator('td')).toContainText('−0.36')
  await expect(grid.locator('td sup')).toHaveText('+0.12')
  await expect(grid.locator('td sub')).toHaveText('−0.03')
  await expect(grid.locator(':scope > strong')).toHaveText(/第二列表头为空|second column has no heading/)
  const top = await grid.locator('td sup').boundingBox()
  const bottom = await grid.locator('td sub').boundingBox()
  expect(top && bottom && top.y + top.height <= bottom.y + 0.25 && Math.abs(top.x - bottom.x) < 1).toBeTruthy()
  await review.locator('button').press('Enter')
  await expect(page.getByTestId('citation-popover')).toBeVisible()
})

const clippedQuote = 'The detector latency was measured after the comparison group had completed the second calibration run '
  + 'with the same configuration and a fixed collection interval for all sensors, using the calibration procedure '
  + 'described in the appendix with the test results independently checked by a second group of researchers'
const startText = 'In the final experiment, '
const endText = ', but the difference was only significant for the smaller of the two sensors.'
const fullSentence = startText + clippedQuote + endText

async function openSentence(page: Page, mode = 'valid') {
  const id = 'clipped-quote'
  const prompt = 'What did the comparison measure?'
  const anchor = 'kb-cite-local-2-2-1'
  await installAppShellMocks(page, { rootConversations: [{ id, title: 'Timing', project_id: null, created_at: 1, updated_at: 2 }] })
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  const card = {
    num: 1, anchor, citation_route: 'system_a', page_start: 2, page_end: 2, binding_status: 'grounded',
    source_name: 'Detector', source_path: 'Detector.md', evidence_source: 'local_evidence_excerpt',
    reader_evidence_quote: clippedQuote, evidence_quote: clippedQuote, card_evidence: clippedQuote,
  }
  const body = '- …' + clippedQuote + '… [1](#' + anchor + ').'
  const slot = { source_path: mode === 'paper' ? 'Other.md' : 'Detector.md', page_start: 2, page_end: 2,
    evidence_quote: mode === 'excerpt' ? 'another excerpt' : clippedQuote, candidate_hits: [1] }
  const link = {
    anchor: mode === 'anchor' ? 'kb-cite-local-2-7-1' : anchor,
    page: mode === 'page' ? 1 : 2, slot: 1,
    sentence: mode === 'repeated' ? fullSentence + clippedQuote : mode === 'changed' ? fullSentence.replace('second', 'third') : fullSentence,
  }
  const packet = { version: 1, answer_markdown: body, rendered_body: body, rendered_content: body, cite_details: [card] }
  await page.route('**/api/conversations/clipped-quote/messages**', route => route.fulfill({
    json: { messages: [
      { id: 1, role: 'user', content: prompt, created_at: 1 },
      { id: 2, role: 'assistant', content: body, created_at: 2, refs_user_msg_id: 1, meta: {
        local_evidence_only: true, refs_user_msg_id: mode === 'owner' ? 8 : 1, canonical_hit_paths: ['Detector.md'],
        agent_trace: { context: { query_scope: 'library', requested_query_scope: 'library',
          selected_research_context_count: mode === 'selection' ? 1 : 0 } },
        answer_quality: { has_hits: true, minimum_ok: true, citation_plan: {
          source: 'local_evidence_turn', system_a_enabled: true, system_b_enabled: false, slots: [slot],
        } },
        local_sentence_contexts: mode === 'duplicate' ? [link, link] : [link], paper_guide_contracts: { render_packet: packet },
      } },
    ], has_more_before: false },
  }))
  await page.route('**/api/references/reader/doc', route => route.fulfill({
    json: { ok: true, source_path: 'Detector.md', source_name: 'Detector', anchors: [], blocks: [],
      markdown: '<!-- kb_page: 1 -->\n\n' + fullSentence + '\n\n<!-- kb_page: 2 -->\n\n' + fullSentence },
  }))
  await page.goto('/?conversation=' + id)
  await expect(page.locator('.kb-markdown-chat').last()).toContainText(clippedQuote)
  await expect(page.locator('a.kb-cite-chip')).toHaveCount(1)
  return page.getByTestId('local-sentence-contexts')
}

test('a single excerpt can reveal both ends of its source sentence and open only its own page', async ({ page }) => {
  const review = await openSentence(page)
  await expect(page.getByTestId('local-evidence-review')).toHaveCount(0)
  await expect(review.locator('blockquote')).toBeHidden()
  await review.locator('summary').focus()
  await page.keyboard.press('Enter')
  await expect(review.locator('blockquote')).toHaveText(fullSentence)
  expect(await review.locator('mark').allTextContents()).toEqual([startText, endText])
  await expect(page.locator('.kb-markdown-chat').last()).not.toContainText(endText)
  await review.getByRole('button').click()
  const target = page.getByTestId('reader-content').locator('.kb-reader-inline-hit').first()
  await expect(target).toBeVisible()
  await expect(target).toContainText(fullSentence)
  expect(await target.evaluate(el => Array.from(document.querySelectorAll('[data-kb-page-marker]'))
    .filter(p => Boolean(p.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING)).at(-1)
    ?.getAttribute('data-kb-page-marker'))).toBe('2')
})

for (const mode of ['anchor', 'owner', 'paper', 'page', 'selection', 'duplicate', 'excerpt', 'changed', 'repeated']) {
  test('a clipped sentence rejects inconsistent ' + mode + ' data', async ({ page }) => {
    await expect(await openSentence(page, mode)).toHaveCount(0)
  })
}

async function openUnpaginated(page: Page, change: 'valid' | 'edited' | 'moved' | 'duplicate') {
  const id = 'unpaginated'
  const quote = 'Sensitivity improved at the second checkpoint.'
  const full = 'We repeated the test. ' + quote + ' This only held at low power.'
  const fingerprint = createHash('sha256').update(full).digest('hex')
  const block = { block_id: 'blk_abc_00002', anchor_id: 'p_00002', kind: 'paragraph', doc_id: 'abc' }
  const card = {
    num: 1, anchor: 'kb-cite-local-2-0-1', citation_route: 'system_a', binding_status: 'grounded',
    source_name: 'Detector', source_path: 'Detector.md', evidence_source: 'local_evidence_excerpt',
    routing_reason: 'local_evidence_paragraph', evidence_fingerprint: fingerprint,
    reader_evidence_quote: quote, evidence_quote: quote, card_evidence: quote,
    anchor_id: block.anchor_id, block_id: block.block_id, anchor_kind: 'paragraph',
  }
  const body = '- ' + quote + ' [1](#' + card.anchor + ').'
  const packet = { version: 1, answer_markdown: body, rendered_body: body, rendered_content: body, cite_details: [card] }
  await installAppShellMocks(page, { rootConversations: [{ id, title: 'Detector', project_id: null, created_at: 1, updated_at: 2 }] })
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  await page.route('**/api/conversations/unpaginated/messages**', route => route.fulfill({
    json: { messages: [
      { id: 1, role: 'user', content: 'Where did the sensitivity improve?', created_at: 1 },
      { id: 2, role: 'assistant', content: body, created_at: 2, refs_user_msg_id: 1, meta: {
        local_evidence_only: true, paper_guide_contracts: { render_packet: packet },
      } },
    ], has_more_before: false },
  }))
  const other = 'The sensors were calibrated before the first test.'
  const paragraphs = [other, change === 'edited' ? full.replace('low', 'high') : full]
  if (change === 'moved') paragraphs.reverse()
  if (change === 'duplicate') paragraphs.push(full)
  const blocks = paragraphs.map((raw_text, i) => ({
    ...block, raw_text, text: raw_text, block_id: 'blk_abc_0000' + (i + 1), anchor_id: 'p_0000' + (i + 1),
    line_start: i * 2 + 1, line_end: i * 2 + 1, order_index: i + 1,
  }))
  await page.route('**/api/references/reader/doc', route => route.fulfill({
    json: { ok: true, source_path: 'Detector.md', source_name: 'Detector',
      markdown: paragraphs.join('\n\n'), anchors: blocks, blocks },
  }))
  await page.goto('/?conversation=' + id)
  await page.locator('a.kb-cite-chip').first().press('Enter')
  const popover = page.getByTestId('citation-popover')
  await expect(popover.locator('.kb-cite-pop-quote blockquote')).toHaveText(quote)
  await popover.locator('.kb-cite-pop-action-primary').click()
  const reader = page.getByTestId('reader-content')
  await expect(reader).toContainText(quote)
  await expect(reader.locator('[data-kb-page-marker]')).toHaveCount(0)
  return { reader, quote }
}

test('an unpaginated paper opens a verified paragraph without inventing a physical page', async ({ page }) => {
  const { reader, quote } = await openUnpaginated(page, 'valid')
  await expect(reader.locator('.kb-reader-inline-hit')).toHaveText(quote, { timeout: 12000 })
  await expect(reader.locator('.kb-reader-focus')).toHaveAttribute('data-kb-anchor-id', 'p_00002')
})

test('an unpaginated paragraph waits for the new source before showing cached text on reopen', async ({ page }) => {
  const { reader, quote } = await openUnpaginated(page, 'valid')
  await expect(reader.locator('.kb-reader-inline-hit')).toHaveText(quote, { timeout: 12000 })
  const panel = page.locator('.kb-reader-shell, .ant-drawer-content').filter({ has: reader })
  await panel.getByRole('button', { name: /^(close|关闭)$/i }).last().click()
  await expect(reader).not.toBeVisible()
  let release!: () => void
  const pause = new Promise<void>(resolve => { release = resolve })
  let waiting = false
  await page.route('**/api/references/reader/doc', async route => {
    waiting = true
    await pause
    await route.fulfill({ json: {
      ok: true, source_path: 'Detector.md', source_name: 'Detector', markdown: 'Updated source without the quote.',
      anchors: [], blocks: [],
    } })
  })
  await page.locator('a.kb-cite-chip').first().press('Enter')
  await page.getByTestId('citation-popover').locator('.kb-cite-pop-action-primary').click()
  try {
    await expect.poll(() => waiting).toBe(true)
    await expect(reader.getByText(quote, { exact: false })).toHaveCount(0)
    await expect(reader.locator('.kb-reader-inline-hit, .kb-reader-focus')).toHaveCount(0)
  } finally {
    release()
  }
  await expect(reader).toContainText('Updated source')
  await expect(reader.locator('.kb-reader-inline-hit, .kb-reader-focus')).toHaveCount(0)
})

for (const change of ['edited', 'moved', 'duplicate'] as const) {
  test('an unpaginated paragraph rejects a source change on open (' + change + ')', async ({ page }) => {
    const { reader } = await openUnpaginated(page, change)
    await expect(page.getByText(/无法核对原段落|could not verify the original paragraph/i).first()).toBeVisible({ timeout: 12000 })
    await expect(reader.locator('.kb-reader-inline-hit, .kb-reader-focus')).toHaveCount(0)
  })
}

test('a continued sentence requires a unique complete copy across the indicated page break', async ({ page }) => {
  await page.goto('/__message_list_test__')
  const result = await page.evaluate(async () => {
    const { continuedQuote } = await import('/src/components/chat/reader/continuedQuote.ts')
    const a = 'We used the electro-'
    const b = 'magnetic spectrum for every sample.'
    const quote = 'We used the electromagnetic spectrum for every sample.'
    const md = '<!-- kb_page: 4 -->\nOther text. ' + a + '\n<!-- kb_page: 5 -->\n' + b + ' A control.'
    const split = (text: string, end = 5, q = quote) => continuedQuote(text, 4, end, q)
    return [
      split(md),
      [split(md, 6), split(md + md), split(md.replace('5 -->', '6 -->')), split(md.replace('every', 'one')),
        split(md.replace(b, b + ' ' + b)), split(md.replace(a, a + ' extra')),
        split(md.replace(a, quote + ' ' + a)), split(md, 5, quote.slice(0, -2)), split(md.replace('used', 'used\n\na'))],
    ]
  })
  expect(result[0]).toEqual({ page: 4, first: 'We used the electro-', second: 'magnetic spectrum for every sample.' })
  expect(result[1]).toEqual(Array(9).fill(null))
})

for (const changed of [false, true]) {
  test('a continued local quotation ' + (changed ? 'does not relocate changed text' : 'keeps each half on its own PDF page'), async ({ page }) => {
    const id = 'continued-evidence'
    const anchor = 'kb-cite-local-2-0-1'
    const first = 'We collected 24 temperature measurements during the morning'
    const second = 'and repeated the entire test at night.'
    const quote = first + ' ' + second
    const content = '- ' + quote + ' [1](#' + anchor + ').'
    const card = {
      num: 1, anchor, citation_route: 'system_a', page_start: 2, page_end: 3, binding_status: 'grounded',
      source_name: 'Detector', source_path: 'Detector.md', evidence_source: 'local_evidence_excerpt',
      reader_evidence_quote: quote, evidence_quote: quote, card_evidence: quote, routing_reason: 'local_evidence_turn',
    }
    const packet = { version: 1, answer_markdown: content, rendered_body: content, rendered_content: content, cite_details: [card] }
    await installAppShellMocks(page, { rootConversations: [{ id, title: 'Detector', project_id: null, created_at: 1, updated_at: 2 }] })
    await installIdleReferenceMocks(page)
    await installEmptyCitationShelfMock(page)
    await page.route('**/api/conversations/continued-evidence/messages**', route => route.fulfill({
      json: { messages: [
        { id: 1, role: 'user', content: 'How did they repeat the measurements?', created_at: 1 },
        { id: 2, role: 'assistant', content, created_at: 2, refs_user_msg_id: 1, meta: {
          local_evidence_only: true, paper_guide_contracts: { render_packet: packet },
        } },
      ], has_more_before: false },
    }))
    const markdown = ['<!-- kb_page: 1 -->', quote, '<!-- kb_page: 2 -->', 'Methods. ' + first,
      '<!-- kb_page: 3 -->', changed ? 'and changed the experimental setup.' : second, '<!-- kb_page: 4 -->', second].join('\n')
    await page.route('**/api/references/reader/doc', route => route.fulfill({
      json: { ok: true, source_path: 'Detector.md', source_name: 'Detector', anchors: [], blocks: [], markdown },
    }))
    const requests: [number, string][] = []
    await page.route('**/api/figures/page-info**', async route => {
      const params = new URL(route.request().url()).searchParams
      const p = Number(params.get('page'))
      const text = params.get('highlight_text') || ''
      if (text) requests.push([p, text])
      await route.fulfill({ json: {
        available: true, page: p, page_count: 4, pdf_name: 'Detector.pdf', image_url: 'test',
        highlight_match_kind: text ? 'passage' : 'none', highlight_boxes: text ? [{ x: .1, y: .2, w: .3, h: .1 }] : [],
      } })
    })
    await page.route('**/api/figures/page-render**', route => route.fulfill({
      contentType: 'image/png',
      body: Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC', 'base64'),
    }))
    await page.goto('/?conversation=' + id)
    await page.locator('.kb-cite-chip').first().click()
    await page.getByTestId('citation-popover').locator('.kb-cite-pop-action-primary').click()
    const marks = page.getByTestId('reader-content').locator('.kb-reader-inline-hit')
    if (changed) {
      await expect(page.locator('.kb-reader-page-notice')).toBeVisible()
      await expect(marks).toHaveCount(0)
    } else {
      await expect(marks).toHaveText([first, second])
    }
    await page.getByTestId('reader-view-mode-pdf').click()
    const tag = page.getByTestId('reader-inline-pdf-highlight-badge')
    await expect(page.getByTestId('reader-inline-pdf-indicator')).toHaveText('P2 / 4')
    if (!changed) await expect(tag).toContainText(/1\/2|part 1 of 2/)
    await page.getByTestId('reader-inline-pdf-next').click()
    await expect(page.getByTestId('reader-inline-pdf-indicator')).toHaveText('P3 / 4')
    if (!changed) await expect(tag).toContainText(/2\/2|part 2 of 2/)
    await page.getByTestId('reader-inline-pdf-next').click()
    await expect(page.getByTestId('reader-inline-pdf-indicator')).toHaveText('P4 / 4')
    await expect(tag).toHaveCount(0)
    await page.getByTestId('reader-inline-pdf-prev').click()
    await expect(page.getByTestId('reader-inline-pdf-indicator')).toHaveText('P3 / 4')
    if (!changed) await expect(tag).toContainText(/2\/2|part 2 of 2/)
    if (!changed) {
      await page.getByTestId('reader-open-pdf-page').click()
      const modalBadge = page.getByTestId('reader-pdf-highlight-badge')
      await expect(modalBadge).toContainText(/2\/2|part 2 of 2/)
      await page.getByTestId('reader-pdf-prev-page').click()
      await expect(modalBadge).toContainText(/1\/2|part 1 of 2/)
    }
    expect([...new Set(requests.map(r => JSON.stringify(r)))]).toEqual(
      changed ? [] : [[2, first], [3, second]].map(r => JSON.stringify(r)))
  })
}
