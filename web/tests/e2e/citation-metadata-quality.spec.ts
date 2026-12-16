import { expect, test } from '@playwright/test'
import { copyLiteralEvidenceSelection } from '../../src/components/chat/literalEvidenceClipboard'
import { mixedEquationProseMatches } from '../../src/components/chat/reader/readerAstIdentity'
import { createReaderBlockResolver } from '../../src/components/chat/reader/readerBlockResolver'

test('reader block matcher distinguishes moved text, duplicate paragraphs and nearby lines', () => {
  const repeated = 'The same observation appears in two paragraphs.'
  const unique = 'Independent noise is required for the derivation.'
  const block = (id: string, line: number, text: string, kind = 'paragraph') => ({
    doc_id: 'paper', anchor_id: id, block_id: id, kind, line_start: line, line_end: line + 1, text,
  })
  const node = (value: string, line: number) => ({ value, position: { start: { line }, end: { line } } })
  const resolver = createReaderBlockResolver([
    block('first', 2, repeated), block('second', 10, repeated),
    block('heading', 16, unique, 'heading'), block('body', 32, unique),
    block('image', 40, '', 'figure'),
  ])!
  expect(resolver.pick(node(unique, 2), ['p'])?.blockId).toBe('body')
  expect(resolver.pick(node(unique, 32), ['h2'])?.blockId).toBe('heading')
  expect(resolver.pick(node(repeated, 11), ['paragraph'])?.blockId).toBe('second')
  expect(resolver.pick(node(repeated, 9), ['paragraph'])).toBeNull()
  expect(resolver.pick({ value: repeated }, ['p'])).toBeNull()
  expect(resolver.pick(node('Entirely unrelated material.', 10), ['p'])).toBeNull()
  expect(resolver.pick(node('', 39), ['figure'])).toBeNull()
  expect(resolver.pick(node('', 40), ['figure'])?.blockId).toBe('image')
})

test('reader overlap resolves text ties by source extent and rejects unrelated longer matches', () => {
  const value = 'time interval between successive observations'
  const block = (id: string, text: string, start: number, end: number, kind = 'paragraph') => ({
    doc_id: 'paper', anchor_id: id, block_id: id, kind, line_start: start, line_end: end, text,
  })
  const node = { value, position: { start: { line: 10 }, end: { line: 13 } } }
  const narrow = block('narrow', value, 10, 11)
  const moved = block('moved', value, 20, 23)
  const full = block('full', 'time interval between repeated observations', 10, 13)
  const unrelated = block('other', 'variance of the sample mean', 10, 13)
  const tied = block('tied', value, 10, 11, 'heading')
  const pick = (items: typeof full[]) =>
    createReaderBlockResolver(items)!.pick(node, ['h2', 'p'])?.blockId
  expect(pick([narrow, full])).toBe('narrow')
  expect(pick([narrow, full, moved])).toBe('full')
  expect(pick([unrelated, narrow, moved])).toBe('narrow')
  expect(pick([narrow, tied])).toBe('narrow')
  expect(pick([tied, narrow])).toBe('tied')
})

test('reader word frequencies match a full comparison including repeats, ties and unmatched requests', () => {
  const block = (text: string, i: number) => ({
    doc_id: 'paper', anchor_id: 'a' + i, block_id: 'b' + i, kind: 'paragraph', line_start: i + 1, text,
  })
  // The fixtures use plain lowercase words only. Consume occurrences one by
  // one so this oracle does not share the resolver's representation.
  const score = (a: string, b: string) => {
    if (!a || !b) return 0
    if (a === b) return 1
    if (Math.min(a.length, b.length) >= 12 && (a.includes(b) || b.includes(a))) return 0.92
    const words = a.split(' ')
    const remaining = b.split(' ')
    if (Math.min(words.length, remaining.length) < 4) return 0
    const length = words.length + remaining.length
    let count = 0
    for (const word of words) {
      const j = remaining.indexOf(word)
      if (j < 0) continue
      remaining.splice(j, 1)
      count++
    }
    return 2 * count / length
  }
  const vocabulary = ['depth', 'depth', 'corpus', 'round', 'average', 'epoch', 'epoch', 'sample', 'length', 'series']
  let state = 537
  const sample = (n: number) => Array.from({ length: n }, () => {
    state = (state * 16807) % 2147483647
    return vocabulary[state % vocabulary.length]
  }).join(' ')
  const blocks = Array.from({ length: 81 }, (_, i) => block(sample(4 + i % 13), i))
  const queries = blocks.flatMap(({ text }) => [text, text.slice(2), text.split(' ').reverse().join(' '), sample(7)])
  const expected = queries.map(q => {
    const rows = blocks.map(b => ({ id: b.block_id, value: score(q, b.text) })).sort((a, b) => b.value - a.value)
    return rows[0].value >= 0.58 && rows[0].value - rows[1].value >= 0.08 ? rows[0].id : null
  })
  const resolver = createReaderBlockResolver([{ ...block('invalid', -1), line_start: 0 }, ...blocks])!
  expect(expected).toContain(null)
  expect(expected.filter(Boolean).length).toBeGreaterThan(50)
  expect(queries.map(value => resolver.pick({ value }, ['p'])?.blockId ?? null)).toEqual(expected)
  expect(queries.slice().reverse().map(value => resolver.pick({ value }, [])?.blockId ?? null)).toEqual(expected.reverse())
})

test('reader substring matching remains literal for short, non-tokenized and repeated text', () => {
  const block = (text: string, i: number, kind = 'paragraph') => ({
    doc_id: 'paper', anchor_id: 'a' + i, block_id: 'b' + i, kind, line_start: i, text,
  })
  const phrase = '训练时间和采样间隔之间的关系'
  const resolver = createReaderBlockResolver([
    block('前言' + phrase + '附录', 1), block('isolatedabcdefghijklword', 2),
    block('abcdefghijklmno', 3, 'heading'), block('obs obs obs obs', 4),
  ])!
  expect(resolver.pick({ value: phrase }, ['paragraph'])?.blockId).toBe('b1')
  expect(resolver.pick({ value: 'abcdefghijkl' }, ['p'])?.blockId).toBe('b2')
  expect(resolver.pick({ value: 'abcdefghijk' }, ['p'])).toBeNull()
  expect(resolver.pick({ value: 'abcdefghijkl' }, ['p', 'heading'])).toBeNull()
  expect(resolver.pick({ value: 'prefix abcdefghijklmno suffix' }, ['h1'])?.blockId).toBe('b3')
  expect(resolver.pick({ value: 'obs obs length epoch' }, ['p'])).toBeNull()
  expect(resolver.pick({ value: 'obs depth obs obs' }, ['p'])?.blockId).toBe('b4')
  expect(resolver.pick({ value: 'unrelated text entirely different' }, ['p'])).toBeNull()
})

test('mixed equation source identity requires its complete prose and actual source line range', () => {
  const prose = 'Proposition 9. Assume independent observations with zero mean noise.'
  const item = { kind: 'equation', token: { text: `**Proposition 9.** Assume independent observations with zero mean noise.\n$$R(f)=Q(f)+V$$` }, lineStart: 7, lineEnd: 10 }
  const node = { value: prose, position: { start: { line: 7 }, end: { line: 7 } } }
  expect(mixedEquationProseMatches(node, item)).toBe(true)
  expect(mixedEquationProseMatches({ ...node, value: prose.replace('zero mean', 'nonzero mean') }, item)).toBe(false)
  expect(mixedEquationProseMatches({ ...node, position: { start: { line: 17 }, end: { line: 17 } } }, item)).toBe(false)
  expect(mixedEquationProseMatches(node, { ...item, kind: 'paragraph' })).toBe(false)
  expect(mixedEquationProseMatches(node, { ...item, token: { text: '$$R(f)=Q(f)+V$$' } })).toBe(false)
})

test('verified mixed-source prose highlights its complete visible phrase across emphasis', async ({ page }) => {
  await page.goto('/__message_list_test__?scenario=agent-answer-contract-source-precedence')
  const result = await page.evaluate(async () => {
    const { resolveDirectTargetNode, buildHighlightQueries, highlightExactTextInContainer } = await import('/src/components/chat/reader/readerDomUtils.ts')
    const { mixedProseHighlightSeed } = await import('/src/components/chat/reader/mixedEquationTarget.ts')
    const prose = 'Proposition 9. Assume independent observations with zero mean noise.'
    const source = '**Proposition 9.** Assume independent observations with zero mean noise.\n$$R(f)=Q(f)+V$$'
    const root = document.createElement('article')
    root.innerHTML = '<p data-kb-source-prose="1" data-kb-block-id="mixed-9" data-kb-anchor-id="eq-9"><strong>Proposition 9.</strong> Assume independent observations with zero mean noise.</p><div class="katex-display" data-kb-block-id="mixed-9" data-kb-anchor-id="eq-9"><span class="katex-mathml"><math><semantics><annotation encoding="application/x-tex">R(f)=Q(f)+V</annotation></semantics></math></span></div>'
    document.body.append(root)
    const block = { block_id: 'mixed-9', anchor_id: 'eq-9', kind: 'equation', raw_text: source, text: source }
    const target = resolveDirectTargetNode(root, [block], { blockId: 'mixed-9', anchorId: 'eq-9', anchorKind: 'equation', evidenceQuote: source }).target!
    const seed = mixedProseHighlightSeed(target, source)
    const hit = buildHighlightQueries(seed, { anchorKind: 'paragraph' }).map((query) => highlightExactTextInContainer(target, query)).find(Boolean)
    const changed = highlightExactTextInContainer(target, seed.replace('zero mean', 'nonzero mean'))
    const math = resolveDirectTargetNode(root, [block], { blockId: 'mixed-9', anchorId: 'eq-9', anchorKind: 'equation', evidenceQuote: '$$R(f)=Q(f)+V$$' }).target!
    root.querySelector('annotation')!.remove()
    const unverified = resolveDirectTargetNode(root, [block], { blockId: 'mixed-9', anchorId: 'eq-9', anchorKind: 'equation', evidenceQuote: source }).target
    return { proseTarget: target.tagName === 'P', exact: hit?.textContent === prose, changedRejected: !changed, mathPreserved: mixedProseHighlightSeed(math, '$$R(f)=Q(f)+V$$') === '$$R(f)=Q(f)+V$$', unverifiedMathRejected: unverified?.tagName !== 'P' }
  })
  expect(result).toEqual({ proseTarget: true, exact: true, changedRejected: true, mathPreserved: true, unverifiedMathRejected: true })
})

test('literal evidence selection keeps native clipboard newlines and partial selections', async ({ page }) => {
  await page.context().grantPermissions(['clipboard-read', 'clipboard-write'])
  await page.goto('/__message_list_test__?scenario=agent-answer-contract-source-precedence')
  const literal = '**Proposition 9.** Assume independent observations.\n$$\nR(f)=Q(f)+V\n$$'
  await page.evaluate(({ literal, handler }) => {
    const quote = document.createElement('blockquote')
    quote.id = 'literal-copy-regression'
    quote.style.whiteSpace = 'pre-wrap'
    quote.textContent = literal
    quote.addEventListener('copy', (0, eval)(`(${handler})`))
    document.body.append(quote)
    const range = document.createRange()
    range.selectNodeContents(quote)
    getSelection()?.removeAllRanges()
    getSelection()?.addRange(range)
  }, { literal, handler: copyLiteralEvidenceSelection.toString() })
  await page.keyboard.press('Control+c')
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(literal)
  await page.evaluate(() => {
    const quote = document.getElementById('literal-copy-regression')!
    const range = document.createRange()
    range.setStart(quote.firstChild!, 19)
    range.setEnd(quote.firstChild!, quote.textContent!.length)
    getSelection()?.removeAllRanges()
    getSelection()?.addRange(range)
  })
  await page.keyboard.press('Control+c')
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(literal.slice(19))
})
import {
  citationFormats,
  cleanCitationDisplayText,
  mergeCiteMeta,
  normalizeCiteDetail,
  shelfItemMetadataFieldRejected,
  shelfItemNeedsExportMetadataPass,
  strictRepairMerge,
  toShelfItem,
  type CiteShelfItem,
} from '../../src/components/chat/citationState'
import {
  metadataQualityNeedsRepair,
  metadataQualityReady,
  sourceOpenQualityView,
  sourceQualityForItem,
} from '../../src/components/chat/citeShelfDisplay'
import {
  SHELF_MAX_ITEMS,
  articleSummaryPatchFromMeta,
  dedupeShelfItems,
  mergeShelfItemReaderLocateResult,
  mergeShelfItemWithLive,
  shelfDiscoverySourceDetail,
  shelfItemHasDisplayableArticleSummary,
  shelfItemHasUsableLibraryFullText,
  shelfItemNeedsPersistedMetadataHydrate,
  shelfLibraryFullTextDetail,
} from '../../src/components/chat/citeShelfRuntime'
import { restoreShelfItems } from '../../src/components/chat/citeShelfStorage'
import type { ReaderLocateResult } from '../../src/components/chat/reader/readerTypes'
import { prepareRefsPanelHits } from '../../src/components/refs/refsPanelDisplay'
import { selectLocalizedRefCardText } from '../../src/components/refs/refCardCopy'
import { buildEvidenceCardViewModel } from '../../src/components/chat/evidenceCardViewModel'
import { buildSystemAEvidenceCardModel } from '../../src/components/chat/citationPopoverSystemA'

test('verified source excerpts keep the full literal in popovers and the evidence drawer', () => {
  const literal = String.raw`**Source** $\sigma\in[0,55]$ and $\mathbb{E}[y\mid x]$ remain literal.`
    + '\n' + 'A continuous source passage retains its context and punctuation. '.repeat(14).trimEnd()
  expect(literal.length).toBeGreaterThan(520)
  const detail = normalizeCiteDetail({
    anchor: 'source-excerpt', source_path: 'paper.en.md', citation_route: 'system_a',
    evidence_source: 'verified_source_excerpt', evidence_quote: literal, card_evidence: literal,
    card_display_contract_version: 2,
  })!
  const drawer = buildEvidenceCardViewModel(detail, { evidenceLimit: 320 })
  expect(drawer.evidencePreview).toBe(literal)
  expect(drawer.isEvidenceExcerpt).toBe(false)
  const popover = buildSystemAEvidenceCardModel({
    detail, S: { cite_answer_point: 'Claim', cite_evidence_focus: 'Focus', cite_original_evidence: 'Source', cite_reliability: 'Support' },
    isSystemB: false, cardTakeaway: '', cardTakeawayLabel: '', cardClaimLabel: '',
    cardEvidenceLabel: 'Source', cardSupportLabel: '', cardQualityFlags: [], cardWarning: '',
    hasBindingState: false, supportText: '',
  })
  expect(popover.contentCard.evidencePreview).toBe(literal)
  expect(popover.contentCard.isEvidenceExcerpt).toBe(false)
  const legacy = buildEvidenceCardViewModel({ ...detail, evidenceSource: 'legacy' }, { evidenceLimit: 320 })
  expect(legacy.evidencePreview.length).toBeLessThan(literal.length)
})

test('reader prefers a complete source literal and can mark consecutive text without crossing pages', async ({ page }) => {
  await page.goto('/__message_list_test__?scenario=agent-answer-contract-source-precedence')
  const result = await page.evaluate(async () => {
    const { buildHighlightQueries, clearReaderInlineHits } = await import('/src/components/chat/reader/readerDomUtils.ts')
    const { highlightAdjacentParagraphs } = await import('/src/components/chat/reader/readerAdjacentQuote.ts')
    const sentence = 'This method uses "position features" to trace the original location.'
    const queries = buildHighlightQueries(sentence)
    const root = document.createElement('article')
    document.body.append(root)
    const marker = '<p><span data-kb-page-marker="1">Page 1</span></p>'
    const labels = Array.from({ length: 11 }, (_, i) => `Label ${i}`)
    const blocks = ['3.1. Measurement setup', ...labels, 'The measured time was .07 seconds. More results.']
    const html = blocks.map(text => `<p>${text}</p>`).join('\n')
    const quote = ['Measurement setup', ...labels, 'The measured time was .07 seconds.'].join(' ')
    root.innerHTML = marker + html
    const before = root.innerHTML
    const target = root.querySelectorAll('p')[7]
    const hit = highlightAdjacentParagraphs(root, target, quote)
    const marks = [...root.querySelectorAll('mark')]
    const exact = marks.map(n => n.textContent).join(' ') === quote && hit === marks[0]
    clearReaderInlineHits(root)
    const restored = before === root.innerHTML
    const rejected = [
      [marker + html, quote.replace('.07', '.08')],
      [html, quote],
      [marker + '<p>Repeated passage</p>'.repeat(3), 'Repeated passage Repeated passage'],
      [marker + html.replace('<p>Label 4', '<p><span data-kb-page-marker="2">Page 2</span></p><p>Label 4'), quote],
      [marker + html.replace('Label 4', '<a href="#">Label 4</a>'), quote],
      [marker + html.replace('<p>Label 4', '<p hidden>Label 4'), quote],
      [marker + html + '<p>Unrelated</p>', quote],
    ].map(([source, text], i) => {
      root.innerHTML = source
      const focus = i === 6 ? root.lastElementChild! : root.querySelectorAll('p')[i === 2 ? 2 : 7]
      return !highlightAdjacentParagraphs(root, focus as HTMLElement, text) && !root.querySelector('mark')
    })
    root.remove()
    return { preferred: queries[0] === sentence, fallback: queries.includes('position features'), exact, count: marks.length, restored, rejected }
  })
  expect(result).toEqual({ preferred: true, fallback: true, exact: true, count: 13, restored: true, rejected: Array(7).fill(true) })
})

test('a page-bound local excerpt matches only once on its own page, even with formula signals', async ({ page }) => {
  await page.goto('/__message_list_test__?scenario=agent-answer-contract-source-precedence')
  const result = await page.evaluate(async () => {
    const { findPagePassage, markPagePassage } = await import('/src/components/chat/reader/readerPagePassage.ts')
    const { readerTargetPage } = await import('/src/components/chat/reader/readerPageMarkers.ts')
    const { clearReaderInlineHits } = await import('/src/components/chat/reader/readerDomUtils.ts')
    const root = document.createElement('article')
    document.body.append(root)
    const marker = (pageNo: number) => '<p><span data-kb-page-marker="' + pageNo + '">Page ' + pageNo + '</span></p>'
    const leading = 'For this run we used a drop rate = 0.1.'
    const next = 'The label correction used ε = 0.2 [36].'
    const both = leading + ' ' + next
    const cite = '<a href="#kb-cite-reader-paper-36" class="kb-cite-chip-sysb">[36]</a>'
    const content = '<p><a href="#">Outside the excerpt</a>. ' + leading + '</p><p>' + next.replace('[36]', cite) + ' After.</p>'
    root.innerHTML = marker(1) + content + marker(2) + content + marker(3)
    const html = root.innerHTML
    const link = root.querySelectorAll<HTMLAnchorElement>('.kb-cite-chip-sysb')[1]!
    let clicks = 0
    link.onclick = e => { e.preventDefault(); clicks++ }
    const found = findPagePassage(root, 2, both)
    const excerpt = found?.matched && markPagePassage(found)
    const marks = Array.from(root.querySelectorAll('mark'))
    const exact = Boolean(excerpt) && marks.length === 2 && marks.map(m => m.textContent).join(' ') === both
    const second = root.querySelector('[data-kb-page-marker="2"]')!
    const rightPage = marks.every(m => second.compareDocumentPosition(m) & Node.DOCUMENT_POSITION_FOLLOWING)
    root.querySelector<HTMLAnchorElement>('mark a')?.click()
    clearReaderInlineHits(root)
    root.querySelectorAll<HTMLAnchorElement>('.kb-cite-chip-sysb')[1]?.click()
    const restored = root.innerHTML === html && root.querySelectorAll('.kb-cite-chip-sysb')[1] === link
    root.innerHTML = marker(1) + content.replace(cite, '<a href="#">[36]</a>')
    const untrustedLink = findPagePassage(root, 1, both)?.matched
    root.innerHTML = marker(1) + content + marker(2) + content + content
    const ambiguous = findPagePassage(root, 2, both)
    const fallbackPage = readerTargetPage(root, ambiguous!.target, 1)
    const fallbackHighlight = markPagePassage(ambiguous!)
    const missing = findPagePassage(root, 3, both)
    root.innerHTML = marker(1) + '<p>' + leading + '</p>' + marker(2) + '<p>' + next + '</p>'
    const across = findPagePassage(root, 1, both)
    root.remove()
    return { exact, rightPage, clicks, restored, untrustedLink, duplicate: ambiguous?.matched,
      fallbackPage, fallbackHighlight, missing, across: across?.matched }
  })
  expect(result).toEqual({ exact: true, rightPage: true, clicks: 2, restored: true, untrustedLink: false,
    duplicate: false, fallbackPage: 2, fallbackHighlight: null, missing: null, across: false })
})

test('local evidence cards keep the decimal literal and page when metadata arrives', () => {
  const literal = 'The per-pattern dwell time was 1/1440 seconds, so each depth map was acquired in .07 seconds.'
    + '\n' + 'Data [11] and |x| remain part of the same source passage. '.repeat(9).trimEnd()
  const detail = normalizeCiteDetail({
    anchor: 'kb-cite-local-23-3-5', num: 1, source_path: '1309.4385.md', page_start: 11, page_end: 11,
    citation_route: 'system_a', evidence_source: 'local_evidence_excerpt',
    evidence_quote: literal, card_evidence: literal, reader_evidence_quote: literal,
    card_display_contract_version: 2,
  })!
  const enriched = mergeCiteMeta(detail, {
    title: 'Depth mapping', evidence_quote: 'Excerpt from page 4.', card_evidence: 'Another result.',
    reader_evidence_quote: 'Another result.', page_start: 4, page_end: 4, citation_count: 28,
  })
  for (const current of [detail, enriched]) {
    expect(current.evidenceQuote).toBe(literal)
    expect(current.readerEvidenceQuote).toBe(literal)
    expect(current.evidenceSource).toBe('local_evidence_excerpt')
    expect(current.pageStart).toBe(11)
    expect(buildEvidenceCardViewModel(current).evidencePreview).toBe(literal)
    const popover = buildSystemAEvidenceCardModel({
      detail: current, S: { cite_answer_point: 'Claim', cite_evidence_focus: 'Focus', cite_original_evidence: 'Source', cite_reliability: 'Support' },
      isSystemB: false, cardTakeaway: '', cardTakeawayLabel: '', cardClaimLabel: '',
      cardEvidenceLabel: 'Source', cardSupportLabel: '', cardQualityFlags: [], cardWarning: '',
      hasBindingState: false, supportText: '',
    })
    expect(popover.contentCard.evidencePreview).toBe(literal)
    expect(popover.contentCard.isEvidenceExcerpt).toBe(false)
  }
  expect(enriched.citationCount).toBe(28)
  expect(enriched.title).toBe('Depth mapping')
})

test('metadata enrichment cannot replace an occurrence-owned verified quote or reader target', () => {
  const literal = 'We can therefore recover an estimate of the clean image by doubling our network’s output and subtracting its input.'
  const original = normalizeCiteDetail({
    anchor: 'third-occurrence', num: 1, source_path: 'paper.en.md', source_name: 'paper.pdf',
    citation_route: 'system_a', evidence_source: 'verified_source_excerpt',
    evidence_quote: literal, card_evidence: literal, reader_evidence_quote: literal,
    block_id: 'method-44', anchor_id: 'p-27', heading_path: 'Paper / Method', page_start: 3, page_end: 3,
    answer_claim: 'The correction forms the clean-image estimate.', card_display_contract_version: 2,
  })!
  for (const patch of [
    { card_evidence: literal + ' An additional paragraph belongs to another occurrence.', evidence_quote: 'A changed excerpt.',
      source_path: 'other.en.md', block_id: 'wrong', anchor_id: 'wrong', page_start: 8, page_end: 8 },
    { cardEvidence: literal + ' An additional paragraph belongs to another occurrence.', evidenceQuote: 'A changed excerpt.',
      sourcePath: 'other.en.md', blockId: 'wrong', anchorId: 'wrong', pageStart: 8, pageEnd: 8 },
  ]) {
    const enriched = mergeCiteMeta(original, { ...patch, title: 'Verified paper title', citation_count: 239 })
    expect(enriched.evidenceQuote).toBe(literal)
    expect(enriched.cardEvidence).toBe(literal)
    expect(enriched.readerEvidenceQuote).toBe(literal)
    expect([enriched.sourcePath, enriched.blockId, enriched.anchorId, enriched.headingPath, enriched.pageStart, enriched.pageEnd])
      .toEqual(['paper.en.md', 'method-44', 'p-27', 'Paper / Method', 3, 3])
    expect(buildEvidenceCardViewModel(enriched).evidencePreview).toBe(literal)
    expect(enriched.title).toBe('Verified paper title')
    expect(enriched.citationCount).toBe(239)
  }
})

test('reader source literals keep conditional bars and math delimiters', () => {
  const literal = String.raw`input-conditioned p(y | x), ||x|| and $L_2$ retain \mathcal{J}.`
  const detail = normalizeCiteDetail({
    anchor: 'source-math', source_path: 'paper.en.md',
    evidence_quote: literal, reader_evidence_quote: literal, card_display_contract_version: 2,
  })
  expect(detail?.readerEvidenceQuote).toBe(literal)
  expect(detail?.evidenceQuote).toBe(literal)
})

test('card display preserves math and still removes table and prose separators', () => {
  const literals = [
    'input-conditioned p ( y | x ) has the same conditional expected values.',
    'The objective is ||f(x) - x||_2^2 and |x| is bounded.',
    String.raw`The loss $L_2 = \|f(x)-x\|^2$ retains $\mathcal{J}$ and $x_i^2$.`,
    String.raw`Use \(P(Y=y \mid X=x)\) and \[\mathbb{E}[x_i^2]\].`,
    'P(Y=y | X=x) and E[y | x] retain conditioning.',
    '||x||',
    String.raw`\gamma = \frac{1}{nm} \sum_{ij} |W_{ij}|. \tag{3}`,
  ]
  for (const literal of literals) {
    expect(cleanCitationDisplayText(literal)).toBe(literal)
    expect(cleanCitationDisplayText(cleanCitationDisplayText(literal))).toBe(literal)
    const detail = normalizeCiteDetail({ anchor: 'math', evidence_quote: literal, card_evidence: literal, card_display_contract_version: 2 })
    expect(detail?.evidenceQuote).toBe(literal)
    expect(detail?.cardEvidence).toBe(literal)
  }
  for (const [raw, expected] of [
    ['| Method | Score |\n| :--- | ---: |\n| A | 2 |', 'Method Score A 2'],
    ['|Method|Score|\n|---|---|\n|A|2|', 'Method Score A 2'],
    ['Method | Score', 'Method Score'],
    ['$DMD$ modulation uses $p$ frequencies.', 'DMD modulation uses p frequencies.'],
    ['Options (red | blue) are alternatives.', 'Options (red blue) are alternatives.'],
    ['| loss | formula |\n| --- | --- |\n| L2 | $||x||_2^2$ |', 'loss formula L2 $||x||_2^2$'],
    ['**Bound** p(y | x) [[CITE:ref-1:2]]', 'Bound p(y | x)'],
  ]) expect(cleanCitationDisplayText(raw)).toBe(expected)
})

function shelfItem(meta: Record<string, unknown>): CiteShelfItem {
  const detail = normalizeCiteDetail({
    anchor: 'ref-1',
    source_path: 'paper.en.md',
    source_name: 'paper.pdf',
    title: 'Fast hyperspectral single-pixel imaging',
    authors: 'Jiang X, Li Z',
    venue: 'Optics Express',
    year: '2022',
    doi: '10.1364/oe.458742',
    ...meta,
  })
  if (!detail) throw new Error('fixture detail failed to normalize')
  const item = toShelfItem(detail)
  const rawSummaryQuality = meta.summaryQuality || meta.summary_quality
  return {
    ...item,
    key: typeof meta.key === 'string' ? meta.key : item.key,
    main: typeof meta.main === 'string' ? meta.main : item.main,
    tags: Array.isArray(meta.tags)
      ? meta.tags.map(tag => String(tag || '').trim()).filter(Boolean)
      : item.tags,
    note: typeof meta.note === 'string' ? meta.note : item.note,
    summaryLine: typeof meta.summaryLine === 'string'
      ? meta.summaryLine
      : typeof meta.summary_line === 'string'
        ? meta.summary_line
        : item.summaryLine,
    summarySource: typeof meta.summarySource === 'string'
      ? meta.summarySource
      : typeof meta.summary_source === 'string'
        ? meta.summary_source
        : item.summarySource,
    summaryProvider: typeof meta.summaryProvider === 'string'
      ? meta.summaryProvider
      : typeof meta.summary_provider === 'string'
        ? meta.summary_provider
        : item.summaryProvider,
    summaryQuality: rawSummaryQuality && typeof rawSummaryQuality === 'object'
      ? rawSummaryQuality as Record<string, unknown>
      : item.summaryQuality,
  }
}

test('citation display text removes internal grounding markers', () => {
  const cleaned = cleanCitationDisplayText(
    'Claim text [[SUPPORT:DOC-1-S2]] still readable [[CITE:ref-1:12]].',
  )

  expect(cleaned).toBe('Claim text still readable.')
  expect(cleaned).not.toContain('SUPPORT:')
  expect(cleaned).not.toContain('CITE:')
})

test('explicit citation route wins over the legacy in-paper flag', () => {
  const routeOnlySystemB = normalizeCiteDetail({
    anchor: 'route-only-system-b',
    citation_route: 'system_b',
    is_inpaper: false,
    title: 'Upstream method',
  })
  const explicitSystemA = normalizeCiteDetail({
    anchor: 'explicit-system-a',
    citation_route: 'system_a',
    is_inpaper: true,
    source_name: 'Current paper.pdf',
  })

  expect(routeOnlySystemB?.isInpaper).toBe(true)
  expect(explicitSystemA?.isInpaper).toBe(false)
})

test('reference-card locale fallback rejects token language mixing', () => {
  expect(selectLocalizedRefCardText({
    cardText: '中文 This entire explanation remains in English and should not pass.',
    explicitTexts: ['原文说明该方法通过并行调制缩短采集时间。'],
    locale: 'zh',
  })).toBe('原文说明该方法通过并行调制缩短采集时间。')

  expect(selectLocalizedRefCardText({
    cardText: 'English text with 中文点缀 should remain an English card explanation.',
    explicitTexts: ['这是完整的中文说明。'],
    locale: 'en',
  })).toBe('English text with 中文点缀 should remain an English card explanation.')
})

test('citation shelf metadata ready follows export acceptance when present', () => {
  const blocked = shelfItem({
    metadata_quality: { ok: true, status: 'ready', score: 100, missing_fields: [], issues: [] },
    metadata_export_acceptance: {
      export_ready: false,
      missing_fields: ['doi'],
      issue_codes: ['missing_doi'],
    },
  })

  expect(metadataQualityReady(blocked)).toBe(false)
  expect(metadataQualityNeedsRepair(blocked)).toBe(true)

  const ready = shelfItem({
    metadata_quality: { ok: false, status: 'warning', score: 84, missing_fields: ['authors'], issues: [] },
    metadata_export_acceptance: {
      export_ready: true,
      missing_fields: [],
      issue_codes: [],
    },
  })

  expect(metadataQualityReady(ready)).toBe(true)
  expect(metadataQualityNeedsRepair(ready)).toBe(false)
})

test('citation export field rejection follows missing fields and embedded conflict codes', () => {
  const blocked = shelfItem({
    metadata_quality: {
      ok: false,
      status: 'error',
      missing_fields: ['authors', 'venue'],
      issues: [],
    },
    metadata_export_acceptance: {
      export_ready: false,
      missing_fields: [],
      issue_codes: ['library_match_doi_conflict'],
    },
  })

  expect(shelfItemMetadataFieldRejected(blocked, 'authors')).toBe(true)
  expect(shelfItemMetadataFieldRejected(blocked, 'venue')).toBe(true)
  expect(shelfItemMetadataFieldRejected(blocked, 'doi')).toBe(true)
  expect(shelfItemMetadataFieldRejected(blocked, 'title')).toBe(false)
})

test('citation export revalidates DOI metadata inferred outside the raw upstream reference', () => {
  const inferredDoi = shelfItem({
    citation_route: 'system_b',
    is_inpaper: true,
    raw: 'A Researcher. A traceable upstream reference. Journal of Tests 4, 10-12 (2025).',
    doi: '10.1000/inferred-doi',
    metadata_quality: { ok: true, status: 'ready', score: 100, missing_fields: [], issues: [] },
    metadata_export_acceptance: { export_ready: true, missing_fields: [], issue_codes: [] },
  })
  const explicitDoi = shelfItem({
    citation_route: 'system_b',
    is_inpaper: true,
    raw: 'A Researcher. A traceable upstream reference. doi:10.1000/explicit-doi',
    doi: '10.1000/explicit-doi',
    metadata_quality: { ok: true, status: 'ready', score: 100, missing_fields: [], issues: [] },
    metadata_export_acceptance: { export_ready: true, missing_fields: [], issue_codes: [] },
  })

  expect(shelfItemNeedsExportMetadataPass(inferredDoi)).toBe(true)
  expect(shelfItemNeedsExportMetadataPass(explicitDoi)).toBe(false)
})

test('trusted metadata repair replaces a related-work identity and clears its DOI metrics', () => {
  const rawReference = (
    'Macias-Garza, F., Bovik, A. C., Diller, K. R., Aggarwal, S. J. & Aggarwal, J. K. '
    + 'The missing cone problem and low-pass distortion in optical serial sectioning microscopy. '
    + 'IEEE Trans. Acoust., Speech, Signal Process. 2, 890-893 (1988).'
  )
  const base = shelfItem({
    citation_route: 'system_b',
    is_inpaper: true,
    raw: rawReference,
    title: 'Missing Cone Of Frequencies And Low-Pass Distortion In Three-Dimensional Microscopic Images',
    authors: 'Macias-Garza, F.',
    venue: 'Optical Engineering',
    year: '1988',
    doi: '10.1117/12.7976703',
    doi_url: 'https://doi.org/10.1117/12.7976703',
    citation_count: 7,
    journal_if: '1.1',
    journal_quartile: 'Q4',
    summary_line: 'Summary attached to the related journal work.',
    summary_source: 'crossref',
    metadata_quality: { ok: true, status: 'ready', missing_fields: [], issues: [] },
    metadata_export_acceptance: { export_ready: true, missing_fields: [], issue_codes: [] },
    metadata_repair_status: 'ready',
    tags: ['keep-me'],
    note: 'reader note',
  })

  const repaired = strictRepairMerge(base, {
    title: 'The missing cone problem and low-pass distortion in optical serial sectioning microscopy',
    authors: 'Macias-Garza, F.; Bovik, A. C.; Diller, K. R.; Aggarwal, S. J.; Aggarwal, J. K.',
    venue: 'IEEE Trans. Acoust., Speech, Signal Process.',
    year: '1988',
    metadata_quality: { ok: false, status: 'warning', missing_fields: ['doi'], issues: [] },
    metadata_export_acceptance: { export_ready: true, missing_fields: ['doi'], issue_codes: ['missing_doi'] },
    metadata_repair_status: 'partial',
    raw_reference_rejected_doi: '10.1117/12.7976703',
    raw_reference_rejected_dois: ['10.1117/12.7976703'],
    metadata_changed_fields: [
      'title',
      'authors',
      'venue',
      'doi',
      'doi_url',
      'citation_count',
      'journal_if',
      'journal_quartile',
      'summary_line',
    ],
  })

  expect(repaired?.title).toBe('The missing cone problem and low-pass distortion in optical serial sectioning microscopy')
  expect(repaired?.authors).toContain('Aggarwal, J. K.')
  expect(repaired?.venue).toBe('IEEE Trans. Acoust., Speech, Signal Process.')
  expect(repaired?.doi).toBe('')
  expect(repaired?.doiUrl).toBe('')
  expect(repaired?.rawReferenceRejectedDoi).toBe('10.1117/12.7976703')
  expect(repaired?.rawReferenceRejectedDois).toEqual(['10.1117/12.7976703'])
  expect(repaired?.citationCount).toBe(0)
  expect(repaired?.journalIf).toBe('')
  expect(repaired?.journalQuartile).toBe('')
  expect(repaired?.summaryLine).toBe('')
  expect(repaired?.tags).toEqual(['keep-me'])
  expect(repaired?.note).toBe('reader note')

  const afterLiveRefresh = mergeShelfItemWithLive(repaired as CiteShelfItem, base)
  expect(afterLiveRefresh.doi).toBe('')
  expect(afterLiveRefresh.doiUrl).toBe('')
  expect(afterLiveRefresh.citationCount).toBe(0)
  expect(afterLiveRefresh.journalIf).toBe('')
  expect(afterLiveRefresh.journalQuartile).toBe('')
  expect(afterLiveRefresh.summaryLine).toBe('')
  expect(shelfItemMetadataFieldRejected(afterLiveRefresh, 'doi')).toBe(true)
})

test('citation exports omit unknown bibliographic fields instead of fabricating placeholders', () => {
  const detail = normalizeCiteDetail({
    anchor: 'system-a-doi',
    citation_route: 'system_a',
    is_inpaper: false,
    source_path: 'db/NatPhoton-2025-Structured detection/Structured detection.en.md',
    source_name: 'NatPhoton-2025-Structured detection.pdf',
    title: 'Structured detection for simultaneous super-resolution',
    authors: '',
    venue: '',
    year: '',
    doi: '10.1038/example.structured',
  })
  if (!detail) throw new Error('minimal DOI fixture failed to normalize')

  const formats = citationFormats(detail)

  expect(formats.bibtex).toContain('@misc{ref_nd_')
  expect(formats.bibtex).toContain('title={Structured detection for simultaneous super-resolution}')
  expect(formats.bibtex).toContain('doi={10.1038/example.structured}')
  expect(formats.bibtex).toContain('file={NatPhoton-2025-Structured detection.pdf}')
  expect(formats.ris).toContain('TY  - GEN')
  expect(formats.ris).toContain('DO  - 10.1038/example.structured')
  for (const text of Object.values(formats)) {
    expect(text).not.toContain('[Unknown Authors]')
    expect(text).not.toContain('Unknown Venue')
    expect(text).not.toContain('20xx')
  }
  expect(formats.bibtex).not.toContain('author={')
  expect(formats.bibtex).not.toContain('journal={')
  expect(formats.bibtex).not.toContain('year={')
  expect(formats.ris).not.toContain('AU  -')
  expect(formats.ris).not.toContain('JO  -')
  expect(formats.ris).not.toContain('PY  -')
})

test('citation shelf live merge prefers export-ready metadata over quality-only metadata', () => {
  const current = shelfItem({
    metadata_quality: { ok: true, status: 'ready', score: 100, missing_fields: [], issues: [] },
    metadata_export_acceptance: {
      export_ready: false,
      missing_fields: ['doi'],
      issue_codes: ['missing_doi'],
    },
  })
  const live = shelfItem({
    doi: '10.1364/oe.458742',
    metadata_quality: { ok: true, status: 'ready', score: 100, missing_fields: [], issues: [] },
    metadata_export_acceptance: {
      export_ready: true,
      missing_fields: [],
      issue_codes: [],
    },
  })

  const merged = mergeShelfItemWithLive(current, live)

  expect(metadataQualityReady(merged)).toBe(true)
  expect(merged.metadataExportAcceptance?.export_ready).toBe(true)
})

test('citation shelf dedupe merges richer duplicate metadata instead of dropping it', () => {
  const local = shelfItem({
    key: 'local-weak-ref',
    main: 'Untitled',
    title: 'Untitled',
    doi: 'https://doi.org/10.1364/OE.458742',
    authors: '',
    venue: '',
    year: '',
    tags: ['kept-tag'],
    note: 'Keep my note.',
    metadata_quality: { status: 'pending', missing_fields: ['authors', 'venue', 'year'] },
  })
  const backend = shelfItem({
    key: 'backend-rich-ref',
    main: 'Fast hyperspectral single-pixel imaging',
    title: 'Fast hyperspectral single-pixel imaging',
    doi: '10.1364/oe.458742',
    authors: 'Jiang X, Li Z',
    venue: 'Optics Express',
    year: '2022',
    summaryLine: 'A compact article summary from the repaired bibliography metadata.',
    summarySource: 'abstract',
    metadata_quality: { ok: true, status: 'ready', missing_fields: [] },
    metadata_export_acceptance: { export_ready: true, missing_fields: [] },
  })

  const deduped = dedupeShelfItems([local, backend])

  expect(deduped).toHaveLength(1)
  expect(deduped[0].key).toBe('local-weak-ref')
  expect(deduped[0].title).toBe('Fast hyperspectral single-pixel imaging')
  expect(deduped[0].authors).toBe('Jiang X, Li Z')
  expect(deduped[0].venue).toBe('Optics Express')
  expect(deduped[0].year).toBe('2022')
  expect(deduped[0].summaryLine).toContain('compact article summary')
  expect(deduped[0].tags).toEqual(['kept-tag'])
  expect(deduped[0].note).toBe('Keep my note.')
  expect(metadataQualityReady(deduped[0])).toBe(true)
})

test('citation shelf dedupe still refreshes duplicates after the visible max', () => {
  const fullShelf = Array.from({ length: SHELF_MAX_ITEMS }, (_, idx) => shelfItem({
    anchor: `ref-${idx}`,
    source_name: `fixture-${idx}.pdf`,
    doi: `10.1000/${idx}`,
    title: `Untitled ${idx}`,
    authors: '',
    venue: '',
    year: '',
    metadata_quality: { status: 'pending', missing_fields: ['authors', 'venue', 'year'] },
  }))
  const richDuplicateAfterLimit = shelfItem({
    anchor: 'ref-rich-after-limit',
    source_name: 'fixture-0.pdf',
    doi: 'https://doi.org/10.1000/0',
    title: 'Complete metadata for the first paper',
    authors: 'A Researcher',
    venue: 'Journal of Test Fixtures',
    year: '2024',
    metadata_quality: { ok: true, status: 'ready', missing_fields: [] },
    metadata_export_acceptance: { export_ready: true, missing_fields: [] },
  })

  const deduped = dedupeShelfItems([...fullShelf, richDuplicateAfterLimit])

  expect(deduped).toHaveLength(SHELF_MAX_ITEMS)
  expect(deduped[0].title).toBe('Complete metadata for the first paper')
  expect(deduped[0].authors).toBe('A Researcher')
  expect(deduped[0].venue).toBe('Journal of Test Fixtures')
  expect(metadataQualityReady(deduped[0])).toBe(true)
})

test('citation shelf live merge upgrades context-only summary as a full article summary bundle', () => {
  const current = shelfItem({
    summaryLine: 'This citation is relevant to the surrounding answer context.',
    summarySource: 'citation_context',
    summaryQuality: { ok: true, status: 'grounded', source: 'citation_context' },
  })
  const live = shelfItem({
    summaryLine: 'The article proposes a fast single-pixel hyperspectral imaging method with compressed measurements.',
    summarySource: 'abstract',
    summaryProvider: 'crossref',
    summaryQuality: { ok: true, status: 'grounded', source: 'abstract' },
  })

  const merged = mergeShelfItemWithLive(current, live)

  expect(merged.summaryLine).toContain('fast single-pixel hyperspectral imaging')
  expect(merged.summarySource).toBe('abstract')
  expect(merged.summaryProvider).toBe('crossref')
  expect(merged.summaryQuality?.source).toBe('abstract')
  expect(shelfItemHasDisplayableArticleSummary(merged)).toBe(true)
})

test('legacy System B article summary remains displayable when its text aligns with the upstream title', () => {
  const detail = normalizeCiteDetail({
    anchor: 'legacy-cassi-r1',
    is_inpaper: true,
    citation_route: 'system_b',
    shelf_item_kind: 'reference',
    title: 'Single-shot compressive spectral imaging with a dual-disperser architecture',
    doi: '10.1364/OE.15.014013',
    raw: '[1] Gehm M, Brady D. Single-shot compressive spectral imaging with a dual-disperser architecture. Optics Express, 2007.',
    summary_line: 'This paper introduces a dual-disperser architecture for single-shot compressive spectral imaging.',
    summary_source: 'abstract',
  })
  if (!detail) throw new Error('legacy System B fixture failed to normalize')

  const item = toShelfItem(detail)

  expect(item.summaryLine).toContain('dual-disperser architecture')
  expect(shelfItemHasDisplayableArticleSummary(item)).toBe(true)
})

test('historical System B hydration and async summary patch reject a SCINeRF summary bound to Boyd ADMM', () => {
  const historical = restoreShelfItems([{
    key: 'historical-boyd-r4',
    anchor: 'historical-boyd-r4',
    isInpaper: true,
    citationRoute: 'system_b',
    shelfItemKind: 'reference',
    main: 'Distributed optimization and statistical learning via the alternating direction method of multipliers',
    title: 'Distributed optimization and statistical learning via the alternating direction method of multipliers',
    doi: '10.1561/2200000016',
    raw: '[4] Boyd et al. Distributed optimization and statistical learning via the alternating direction method of multipliers.',
    summaryLine: 'SCINeRF reconstructs a neural radiance field from one snapshot compressive image.',
    summarySource: 'abstract',
  }])

  expect(historical).toHaveLength(1)
  expect(historical[0].summaryLine).toBe('')
  expect(shelfItemHasDisplayableArticleSummary(historical[0])).toBe(false)

  const mismatchedPatch = articleSummaryPatchFromMeta(historical[0], {
    summary_line: 'SCINeRF reconstructs a neural radiance field from one snapshot compressive image.',
    summary_source: 'abstract',
    summary_provider: 'crossref',
    external_title: 'SCINeRF: Neural Radiance Fields from a Snapshot Compressive Image',
    external_doi: '10.1109/cvpr52733.2024.01469',
    summary_quality: { ok: true, status: 'grounded', score: 96 },
  })

  expect(mismatchedPatch).toEqual({})
})

test('embedded System B summary rejects similar text when the external DOI identifies another article', () => {
  const detail = normalizeCiteDetail({
    anchor: 'legacy-cassi-external-conflict',
    is_inpaper: true,
    citation_route: 'system_b',
    shelf_item_kind: 'reference',
    title: 'Single-shot compressive spectral imaging with a dual-disperser architecture',
    doi: '10.1364/OE.15.014013',
    raw: '[1] Gehm M, Brady D. Single-shot compressive spectral imaging with a dual-disperser architecture.',
    summary_line: 'This paper introduces a dual-disperser architecture for single-shot compressive spectral imaging.',
    summary_source: 'abstract',
    external_title: 'Single-shot compressive spectral imaging with a dual-disperser architecture: an erratum',
    external_doi: '10.1364/OE.99.999999',
  })
  if (!detail) throw new Error('external identity conflict fixture failed to normalize')

  const item = toShelfItem(detail)

  expect(item.summaryLine).toBe('')
  expect(shelfItemHasDisplayableArticleSummary(item)).toBe(false)
})

test('historical System B shelf item opens matched library full text without losing discovery source', () => {
  const item = shelfItem({
    num: 17,
    source_path: 'db/NatPhoton-2019-Principles.en.md',
    source_name: 'NatPhoton-2019-Principles.en.md',
    is_inpaper: true,
    citation_route: 'system_b',
    shelf_item_kind: 'reference',
    raw: 'Zhang Y et al. 3D single-pixel video. J. Opt. 2016.',
    citation_context: 'The NatPhoton paper cites this work for 3D photometric stereo [17].',
    library_match_status: 'in_library',
    library_match_confidence: 0.99,
    library_match_reason: 'doi_exact',
    library_match_path: 'F:\\papers\\Journal of Optics-2016-3D single-pixel video.pdf',
    library_match_title: '3D single-pixel video',
  })

  const fullText = shelfLibraryFullTextDetail(item)
  const discovery = shelfDiscoverySourceDetail(item)

  expect(shelfItemHasUsableLibraryFullText(item)).toBe(true)
  expect(fullText).not.toBeNull()
  expect(fullText?.sourcePath).toBe('F:\\papers\\Journal of Optics-2016-3D single-pixel video.pdf')
  expect(fullText?.sourceName).toBe('Journal of Optics-2016-3D single-pixel video.pdf')
  expect(fullText?.num).toBe(0)
  expect(fullText?.isInpaper).toBe(false)
  expect(fullText?.citationRoute).toBe('system_a')
  expect(fullText?.headingPath).toBe('')
  expect(fullText?.raw).toBe('')
  expect(item.sourcePath).toBe('db/NatPhoton-2019-Principles.en.md')
  expect(item.num).toBe(17)
  expect(item.citationRoute).toBe('system_b')
  expect(discovery?.sourcePath).toBe('db/NatPhoton-2019-Principles.en.md')
  expect(discovery?.summaryLine).toBe('')
  expect(discovery?.evidenceQuote).toContain('photometric stereo [17]')
})

test('ready historical reference retries metadata hydration until library match is checked', () => {
  const unchecked = shelfItem({
    is_inpaper: true,
    shelf_item_kind: 'reference',
    bibliometrics_checked: true,
    metadata_quality: { ok: true, status: 'ready', score: 100, issues: [] },
    library_match_status: '',
  })
  const checkedMissing = shelfItem({
    ...unchecked,
    library_match_status: 'not_in_library',
  })

  expect(shelfItemNeedsPersistedMetadataHydrate(unchecked)).toBe(true)
  expect(shelfItemNeedsPersistedMetadataHydrate(checkedMissing)).toBe(false)
})

test('persisted System A item retries hydration when its quality contract rejects the stored DOI', () => {
  const staleDoi = shelfItem({
    is_inpaper: false,
    citation_route: 'system_a',
    source_path: 'F:\\papers\\Informer.en.md',
    doi: '10.18653/v1/d15-1166',
    bibliometrics_checked: true,
    metadata_quality: {
      ok: false,
      status: 'error',
      missing_fields: ['authors', 'doi', 'venue', 'year'],
      issues: [{ code: 'missing_doi', field: 'doi', severity: 'warning' }],
    },
    metadata_export_acceptance: {
      export_ready: true,
      field_ready: { doi: true },
      doi: '10.18653/v1/d15-1166',
    },
  })

  expect(shelfItemNeedsPersistedMetadataHydrate(staleDoi)).toBe(true)
})

test('partially repaired System A item retries source-bound hydration after a racing generic repair', () => {
  const partial = shelfItem({
    is_inpaper: false,
    citation_route: 'system_a',
    source_path: 'F:\\papers\\Informer.en.md',
    doi: '10.18653/v1/d15-1166',
    bibliometrics_checked: true,
    metadata_repair_status: 'partial',
    metadata_quality: { ok: false, status: 'error', missing_fields: ['venue', 'year'] },
    metadata_export_acceptance: { export_ready: true, missing_fields: ['venue', 'year'] },
  })

  expect(shelfItemNeedsPersistedMetadataHydrate(partial)).toBe(true)
})

test('citation shelf source-open quality uses normalized source identity', () => {
  const item = shelfItem({
    source_path: 'DB\\\\Fixture//Paper.en.md/',
    source_name: 'paper.pdf',
  })
  const locateResult: ReaderLocateResult = {
    locateRequestId: 12,
    sourcePath: 'db/fixture/paper.en.md',
    sourceName: 'paper.pdf',
    status: 'exact',
    precision: 'phrase',
    ok: true,
    repairable: false,
    strictLocate: true,
    hint: 'phrase matched',
    reason: 'phrase matched',
  }
  const labels = {
    shelf_source_open_missing: 'Missing source',
    shelf_source_open_repaired_reopen: 'Repaired, verify again',
    shelf_source_open_failed: 'Auto-repairing',
    shelf_source_open_verified: 'Exact hit',
    shelf_source_open_verified_block: 'Block hit',
    shelf_source_open_fuzzy: 'Broad locate',
    shelf_source_open_section_verified: 'Section located',
    shelf_source_open_file_verified: 'Source opened',
    shelf_source_open_repair: 'Repair source',
    shelf_source_open_exact: 'Exact locate',
    shelf_source_open_page: 'Page locate',
    shelf_source_open_section: 'Section locate',
    shelf_source_open_file: 'Open source only',
  }

  const view = sourceOpenQualityView(item, null, labels, locateResult)

  expect(view.status).toBe('verified')
  expect(view.precision).toBe('phrase')
  expect(view.reason).toContain('phrase matched')
})

test('citation shelf persists an automatically recovered reader locator', () => {
  const item = shelfItem({
    key: 'shelf-recovered-locator',
    source_path: 'F:\\papers\\discovery.en.md',
    library_match_status: 'in_library',
    library_match_path: 'DB\\Fixture\\Paper.en.md',
    heading_path: 'Old heading',
    block_id: 'stale-block',
    anchor_id: 'stale-anchor',
    anchor_kind: 'paragraph',
  })
  const recovered = mergeShelfItemReaderLocateResult(item, {
    locateRequestId: 15,
    locateFeedbackKey: item.key,
    sourcePath: 'db/fixture/paper.en.md',
    status: 'fuzzy',
    precision: 'fuzzy',
    ok: true,
    repairable: false,
    strictLocate: false,
    hint: 'recovered',
    reason: 'recovered',
    blockId: 'p-method-1',
    anchorId: 'a-p-method-1',
    anchorKind: 'paragraph',
    headingPath: 'Fixture Paper / Method',
  })

  expect(recovered.blockId).toBe('p-method-1')
  expect(recovered.anchorId).toBe('a-p-method-1')
  expect(recovered.headingPath).toBe('Fixture Paper / Method')
  expect(mergeShelfItemReaderLocateResult(recovered, {
    locateRequestId: 16,
    locateFeedbackKey: item.key,
    sourcePath: 'db/fixture/paper.en.md',
    status: 'source_only',
    precision: 'source_only',
    ok: true,
    repairable: false,
    strictLocate: false,
    hint: 'source opened',
    reason: 'source opened',
  })).toMatchObject({ blockId: '', anchorId: '', anchorKind: '', headingPath: '' })
  expect(mergeShelfItemReaderLocateResult(item, {
    locateRequestId: 17,
    locateFeedbackKey: item.key,
    sourcePath: 'db/other/paper.en.md',
    status: 'exact',
    precision: 'exact_anchor',
    ok: true,
    repairable: false,
    strictLocate: true,
    hint: 'wrong source',
    reason: 'wrong source',
    blockId: 'other-block',
  })).toBe(item)
})

test('citation shelf source quality lookup tolerates normalized source paths', () => {
  const item = shelfItem({
    source_path: 'file:///F:/Research%20Papers/Fixture/Paper.en.md?download=1#reader',
    source_name: 'paper.pdf',
  })
  const qualityByPath = {
    'F:\\Research Papers\\Fixture\\Paper.en.md': {
      source_path: 'F:\\Research Papers\\Fixture\\Paper.en.md',
      conversion_quality: {
        status: 'warning',
        has_review_issue: true,
        issues: [{ label: 'table split', code: 'table_split' }],
      },
    },
  } as unknown as Parameters<typeof sourceQualityForItem>[1]

  expect(sourceQualityForItem(item, qualityByPath)?.status).toBe('warning')
})

test('refs panel dedupes and filters source-path URL variants as one document', () => {
  const entry = {
    hits: [
      {
        score: 2,
        text: 'weaker duplicate',
        meta: { source_path: 'F:\\Research Papers\\Fixture\\A#B.en.md' },
        ui_meta: { source_path: 'F:\\Research Papers\\Fixture\\A#B.en.md', display_name: 'A#B.pdf' },
      },
      {
        score: 9,
        text: 'richer duplicate',
        meta: { source_path: 'file:///F:/Research%20Papers/Fixture/A%23B.en.md?download=1#reader' },
        ui_meta: { source_path: 'file:///F:/Research%20Papers/Fixture/A%23B.en.md?download=1#reader' },
      },
      {
        score: 7,
        text: 'active guide source',
        meta: { source_path: 'file:///F:/Research%20Papers/Fixture/Guide.en.md#reader' },
        ui_meta: { source_path: 'file:///F:/Research%20Papers/Fixture/Guide.en.md#reader' },
      },
    ],
  }

  const prepared = prepareRefsPanelHits(entry, {
    activeSourcePath: 'F:\\Research Papers\\Fixture\\Guide.en.md',
  })

  expect(prepared.hits).toHaveLength(1)
  expect(prepared.hits[0].text).toBe('richer duplicate')
  expect(prepared.suppressedHitCount).toBe(0)
  expect(prepared.hiddenActiveSourceCount).toBe(1)
})

test('refs panel keeps same-basename papers from different directories distinct', () => {
  const entry = {
    hits: [
      {
        score: 9,
        text: 'collection A evidence',
        meta: { source_path: 'F:/library/collection-a/paper.en.md' },
        ui_meta: { source_path: 'F:/library/collection-a/paper.en.md', display_name: 'paper.pdf' },
      },
      {
        score: 8,
        text: 'collection B evidence',
        meta: { source_path: 'F:/library/collection-b/paper.en.md' },
        ui_meta: { source_path: 'F:/library/collection-b/paper.en.md', display_name: 'paper.pdf' },
      },
    ],
  }

  const prepared = prepareRefsPanelHits(entry, {
    activeSourcePath: 'F:/library/collection-c/paper.en.md',
  })

  expect(prepared.hits).toHaveLength(2)
  expect(prepared.hits.map((hit) => hit.text)).toEqual([
    'collection A evidence',
    'collection B evidence',
  ])
  expect(prepared.hiddenActiveSourceCount).toBe(0)
})

test('refs panel filters the markdown converted from the active bound PDF', () => {
  const entry = {
    hits: [
      {
        score: 9,
        text: 'current paper markdown evidence',
        meta: { source_path: 'F:/library/db/Paper/Paper.en.md' },
        ui_meta: { source_path: 'F:/library/db/Paper/Paper.en.md', display_name: 'Paper.pdf' },
      },
      {
        score: 8,
        text: 'another paper',
        meta: { source_path: 'F:/library/db/Other/Other.en.md' },
        ui_meta: { source_path: 'F:/library/db/Other/Other.en.md', display_name: 'Other.pdf' },
      },
    ],
  }

  const prepared = prepareRefsPanelHits(entry, {
    activeSourcePath: 'F:/library/pdfs/Paper.pdf',
    activeSourceName: 'Paper.pdf',
  })

  expect(prepared.hits.map((hit) => hit.text)).toEqual(['another paper'])
  expect(prepared.hiddenActiveSourceCount).toBe(1)
})

test('refs panel keeps cross-format namesakes from different collections distinct', () => {
  const entry = {
    hits: [
      {
        score: 9,
        text: 'collection A markdown evidence',
        meta: { source_path: 'F:/library/collection-a/Paper.en.md' },
        ui_meta: { source_path: 'F:/library/collection-a/Paper.en.md', display_name: 'Paper.pdf' },
      },
    ],
  }

  const prepared = prepareRefsPanelHits(entry, {
    activeSourcePath: 'F:/library/collection-b/Paper.pdf',
    activeSourceName: 'Paper.pdf',
  })

  expect(prepared.hits.map((hit) => hit.text)).toEqual(['collection A markdown evidence'])
  expect(prepared.hiddenActiveSourceCount).toBe(0)
})
