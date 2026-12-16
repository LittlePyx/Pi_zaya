// Called only by audit_default_local_turns.py with a temporary loopback server.
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { win32 as paths } from 'node:path'

const require = createRequire(new URL('../../web/package.json', import.meta.url))
const { chromium, expect } = require('@playwright/test')
const { port, conv, table, other, grouped, parameter, measurement } = JSON.parse(readFileSync(0, 'utf8'))
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Invalid test port')
const base = `http://127.0.0.1:${port}`
const url = `${base}/?conversation=${encodeURIComponent(conv)}`
const browser = await chromium.launch({ headless: true, args: ['--disable-background-networking'] })
let step = 'start browser context'
const navigation = { messages: [], errors: [], initialChips: 0, messageRequests: 0,
  scripts: 0, scriptResponses: 0, failed: {}, badStatus: {} }
const requestKind = request => new URL(request.url()).pathname.endsWith('/messages_page')
  ? 'messages' : request.resourceType()
let pdfCheck
let context
try {
  context = await browser.newContext({ viewport: { width: 1440, height: 940 }, serviceWorkers: 'block' })
  const page = await context.newPage()
  // Report counts and durations only. A failure before the app requests the
  // message page needs a different diagnosis from failed citation rendering.
  page.on('request', request => {
    if (request.resourceType() === 'script') navigation.scripts++
    if (requestKind(request) === 'messages') navigation.messageRequests++
  })
  page.on('requestfailed', request => {
    const kind = requestKind(request)
    navigation.failed[kind] = (navigation.failed[kind] || 0) + 1
  })
  page.on('response', response => {
    const path = new URL(response.url()).pathname
    if (response.request().resourceType() === 'script') navigation.scriptResponses++
    if (response.status() >= 400) {
      const key = requestKind(response.request()) + '-' + response.status()
      navigation.badStatus[key] = (navigation.badStatus[key] || 0) + 1
    }
    if (path.endsWith('/messages_page')) {
      navigation.messages.push({ expected: path.includes(`/${encodeURIComponent(conv)}/`), status: response.status() })
    }
  })
  page.on('pageerror', error => navigation.errors.push(error.name))
  page.setDefaultTimeout(15000)
  await page.route('**/*', route => new URL(route.request().url()).origin === base ? route.continue() : route.abort())
  step = 'read saved message page'
  const response = await page.request.get(`${base}/api/conversations/${encodeURIComponent(conv)}/messages_page`, { maxRedirects: 0 })
  expect(response.status()).toBe(200)
  const reply = (await response.json()).messages.at(-1)
  const cards = reply.meta.paper_guide_contracts.render_packet.cite_details
  expect(cards.length).toBe(grouped || parameter || measurement ? 1 : 4)
  const pair = reply.meta.local_evidence_tables?.[0]
  if (grouped) {
    expect(reply.meta.local_evidence_tables).toHaveLength(1)
    expect(pair.anchor === cards[0].anchor && !pair.check_columns && !pair.prose_anchor).toBe(true)
  }
  if (parameter) {
    expect(reply.meta.local_evidence_tables).toHaveLength(1)
    expect(pair.anchor === cards[0].anchor && pair.check_columns && !pair.prose_anchor).toBe(true)
    expect(pair.parameter_row).toBe(true)
    expect(pair.headers).toEqual(['Parameter', ''])
  }
  const extra = reply.meta.local_evidence_other_pages || []
  const targets = other ? extra.map(({ slot, page, source_anchor }) => {
    const original = reply.meta.answer_quality.citation_plan.slots[slot - 1]
    const owner = cards.find(c => c.anchor === source_anchor)
    expect(original.source_path === owner.source_path).toBe(true)
    expect(original.page_start === page && original.page_end === page).toBe(true)
    expect(cards.some(c => c.answer_hit_num === slot)).toBe(false)
    expect(cards.some(c => c.source_path === owner.source_path && c.page_start === page)).toBe(false)
    return { ...original, answer_hit_num: slot, reader_evidence_quote: original.evidence_quote.trim() }
  }) : table ? [pair.anchor, pair.prose_anchor].map(anchor => cards.find(c => c.anchor === anchor)) : cards
  const check = expect.configure({ timeout: 15000 })
  const chips = page.locator('a.kb-cite-chip[href^="#kb-cite-local-"]')
  step = 'open conversation link'
  const started = performance.now()
  await page.goto(url)
  navigation.loadMs = Math.round(performance.now() - started)
  step = 'render saved citations'
  try {
    await check(chips).toHaveCount(cards.length)
    navigation.citationsMs = Math.round(performance.now() - started)
  } catch (error) {
    navigation.elapsedMs = Math.round(performance.now() - started)
    navigation.initialChips = await chips.count()
    navigation.onTarget = new URL(page.url()).searchParams.get('conversation') === conv
    throw error
  }
  const rows = reply.meta.local_evidence_review || []
  const review = page.getByTestId('local-evidence-review')
  let reviewed = 0
  if (rows.length) {
    step = 'check subquestions against the saved occurrences'
    await review.locator('summary').press('Enter')
    const items = review.locator('li')
    await check(items).toHaveCount(rows.length)
    for (const [i, row] of rows.entries()) {
      const item = items.nth(i)
      await check(item).toContainText(row.question)
      await check(item).toHaveAttribute('data-review-status', row.status)
      const links = item.getByRole('button')
      await check(links).toHaveCount(row.anchors.length)
      for (const [j, anchor] of row.anchors.entries()) {
        const target = cards.find(d => d.anchor === anchor)
        expect(Boolean(target)).toBe(true)
        await check(links.nth(j)).toHaveAttribute('data-review-anchor', anchor)
        if (reviewed) continue
        await links.nth(j).press('Enter')
        const popover = page.getByTestId('citation-popover')
        await check(popover).toBeVisible()
        expect(await popover.locator('.kb-cite-pop-quote blockquote').textContent() === target.evidence_quote).toBe(true)
        await page.keyboard.press('Escape')
        reviewed++
      }
    }
  } else {
    await check(review).toHaveCount(0)
  }
  step = 'reload conversation'
  if (other) {
    await check(review.locator('button[data-review-slot]')).toHaveCount(extra.length)
    for (const item of extra) {
      await check(review.locator(`button[data-review-slot="${item.slot}"]`)).toHaveAttribute('data-review-page', String(item.page))
    }
  }
  await page.reload()
  const pages = []
  for (const [i, card] of targets.entries()) {
    pdfCheck = undefined
    step = `card ${i + 1} - reopen message`
    if (i) await page.goto(url)
    await check(chips).toHaveCount(cards.length)
    if (parameter) {
      step = 'verify the blank value heading, scripts, signs and error positions'
      const grid = page.getByTestId('local-evidence-tables').locator('[data-parameter="true"] table')
      await check(grid).toBeVisible()
      expect(await grid.locator('caption').textContent() === pair.caption).toBe(true)
      expect(await grid.locator('thead th').allTextContents()).toEqual(pair.headers)
      const cells = grid.locator('tbody tr > :is(th, td)')
      await check(cells).toHaveCount(2)
      for (const [j, value] of pair.values.entries()) {
        const cell = cells.nth(j)
        await check(cell).toBeVisible()
        const matches = await cell.evaluate((el, literal) => {
          const math = el.querySelector('[role="math"]')
          if (!literal.includes('$')) return !math && el.textContent === literal
          if (math?.title !== literal || math.getAttribute('aria-label') !== literal) return false
          const errors = el.querySelector('.kb-local-errors')
          const scripts = [...el.querySelectorAll('sup, sub')]
          if (!scripts.length || scripts.some(s => !s.getClientRects().length)) return false
          if (literal.includes('^{')) {
            const hi = errors?.querySelector('sup')?.getBoundingClientRect()
            const lo = errors?.querySelector('sub')?.getBoundingClientRect()
            if (!hi || !lo || hi.bottom > lo.top + 0.1 || Math.abs(hi.left - lo.left) > 0.1) return false
          } else if (errors) return false
          const expected = [...literal.matchAll(/([_^])\{([^{}]+)\}/g)]
          return el.textContent === literal.replace(/\s*\$\{\}_/g, '').replace(/[$_{}^]/g, '')
            && scripts.length === expected.length && scripts.every((s, k) =>
              s.textContent === expected[k][2] && s.tagName === (expected[k][1] === '^' ? 'SUP' : 'SUB'))
        }, value)
        expect(matches).toBe(true)
      }
    }
    if (grouped) {
      step = 'read every header and value in the saved table card'
      const focus = page.getByTestId('local-evidence-group')
      await check(focus).toBeVisible()
      expect(await focus.locator('.kb-local-group-label strong').textContent() === pair.values[0]).toBe(true)
      expect(await focus.locator('.kb-local-group-label span').textContent() === pair.column_group).toBe(true)
      expect(await focus.locator('p').textContent() === pair.caption).toBe(true)
      const metrics = pair.headers.map((header, i) => ({ header, i }))
        .filter(({ header, i }) => i && header.startsWith(pair.column_group + ' / '))
      expect(metrics.length).toBeGreaterThan(1)
      await check(focus.locator('dl > div')).toHaveCount(metrics.length)
      for (const [n, { header, i }] of metrics.entries()) {
        for (const [selector, original] of [['dt', header.split(' / ')[1]], ['dd', pair.values[i]]]) {
          const cell = focus.locator(selector).nth(n)
          await check(cell).toBeVisible()
          const matches = await cell.evaluate((el, source) => {
            const script = el.querySelector('sub, sup')
            if (!script) return el.textContent === source
            const value = source.match(/\$([a-zA-Z0-9]+|\{\})([_^])\{([^{}]+)\}\$/)
            if (!value || script.tagName !== (value[2] === '^' ? 'SUP' : 'SUB')) return false
            const literal = (value[1] === '{}' ? '' : value[1]) + value[3]
            return script.textContent === value[3] && script.getClientRects().length > 0
              && el.textContent === source.replace(value[0], literal)
          }, original)
          expect(matches).toBe(true)
        }
      }
      const grid = focus.locator('table')
      await check(grid).toHaveCount(1)
      await check(grid).toBeHidden()
      await focus.locator('details > summary').press('Enter')
      await check(grid).toBeVisible()
      expect(await grid.getAttribute('aria-label') === pair.caption).toBe(true)
      for (const [section, values] of [['thead', pair.headers], ['tbody', pair.values]]) {
        const cells = grid.locator(section + ' tr > :is(th, td)')
        await check(cells).toHaveCount(values.length)
        for (const [j, value] of values.entries()) {
          await cells.nth(j).scrollIntoViewIfNeeded()
          await check(cells.nth(j)).toBeVisible()
          expect(await cells.nth(j).textContent() === value).toBe(true)
        }
      }
    }
    step = `card ${i + 1} - literal`
    const started = performance.now()
    if (other) {
      if (!await review.evaluate(el => el.open)) await review.locator('summary').press('Enter')
      const row = review.locator(`button[data-review-slot="${card.answer_hit_num}"]`)
      await check(row).toBeVisible()
      await row.press('Enter')
      await check(page.getByTestId('citation-popover')).toBeHidden()
    } else {
      const chip = table || grouped || parameter
        ? page.getByTestId('local-evidence-tables').locator(`button[data-review-anchor="${card.anchor}"]`)
        : page.locator(`a[href="#${card.anchor}"]`).first()
      await chip.scrollIntoViewIfNeeded()
      if (i % 2) await chip.press('Enter')
      else await chip.click()
      const popover = page.getByTestId('citation-popover')
      await check(popover).toBeVisible()
      const quote = await popover.locator('.kb-cite-pop-quote blockquote').textContent()
      expect(quote === card.evidence_quote).toBe(true)
      await popover.locator('.kb-cite-pop-action-primary').click()
    }

    step = `card ${i + 1} - load document`
    const reader = page.getByTestId('reader-content')
    // Rendering a long paper can take longer than focusing an already loaded page.
    // Record that cost separately from the checks on the selected text.
    await check(reader.locator('[data-kb-page-marker]').first()).toBeAttached({ timeout: 45000 })
    step = `card ${i + 1} - full passage and page markers`
    await check(reader.locator('.kb-reader-focus')).toHaveCount(1)
    const focusMs = Math.round(performance.now() - started)
    const marks = reader.locator('mark.kb-reader-inline-hit')
    const binding = reply.meta.local_evidence_tables?.find(t => t.anchor === card.anchor)
    if ((table || grouped || parameter) && !i) expect(binding === pair).toBe(true)
    await check.poll(() => marks.evaluateAll((items, { text, pageNo, row }) => {
      const normalize = s => s.replace(/\s+/g, ' ').trim()
      const source = []
      for (const mark of items) {
        const copy = mark.cloneNode(true)
        const math = Array.from(mark.querySelectorAll('.katex'))
        for (const [n, node] of copy.querySelectorAll('.katex').entries()) {
          // Check the displayed formula and its original TeX. Reading the
          // combined visual and accessible text would count the math twice.
          const annotations = node.querySelectorAll('annotation[encoding="application/x-tex"]')
          const tex = annotations[0]?.textContent
          const image = math[n]?.querySelector('.katex-html')
          if (annotations.length !== 1 || !tex || !image?.getClientRects().length
            || getComputedStyle(image).visibility !== 'visible') return false
          node.replaceWith('$' + tex + '$')
        }
        if (!source.length && !row && text.startsWith('**')) {
          const label = copy.firstChild
          if (label?.nodeName === 'STRONG' && /^(Table|Figure) S?\d{1,3}[a-z]?[.:]$/.test(label.textContent)) {
            // Restore the two original emphasis delimiters, keeping the printed
            // kind, number, punctuation and every word of the caption.
            label.replaceWith('**' + label.textContent + '**')
          }
        }
        source.push(copy.textContent)
      }
      if (!items.length) return false
      if (row) {
        const lines = text.trim().split(/\r?\n/).map(line => line.trim().slice(1, -1).split('|').map(normalize))
        const header = lines.length === 3
        if ((!header && lines.length !== 1) || row.headers.length !== row.values.length) return false
        const literal = lines.at(-1)
        if (literal.length !== row.values.length || literal.some((s, i) => s !== normalize(row.values[i]))) return false
        const tr = items.at(-1).closest('tbody > tr')
        const table = tr?.closest('table')
        if (!table || tr.cells.length !== row.values.length) return false
        const cells = [...tr.cells]
        const expected = [...row.values]
        if (header) {
          const head = table.tHead?.rows
          if (head?.length !== 1 || table.tBodies[0]?.rows[0] !== tr || head[0].cells.length !== cells.length
            || lines[0].length !== cells.length || lines[1].length !== cells.length
            || lines[1].some(s => !/^:?-{3,}:?$/.test(s))
            || lines[0].some((s, i) => s !== normalize(row.headers[i]))) return false
          const skip = !row.headers[0] && !head[0].cells[0].textContent.trim() ? 1 : 0
          cells.unshift(...[...head[0].cells].slice(skip))
          expected.unshift(...row.headers.slice(skip))
        }
        if (items.length !== cells.length || items.some((m, n) => m.closest('th, td') !== cells[n]
          || cells[n].colSpan !== 1 || cells[n].rowSpan !== 1 || normalize(source[n]) !== normalize(expected[n]))) return false
      } else if (normalize(source.join(' ')) !== normalize(text)) return false
      const markers = [...items[0].closest('[data-testid="reader-content"]').querySelectorAll('[data-kb-page-marker]')]
      return items.every(mark => {
        const before = markers.filter(m => m.compareDocumentPosition(mark) & Node.DOCUMENT_POSITION_FOLLOWING)
        return Number(before.at(-1)?.dataset.kbPageMarker) === pageNo
      })
    }, { text: card.reader_evidence_quote, pageNo: card.page_start, row: binding || null })).toBe(true)
    step = `card ${i + 1} - Markdown page controls`
    const expectedPage = new RegExp(`^P${card.page_start} /`)
    // The page picker exists only on multi-page documents. Confirm a single
    // page independently from the physical PDF before accepting that branch.
    const single = card.page_start === 1 && await reader.locator('[data-kb-page-marker]').count() === 1
    const picker = page.getByTestId('reader-page-indicator')
    if (single) await check(picker).toHaveCount(0)
    else await check(picker).toHaveText(expectedPage)

    const pdfStage = phase => { step = `card ${i + 1} - PDF ${phase}` }
    pdfCheck = { expectedPage: card.page_start }
    pdfStage('request')
    const [response] = await Promise.all([
      page.waitForResponse(r => new URL(r.url()).pathname === '/api/figures/page-info'),
      page.getByTestId('reader-view-mode-pdf').click(),
    ])
    pdfStage('response')
    pdfCheck.status = response.status()
    const info = await response.json()
    const params = new URL(response.url()).searchParams
    pdfCheck.actualPage = info.page
    pdfCheck.matched = info.highlight_matched
    pdfCheck.boxCount = info.highlight_boxes?.length
    pdfStage('source file')
    expect(info.pdf_name === paths.basename(card.source_path, '.md') + '.pdf').toBe(true)
    pdfStage('physical page and highlight match')
    if (single) expect(info.page_count).toBe(1)
    expect(info.page === card.page_start && info.highlight_matched).toBe(true)
    const kind = info.highlight_match_kind
    // A manual reading target can reproduce a visibly partial match on an
    // older conversion. Every citation still requires the complete passage.
    if (other) expect(['partial', 'passage']).toContain(kind)
    else expect(kind).toBe('passage')
    pdfStage('literal highlight query')
    expect(params.get('highlight_text') === card.reader_evidence_quote).toBe(true)
    pdfStage('displayed page')
    await check(page.getByTestId('reader-inline-pdf-indicator')).toHaveText(expectedPage)
    pdfStage('image visibility')
    const image = page.getByTestId('reader-inline-pdf-image')
    await check(image).toBeVisible()
    pdfStage('image decode')
    await check.poll(() => image.evaluate(img => img.naturalWidth)).toBeGreaterThan(100)
    pdfStage('visible highlight')
    await check(page.getByTestId('reader-inline-pdf-highlight-badge')).toHaveAttribute('data-match', kind)
    const regions = page.getByTestId('reader-inline-pdf-highlight-box')
    await check(regions.first()).toBeVisible()
    pdfStage('highlight count')
    await check(regions).toHaveCount(info.highlight_boxes.length)
    pdfStage('rendered coordinates')
    const { boxes, error } = await regions.evaluateAll((items, expected) => {
      const frame = document.querySelector('[data-testid="reader-inline-pdf-image"]').getBoundingClientRect()
      const boxes = items.map(node => {
        const rect = node.getBoundingClientRect()
        return [(rect.left - frame.left) / frame.width, (rect.top - frame.top) / frame.height,
          rect.width / frame.width, rect.height / frame.height]
      })
      const error = Math.max(...boxes.flatMap(([x, y, w, h], i) => {
        const b = expected[i]
        return [(x - b.x) * frame.width, (y - b.y) * frame.height,
          (w - b.w) * frame.width, (h - b.h) * frame.height].map(Math.abs)
      }))
      return { boxes, error }
    }, info.highlight_boxes)
    expect(error).toBeLessThan(0.1)
    pages.push({ page: card.page_start, marks: await marks.count(), regions: boxes.length,
      rank: card.answer_hit_num, match: kind, boxes, error_px: Number(error.toFixed(5)), focus_ms: focusMs })
  }
  process.stdout.write(JSON.stringify({ cards: other ? 0 : pages.length, pages, subquestions: rows.length, reviewed,
    load_ms: navigation.loadMs, citations_ms: navigation.citationsMs }))
} catch (error) {
  // The original assertion or URL can include private text and absolute paths.
  console.error(`Reader check failed at ${step} (${error?.name || 'Error'})`, JSON.stringify(pdfCheck || navigation))
  process.exitCode = 1
} finally {
  try {
    await context?.close()
  } finally {
    await browser.close()
  }
}
