// Called only by audit_default_local_turns.py with a temporary loopback server.
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { win32 as paths } from 'node:path'

const require = createRequire(new URL('../../web/package.json', import.meta.url))
const { chromium, expect } = require('@playwright/test')
const { port, conv } = JSON.parse(readFileSync(0, 'utf8'))
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Invalid test port')
const base = `http://127.0.0.1:${port}`
const url = `${base}/?conversation=${encodeURIComponent(conv)}`
const browser = await chromium.launch({ headless: true, args: ['--disable-background-networking'] })
let step = 'load conversation'
let pdfCheck
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 940 }, serviceWorkers: 'block' })
  page.setDefaultTimeout(15000)
  await page.route('**/*', route => new URL(route.request().url()).origin === base ? route.continue() : route.abort())
  const response = await page.request.get(`${base}/api/conversations/${encodeURIComponent(conv)}/messages_page`, { maxRedirects: 0 })
  const reply = (await response.json()).messages.at(-1)
  const cards = reply.meta.paper_guide_contracts.render_packet.cite_details
  expect(cards.length).toBe(4)
  const check = expect.configure({ timeout: 15000 })
  const chips = page.locator('a.kb-cite-chip[href^="#kb-cite-local-"]')
  await page.goto(url)
  await check(chips).toHaveCount(cards.length)
  await page.reload()
  const pages = []
  for (const [i, card] of cards.entries()) {
    pdfCheck = undefined
    step = `card ${i + 1} - literal`
    if (i) await page.goto(url)
    await check(chips).toHaveCount(cards.length)
    const chip = page.locator(`a[href="#${card.anchor}"]`).first()
    await chip.scrollIntoViewIfNeeded()
    if (i % 2) await chip.press('Enter')
    else await chip.click()
    const popover = page.getByTestId('citation-popover')
    await check(popover).toBeVisible()
    const quote = await popover.locator('.kb-cite-pop-quote blockquote').textContent()
    expect(quote === card.evidence_quote).toBe(true)
    await popover.locator('.kb-cite-pop-action-primary').click()

    step = `card ${i + 1} - full passage and page markers`
    const reader = page.getByTestId('reader-content')
    await check(reader.locator('.kb-reader-focus')).toHaveCount(1)
    const marks = reader.locator('mark.kb-reader-inline-hit')
    await check.poll(() => marks.evaluateAll((items, { text, pageNo }) => {
      const normalize = s => s.replace(/\s+/g, ' ').trim()
      if (!items.length || normalize(items.map(m => m.textContent).join(' ')) !== normalize(text)) return false
      const markers = [...items[0].closest('[data-testid="reader-content"]').querySelectorAll('[data-kb-page-marker]')]
      return items.every(mark => {
        const before = markers.filter(m => m.compareDocumentPosition(mark) & Node.DOCUMENT_POSITION_FOLLOWING)
        return Number(before.at(-1)?.dataset.kbPageMarker) === pageNo
      })
    }, { text: card.reader_evidence_quote, pageNo: card.page_start })).toBe(true)
    const expectedPage = new RegExp(`^P${card.page_start} /`)
    await check(page.getByTestId('reader-page-indicator')).toHaveText(expectedPage)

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
    expect(info.page === card.page_start && info.highlight_matched).toBe(true)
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
    const regions = page.getByTestId('reader-inline-pdf-highlight-box')
    await check(regions.first()).toBeVisible()
    pdfStage('highlight count')
    await check(regions).toHaveCount(info.highlight_boxes.length)
    pages.push({ page: card.page_start, marks: await marks.count(), regions: await regions.count() })
  }
  process.stdout.write(JSON.stringify({ cards: pages.length, pages }))
} catch (error) {
  // The original assertion or URL can include private text and absolute paths.
  console.error(`Reader check failed at ${step} (${error?.name || 'Error'})`, pdfCheck || '')
  process.exitCode = 1
} finally {
  await browser.close()
}
