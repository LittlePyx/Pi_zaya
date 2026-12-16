// Opens only the isolated fixture server provided by audit_numbered_equations.
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'

const require = createRequire(new URL('../../web/package.json', import.meta.url))
const { chromium, expect } = require('@playwright/test')
const { port, rows } = JSON.parse(readFileSync(0, 'utf8'))
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Invalid test port')
const base = 'http://127.0.0.1:' + port
const browser = await chromium.launch({ headless: true, args: ['--disable-background-networking'] })
const check = expect.configure({ timeout: 20000 })
const out = []

async function inspect(row) {
  const page = await browser.newPage({ viewport: { width: 1380, height: 926 }, serviceWorkers: 'block' })
  const errors = []
  let step = 'conversation'
  try {
    page.setDefaultTimeout(25000)
    page.on('pageerror', error => errors.push(error.name))
    await page.route('**/*', route => new URL(route.request().url()).origin === base ? route.continue() : route.abort())
    await page.goto(base + '/?conversation=' + encodeURIComponent(row.conv))
    step = 'image buttons'
    await check(page.getByTestId('local-equation-locations').locator('button')).toHaveCount(row.links)
    step = 'text citations'
    await check(page.locator('a.kb-cite-chip[href^="#kb-cite-local-"]')).toHaveCount(row.cards)
    step = 'activation'
    await page.locator(`[data-equation-slot="${row.slot}"]`).press('Enter')
    step = 'reader'
    const content = page.getByTestId('reader-content')
    await check(content.locator('[data-kb-page-marker]').first()).toBeAttached({ timeout: 45000 })
    const target = content.locator('.kb-reader-focus[data-kb-printed-equation]')
    await check(target).toHaveCount(1)
    await check(target).toHaveAttribute('data-kb-anchor-id', row.anchor)
    await check(target).toHaveAttribute('data-kb-block-id', row.block)
    await check(target).toHaveAttribute('data-kb-printed-equation', row.asset)
    const img = target.locator('img')
    await check(img).toHaveAttribute('alt', 'Equation (' + row.tag + ') from the original PDF')
    step = 'physical page'
    const before = await target.evaluate(el => {
      const markers = [...el.closest('[data-testid="reader-content"]').querySelectorAll('[data-kb-page-marker]')]
      return Number(markers.filter(m => m.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING)
        .at(-1)?.dataset.kbPageMarker)
    })
    expect(before).toBe(row.page)
    await check(img).toBeInViewport()
    await check.poll(() => img.evaluate(e => e.complete && e.naturalWidth > 1)).toBeTruthy()
    step = 'preview'
    const src = await img.getAttribute('src')
    await target.click()
    const preview = page.locator('.kb-md-image-preview-backdrop img')
    await check(preview).toBeVisible()
    await check(preview).toHaveAttribute('src', src)
    expect(errors).toHaveLength(0)
    return { passed: true }
  } catch (error) {
    // Keep diagnostics reproducible without saving the conversation or its paths.
    return { passed: false, step, error: error?.name || 'Error', errors,
      buttons: await page.getByTestId('local-equation-locations').locator('button').count().catch(() => -1),
      citations: await page.locator('a.kb-cite-chip[href^="#kb-cite-local-"]').count().catch(() => -1) }
  } finally {
    await page.close()
  }
}

try {
  for (const row of rows) {
    const result = await inspect(row)
    out.push(result)
    if (!result.passed || out.length % 10 === 0) console.error('equation reader', out.length, result.step || 'OK')
  }
  process.stdout.write(JSON.stringify(out))
} finally {
  await browser.close()
}
