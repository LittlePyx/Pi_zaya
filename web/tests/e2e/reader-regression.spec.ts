import { expect, test, type Page } from '@playwright/test'
import {
  READER_REGRESSION_SOURCE_PATH,
  buildReaderRegressionDocResponse,
  type ReaderRegressionScenario,
} from '../../src/testing/readerRegressionFixtures'
import {
  installAppShellMocks,
  installEmptyCitationShelfMock,
  installIdleReferenceMocks,
} from './mockAppShell'

const STRICT_LOCATE_LABEL_RE = /^(Strict locate|Evidence locate|证据定位)$/
const EXACT_PHRASE_LABEL_RE = /^(Exact phrase|短语精确命中)$/
const SECTION_ONLY_LABEL_RE = /^(Section only|仅到章节)$/
const UNRESOLVED_LABEL_RE = /^(Unresolved|未定位)$/
const AUTO_SWITCHED_LABEL_RE = /^(Auto-switched|已自动切换)$/
const ONE_HIGHLIGHT_LABEL_RE = /^1 (highlight|highlights|条高亮)$/
const REQUESTED_LABEL_RE = /Requested|请求/
const RESOLVED_LABEL_RE = /Resolved|已解析/

test.describe.configure({ timeout: 60_000 })

test.beforeEach(async ({ page }) => {
  await installAppShellMocks(page)
  await installEmptyCitationShelfMock(page, { scopeId: 'reader-regression-project' })
  await installIdleReferenceMocks(page)
})

async function mockReaderDoc(page: Page, scenario: ReaderRegressionScenario = 'strict-quote') {
  await page.route('**/api/references/reader/doc', async (route) => {
    const req = route.request()
    const payload = req.postDataJSON() as { source_path?: string } | undefined
    if (String(payload?.source_path || '').trim() !== READER_REGRESSION_SOURCE_PATH) {
      await route.fulfill({
        status: 404,
        contentType: 'application/json',
        body: JSON.stringify({ detail: 'unexpected source path' }),
      })
      return
    }
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(buildReaderRegressionDocResponse(scenario)),
    })
  })
}

async function openHarness(page: Page, scenario: ReaderRegressionScenario) {
  await mockReaderDoc(page, scenario)
  await page.goto(`/__reader_test__?scenario=${scenario}`, { waitUntil: 'domcontentloaded' })
  const expectedTitle = scenario === 'citation-links' || scenario === 'citation-links-identity-conflict'
    ? 'Citation Fixture'
    : scenario === 'render-polish'
      ? 'Render Polish Fixture'
      : scenario === 'image-anchor-mismatch'
        ? 'Anchor Mismatch Fixture'
      : 'Fixture Paper'
  await expect(page.getByTestId('reader-content')).toContainText(expectedTitle)
}

async function openSplitHarness(page: Page) {
  await mockReaderDoc(page)
  await page.goto('/__reader_split_test__', { waitUntil: 'domcontentloaded' })
  await expect(page.getByTestId('split-reader-pane')).toBeVisible()
}

async function selectText(page: Page, startText: string, endText?: string) {
  await expect(page.getByTestId('reader-locate-result-json')).not.toHaveText('(empty)')
  const scrolled = await page.evaluate(({ startText }) => {
    const root = document.querySelector('[data-testid="reader-content"]')
    if (!root) return false
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
    while (walker.nextNode()) {
      const node = walker.currentNode as Text
      const text = String(node.textContent || '')
      if (!text.includes(String(startText || ''))) continue
      node.parentElement?.scrollIntoView({ block: 'center', inline: 'nearest' })
      return true
    }
    return false
  }, { startText })
  expect(scrolled).toBeTruthy()
  await page.waitForTimeout(80)
  const result = await page.evaluate(({ startText, endText }) => {
    const root = document.querySelector('[data-testid="reader-content"]')
    if (!root) return false
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
    const nodes: Text[] = []
    while (walker.nextNode()) {
      const node = walker.currentNode as Text
      if (!String(node.textContent || '').trim()) continue
      nodes.push(node)
    }
    const startNeedle = String(startText || '')
    const endNeedle = String(endText || startNeedle)
    let startNode: Text | null = null
    let startOffset = -1
    let endNode: Text | null = null
    let endOffset = -1
    for (const node of nodes) {
      const text = String(node.textContent || '')
      const idx = text.indexOf(startNeedle)
      if (idx >= 0) {
        startNode = node
        startOffset = idx
        break
      }
    }
    if (!startNode || startOffset < 0) return false
    if (startNode.parentElement) {
      startNode.parentElement.scrollIntoView({ block: 'center', inline: 'nearest' })
    }
    if (endNeedle === startNeedle) {
      endNode = startNode
      endOffset = startOffset + startNeedle.length
    } else {
      let seenStart = false
      for (const node of nodes) {
        if (node === startNode) seenStart = true
        if (!seenStart) continue
        const text = String(node.textContent || '')
        const idx = text.indexOf(endNeedle)
        if (idx >= 0) {
          endNode = node
          endOffset = idx + endNeedle.length
          break
        }
      }
    }
    if (!endNode || endOffset <= 0) return false
    const range = document.createRange()
    range.setStart(startNode, startOffset)
    range.setEnd(endNode, endOffset)
    const selection = window.getSelection()
    selection?.removeAllRanges()
    selection?.addRange(range)
    root.dispatchEvent(new MouseEvent('mouseup', { bubbles: true }))
    return true
  }, { startText, endText })
  expect(result).toBeTruthy()
  await expect(page.getByTestId('reader-selection-bubble')).toBeVisible()
}

test('strict quote locate keeps the exact phrase target', async ({ page }) => {
  await openHarness(page, 'strict-quote')
  await expect(page.getByTestId('reader-locate-mode')).toHaveText(STRICT_LOCATE_LABEL_RE)
  await expect(page.getByTestId('reader-locate-resolution')).toHaveText(EXACT_PHRASE_LABEL_RE)
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Exact (?:source )?phrase/i)
  await expect(page.getByTestId('reader-locate-result-json')).toContainText('"status": "exact"')
  await expect(page.getByTestId('reader-locate-result-json')).toContainText('"ok": true')
  await expect(page.locator('.kb-reader-inline-hit')).toContainText('SCI compresses a short video into one coded measurement.')
})

test('the reader reports a real phrase match for a complete mixed prose and equation quote', async ({ page }) => {
  await openHarness(page, 'mixed-complete-equation')
  const focus = page.locator('.kb-reader-focus[data-kb-block-id="mixed-complete-6"][data-kb-source-prose="1"]')
  await expect(focus).toBeVisible()
  await expect(focus).toContainText('denotes the element-wise multiplication and')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveText(EXACT_PHRASE_LABEL_RE)
  await expect(page.getByTestId('reader-locate-result-json')).toContainText('"precision": "phrase"')
  await expect(page.locator('.katex-display[data-kb-block-id="mixed-complete-6"]')).toBeVisible()
})

test('reader keeps its bound evidence focus after the interface locale rerenders', async ({ page }) => {
  await openHarness(page, 'strict-quote')
  const focus = page.locator('.kb-reader-focus[data-kb-block-id="quote-1"]')
  await expect(focus).toBeVisible()
  await page.evaluate(async () => {
    const { useSettingsStore } = await import('/src/stores/settingsStore.ts')
    const state = useSettingsStore.getState()
    useSettingsStore.setState({ uiLocale: state.uiLocale === 'en' ? 'zh' : 'en' })
    await new Promise(requestAnimationFrame)
    await new Promise(requestAnimationFrame)
  })
  await expect(focus).toBeVisible()
  await expect(focus).toContainText('SCI compresses a short video into one coded measurement.')
  await page.getByTestId('reader-return-evidence').click()
  await expect(focus).toBeInViewport()
})

test('reader locale rerender cannot restore an unverified stale identity', async ({ page }) => {
  await openHarness(page, 'strict-stale-unverified')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveText(UNRESOLVED_LABEL_RE)
  await page.evaluate(async () => {
    const { useSettingsStore } = await import('/src/stores/settingsStore.ts')
    const state = useSettingsStore.getState()
    useSettingsStore.setState({ uiLocale: state.uiLocale === 'en' ? 'zh' : 'en' })
    await new Promise(requestAnimationFrame)
    await new Promise(requestAnimationFrame)
  })
  await expect(page.getByTestId('reader-locate-resolution')).toHaveText(UNRESOLVED_LABEL_RE)
  await expect(page.locator('.kb-reader-focus')).toHaveCount(0)
})

test('reader clears rendered markdown when the source payload becomes empty', async ({ page }) => {
  await openHarness(page, 'strict-quote')
  await expect(page.getByTestId('reader-content')).toContainText('Fixture Paper')

  await page.getByTestId('reader-toggle-source').click()
  await expect(page.getByTestId('reader-source-state')).toHaveText('empty')
  await expect(page.getByTestId('reader-content')).toHaveCount(0)

  await page.getByTestId('reader-toggle-source').click()
  await expect(page.getByTestId('reader-source-state')).toHaveText('source')
  await expect(page.getByTestId('reader-content')).toContainText('Fixture Paper')
})

test('multi-panel caption locate highlights the combined target snippet', async ({ page }) => {
  await openHarness(page, 'multi-panel')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Exact (?:source )?phrase/i)
  await expect(page.locator('.kb-reader-focus[data-kb-block-id="p-fig-panels"]')).toHaveCount(1)
  await expect(page.locator('.kb-reader-inline-hit')).toContainText('g Line profiles of the iPSF')
})

test('discussion-only locate can open the reader at section level without an exact block id', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 640 })
  await openHarness(page, 'discussion-only')
  await expect(page.getByTestId('reader-locate-mode')).toHaveText(STRICT_LOCATE_LABEL_RE)
  await expect(page.getByTestId('reader-locate-resolution')).toHaveText(SECTION_ONLY_LABEL_RE)
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Heading.*match/i)
  await expect(page.locator('.kb-reader-focus')).toContainText('4. Discussion')
  await expect(page.getByRole('heading', { name: '4. Discussion' })).toBeInViewport()
  await page.getByTestId('reader-outline-toggle').click()
  await expect(page.getByTestId('reader-outline-item-3')).toContainText('4. Discussion')
})

test('limitations-only locate can open the reader at section level without an exact block id', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 640 })
  await openHarness(page, 'limitations-only')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Heading.*match/i)
  await expect(page.locator('.kb-reader-focus')).toContainText('5. Limitations')
  await expect(page.getByRole('heading', { name: '5. Limitations' })).toBeInViewport()
  await page.getByTestId('reader-outline-toggle').click()
  await expect(page.getByTestId('reader-outline-item-4')).toContainText('5. Limitations')
})

test('future-work-only locate can open the reader at section level without an exact block id', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 640 })
  await openHarness(page, 'future-work-only')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Heading.*match/i)
  await expect(page.locator('.kb-reader-focus')).toContainText('6. Future Work')
  await expect(page.getByRole('heading', { name: '6. Future Work' })).toBeInViewport()
  await page.getByTestId('reader-outline-toggle').click()
  await expect(page.getByTestId('reader-outline-item-5')).toContainText('6. Future Work')
})

test('outline jump lands on the selected section heading', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 560 })
  await openHarness(page, 'strict-quote')
  await expect(page.getByTestId('reader-outline-panel')).toHaveCount(0)
  await page.getByTestId('reader-outline-toggle').click()
  await expect(page.getByTestId('reader-outline-panel')).toBeVisible()
  const reader = page.getByTestId('reader-content')
  await page.getByTestId('reader-outline-item-2').click()
  await expect.poll(async () => reader.evaluate((node) => (node as HTMLDivElement).scrollTop)).toBeGreaterThan(120)
  await expect(page.getByTestId('reader-outline-item-2')).toContainText('3. Conclusion')
})

test('outline selects the correct occurrence of a repeated subsection after reflow', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 560 })
  const doc = buildReaderRegressionDocResponse('strict-quote')
  const blocks = Array.from({ length: 24 }, (_, i) => {
    const text = i === 2 || i === 17 ? 'Data selection' : 'Experiment ' + i
    return {
      doc_id: 'paper', block_id: 'section-' + i, anchor_id: 'anchor-' + i, kind: 'heading',
      heading_path: 'Trial ' + i + ' / ' + text, line_start: 4 * i + 1, line_end: 4 * i + 1, text,
    }
  })
  const markdown = blocks.map(({ text }, i) => '## ' + text + '\n\nObservations for trial ' + i).join('\n\n')
  await page.route('**/api/references/reader/doc', route => route.fulfill({
    json: { ...doc, markdown, blocks, anchors: [] },
  }))
  await page.goto('/__reader_test__?scenario=strict-quote&useApiDoc=1', { waitUntil: 'domcontentloaded' })
  const reader = page.getByTestId('reader-content')
  const item = (i: number) => page.getByTestId('reader-outline-item-' + i)
  const heading = (i: number) => reader.locator('h2[data-kb-block-id="section-' + i + '"]')
  await expect(heading(17)).toHaveText('Data selection')
  await expect(heading(2)).toHaveText('Data selection')
  await page.getByTestId('reader-outline-toggle').click()
  for (const i of [17, 2]) {
    await item(i).click()
    await expect(heading(i)).toBeInViewport()
    await expect(heading(i)).toHaveClass(/kb-reader-focus/)
    // Keep the fixture's diagnostics beside the reader while changing its dimensions.
    await page.setViewportSize({ width: 1350 + i, height: 600 })
    await expect.poll(() => reader.evaluate(node => node.clientHeight)).toBeGreaterThan(100)
    // The requested opening citation does not exist in this document.
    // Its eventual failure must neither move nor approve the chosen heading.
    await expect(page.getByTestId('reader-locate-resolution')).toHaveText(UNRESOLVED_LABEL_RE, { timeout: 15000 })
    await expect(heading(i)).toBeInViewport()
    await expect(heading(i)).toHaveClass(/kb-reader-focus/)
    await expect(item(i)).toHaveClass(/is-active/)
  }
})

test('manual outline navigation leaves the saved citation and next evidence usable', async ({ page }) => {
  await page.setViewportSize({ width: 1350, height: 560 })
  await page.goto('/__reader_test__?scenario=evidence-nav&requestLocate=1', { waitUntil: 'domcontentloaded' })
  const focus = page.getByTestId('reader-content').locator('.kb-reader-focus')
  await expect(focus).toHaveAttribute('data-kb-block-id', 'quote-1')
  await page.getByTestId('reader-outline-toggle').click()
  const conclusion = page.getByTestId('reader-outline-item-2')
  await conclusion.press('Enter')
  await expect(focus).toHaveAttribute('data-kb-block-id', 'h-conclusion')
  await expect(focus).toBeInViewport()
  await expect(page.getByTestId('reader-locate-result-json')).toContainText('"blockId": "quote-1"')
  await page.getByTestId('reader-return-evidence').click()
  await expect(focus).toHaveAttribute('data-kb-block-id', 'quote-1')
  await expect(focus).toBeInViewport()

  await conclusion.click()
  await expect(focus).toHaveAttribute('data-kb-block-id', 'h-conclusion')
  await page.getByTestId('reader-evidence-next').click()
  await expect(page.getByTestId('reader-evidence-position')).toHaveText('2 / 3')
  await expect(focus).toHaveAttribute('data-kb-block-id', 'eq-1')
  await expect(focus).toBeInViewport()
})

test('outline active section follows reader scroll position', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 560 })
  await openHarness(page, 'strict-quote')
  await page.getByTestId('reader-outline-toggle').click()
  const reader = page.getByTestId('reader-content')
  await expect.poll(async () => reader.evaluate((node) => {
    const el = node as HTMLDivElement
    return el.scrollHeight > el.clientHeight + 24
  })).toBeTruthy()
  await expect(page.getByTestId('reader-outline-item-0')).toHaveClass(/is-active/)

  // Exercise actual user scroll intent, which cancels initial locate retries.
  // Assigning scrollTop alone can be overwritten by the pending locate scroll.
  await reader.hover()
  await page.mouse.wheel(0, await reader.evaluate((node) => node.scrollHeight))
  await expect(page.getByTestId('reader-outline-item-5')).toHaveClass(/is-active/)

  await page.mouse.wheel(0, -await reader.evaluate((node) => node.scrollHeight))
  await expect(page.getByTestId('reader-outline-item-0')).toHaveClass(/is-active/)
})

test('structured fallback switches to the resolved alternative instead of re-ranking blindly', async ({ page }) => {
  await openHarness(page, 'candidate-fallback')
  await expect(page.getByTestId('reader-locate-switch')).toHaveText(AUTO_SWITCHED_LABEL_RE)
  await expect(page.getByTestId('reader-locate-decision')).toHaveText(/best backup evidence|最接近的备用证据/)
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Exact (?:source )?phrase/i)
  await expect(page.getByTestId('reader-candidate-chip-0')).toContainText(REQUESTED_LABEL_RE)
  await expect(page.getByTestId('reader-candidate-chip-1')).toHaveClass(/is-active/)
  await expect(page.getByTestId('reader-candidate-chip-1')).toContainText(RESOLVED_LABEL_RE)
  await expect(page.getByTestId('reader-candidate-chip-2')).toBeVisible()
  await expect(page.getByTestId('reader-evidence-nav')).toHaveCount(0)
})

test('strict exact locate automatically recovers a unique quote when the saved identity is missing', async ({ page }) => {
  await openHarness(page, 'strict-missing-exact')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveText(EXACT_PHRASE_LABEL_RE)
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Exact (?:source )?phrase/i)
  await expect(page.getByTestId('reader-locate-result-json')).toContainText('"status": "exact"')
  await expect(page.getByTestId('reader-locate-result-json')).toContainText('"blockId": "quote-1"')
  await expect(page.locator('.kb-reader-inline-hit')).toContainText('SCI compresses a short video into one coded measurement.')
})

test('strict exact locate rejects a surviving stale identity when its evidence is absent', async ({ page }) => {
  await openHarness(page, 'strict-stale-unverified')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveText(UNRESOLVED_LABEL_RE)
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Strict locate (?:stopped|could not resolve)/i)
  await expect(page.getByTestId('reader-locate-result-json')).toContainText('"status": "failed"')
  await expect(page.getByTestId('reader-locate-result-json')).toContainText('"repairable": true')
  await expect(page.locator('.kb-reader-focus')).toHaveCount(0)
})

test('ask bubble appends the selected source text back to the session input log', async ({ page }) => {
  await openHarness(page, 'strict-quote')
  await selectText(page, 'Our method exploits neural radiance fields (NeRF) for snapshot compressed imaging.')
  await page.getByTestId('reader-selection-ask').click()
  await expect(page.getByTestId('append-output')).toContainText('> Our method exploits neural radiance fields (NeRF) for snapshot compressed imaging.')
  await expect(page.getByTestId('append-output')).toContainText('> Source: Fixture Paper / Fixture Paper / 1. Introduction')
})

test('same-paragraph highlight is stored in session state', async ({ page }) => {
  await openHarness(page, 'strict-quote')
  await selectText(page, 'Our method exploits neural radiance fields (NeRF) for snapshot compressed imaging.')
  await page.getByTestId('reader-selection-highlight').click()
  await expect(page.getByTestId('highlight-count')).toHaveText('1 highlights')
  await expect(page.getByTestId('highlight-list')).toContainText('Our method exploits neural radiance fields (NeRF) for snapshot compressed imaging.')
})

test('cross-paragraph highlight uses the same range path as a single sentence', async ({ page }) => {
  await openHarness(page, 'strict-quote')
  await selectText(
    page,
    'Our method exploits neural radiance fields (NeRF) for snapshot compressed imaging.',
    'Conventional high-speed imaging systems often face challenges such as high hardware cost and storage requirements.',
  )
  await page.getByTestId('reader-selection-highlight').click()
  await expect(page.getByTestId('highlight-count')).toHaveText('1 highlights')
  await expect(page.getByTestId('highlight-list')).toContainText('Our method exploits neural radiance fields (NeRF) for snapshot compressed imaging.')
  await expect(page.getByTestId('highlight-list')).toContainText('Conventional high-speed imaging systems often face challenges such as high hardware cost and storage requirements.')
})

test('highlights workspace can jump back to a saved session highlight', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 560 })
  await openHarness(page, 'strict-quote')
  const reader = page.getByTestId('reader-content')
  await reader.evaluate((node) => {
    ;(node as HTMLDivElement).scrollTop = (node as HTMLDivElement).scrollHeight
  })
  await selectText(page, 'Looking ahead, the most direct extension would be to combine the current pipeline with adaptive masking')
  await page.getByTestId('reader-selection-highlight').click()
  await expect(page.getByTestId('reader-highlights-toggle')).toHaveText(ONE_HIGHLIGHT_LABEL_RE)

  await reader.evaluate((node) => {
    ;(node as HTMLDivElement).scrollTop = 0
  })
  await page.getByTestId('reader-highlights-toggle').click()
  await expect(page.getByTestId('reader-highlights-panel')).toBeVisible()
  await page.getByTestId('reader-highlight-item-0').click()

  await expect.poll(async () => reader.evaluate((node) => (node as HTMLDivElement).scrollTop)).toBeGreaterThan(120)
  await expect(page.getByTestId('reader-highlight-item-0')).toHaveClass(/is-active/)
})

test('evidence navigation walks a stable ordered list under strict locate', async ({ page }) => {
  await openHarness(page, 'evidence-nav')
  await expect(page.getByTestId('reader-evidence-nav')).toBeVisible()
  await expect(page.getByTestId('reader-evidence-position')).toHaveText('1 / 3')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Exact (?:source )?phrase/i)

  await page.getByTestId('reader-evidence-next').click()
  await expect(page.getByTestId('reader-evidence-position')).toHaveText('2 / 3')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Equation block/i)
  await expect(page.locator('.kb-reader-focus')).toContainText('C(r)')

  await page.getByTestId('reader-evidence-next').click()
  await expect(page.getByTestId('reader-evidence-position')).toHaveText('3 / 3')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Figure block/i)
  await expect(page.locator('.kb-reader-focus[data-kb-block-id="fig-1"]')).toHaveCount(1)

  await page.getByTestId('reader-evidence-prev').click()
  await expect(page.getByTestId('reader-evidence-position')).toHaveText('2 / 3')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Equation block/i)
})

test('duplicate section alternatives collapse to distinct visible entries', async ({ page }) => {
  await openHarness(page, 'duplicate-sections')
  await expect(page.getByTestId('reader-evidence-nav')).toBeVisible()
  await expect(page.getByTestId('reader-evidence-position')).toHaveText('1 / 3')
  await expect(page.getByTestId('reader-candidate-toggle')).toHaveText(/^(3 candidates|3 个候选)$/)

  await page.getByTestId('reader-candidate-toggle').click()
  await expect(page.getByTestId('reader-candidate-chip-0')).toContainText('2. Method')
  await expect(page.getByTestId('reader-candidate-chip-1')).toContainText('Eq. (1)')
  await expect(page.getByTestId('reader-candidate-chip-2')).toContainText('Figure 1')
  await expect(page.getByTestId('reader-candidate-chip-3')).toHaveCount(0)
})

test('reader suppresses repeated identical figure assets in the same document render', async ({ page }) => {
  await openHarness(page, 'duplicate-images')
  await expect(page.locator('.kb-md-image')).toHaveCount(1)
  const figureShell = page.locator('.kb-md-figure-shell').first()
  const figureTail = figureShell.locator('> .kb-md-reader-block-shelf-tail')
  const figureButton = figureShell.locator('[data-testid="reader-block-shelf"][data-kb-reader-block-kind="figure"]')
  await expect(figureButton).toHaveCount(1)
  await expect(figureTail).toHaveCSS('opacity', '0')
  await figureShell.hover()
  await expect(figureTail).toHaveCSS('opacity', '1')

  await figureButton.click()
  await expect(page.getByTestId('reader-selection-shelf-count')).toHaveText('1 selections')
  await expect(page.getByTestId('reader-selection-shelf-kind-0')).toHaveText('figure')
  await expect(page.getByTestId('reader-selection-shelf-list')).toContainText('Figure 1')
})

test('reader image shelf button survives non-figure anchor mismatch', async ({ page }) => {
  await openHarness(page, 'image-anchor-mismatch')
  const image = page.locator('.kb-md-image')
  await expect(image).toHaveCount(1)
  const figureShell = page.locator('.kb-md-figure-shell')
  const figureTail = figureShell.locator('> .kb-md-reader-block-shelf-tail')
  const figureButton = figureShell.locator('[data-testid="reader-block-shelf"][data-kb-reader-block-kind="figure"]')
  await expect(figureButton).toHaveCount(1)
  await expect(figureTail).toHaveCSS('opacity', '0')
  await figureShell.hover()
  await expect(figureTail).toHaveCSS('opacity', '1')
})

test('adjacent tables with the same header keep distinct structured anchors', async ({ page }) => {
  await openHarness(page, 'adjacent-tables')
  const tables = page.getByTestId('reader-content').locator('table')
  await expect(tables).toHaveCount(2)
  await expect(tables.nth(0)).toHaveAttribute('data-kb-anchor-id', 'tb-reconstruction')
  await expect(tables.nth(0)).toHaveAttribute('data-kb-block-id', 'tbl-reconstruction')
  await expect(tables.nth(1)).toHaveAttribute('data-kb-anchor-id', 'tb-novel-view')
  await expect(tables.nth(1)).toHaveAttribute('data-kb-block-id', 'tbl-novel-view')
})

test('reader normalizes glued microsecond latex units before KaTeX render', async ({ page }) => {
  await openHarness(page, 'render-polish')
  const reader = page.getByTestId('reader-content')
  await expect(reader).toContainText('0.02')
  await expect(reader).toContainText('20')
  await expect(reader).not.toContainText('\\mus')
  await expect(reader.locator('.katex-error')).toHaveCount(0)
  const referenceEntries = page.locator('.kb-md-reference-entry')
  await expect(referenceEntries).toHaveCount(3)
  await expect(referenceEntries.nth(0)).toContainText('First reference title')
  await expect(referenceEntries.nth(1)).toContainText('Second reference should split')
  await expect(referenceEntries.nth(2)).toContainText('Third reference already starts')
})

test('reader hides conversion diagnostics and never linkifies citations inside math', async ({ page }) => {
  await openHarness(page, 'render-polish')
  const reader = page.getByTestId('reader-content')

  await expect(reader).not.toContainText('kb:conversion_retry')
  await expect(reader).toContainText('The updated bias remains visible')
  await expect(reader).toContainText('and the gradient remains visible.')
  await expect(reader).toContainText('Legacy citations remain visible as Method [43] and result [180].')
  await expect(reader).toContainText('Scientific superscripts stay semantic as m², cm³, 10⁶, x², kg², px², NA², σ², β², and Δ².')
  await expect(reader.locator('code').filter({ hasText: 'Method<sup>[43]</sup>' })).toHaveCount(1)
  await expect(reader.locator('code').filter({ hasText: 'Result\\textsuperscript{[180]}' })).toHaveCount(1)
  await expect(reader).toContainText('Acronym citations remain references as CNN [12] and SPI [99].')
  await expect(reader).toContainText('Low-number citations remain references as work [2] and method [3].')
  await expect(reader.locator('.katex-error')).toHaveCount(0)
  await expect(reader.locator('.katex a')).toHaveCount(0)

  const proseCitation = reader.locator('.kb-cite-chip-sysb').filter({ hasText: '[66]' })
  await expect(proseCitation).toHaveCount(1)
  await expect(reader.locator('.kb-cite-chip-sysb').filter({ hasText: '[43]' })).toHaveCount(1)
  await expect(reader.locator('.kb-cite-chip-sysb').filter({ hasText: '[180]' })).toHaveCount(1)
  await expect(reader.locator('.kb-cite-chip-sysb').filter({ hasText: /^\[(?:2|3|6)\]$/ })).toHaveCount(0)
})

test('reader keeps page markers and figures out of an adjacent prose paragraph', async ({ page }) => {
  await openHarness(page, 'render-polish')
  const reader = page.getByTestId('reader-content')
  const markerParagraph = reader.locator('p:has(> #kb-page-1)')
  const markerParagraphs = reader.locator('p:has(> [id^="kb-page-"])')
  const leadParagraph = reader.locator('p').filter({ hasText: 'Lead paragraph immediately before' })
  const underMarkerParagraph = reader.locator('p').filter({ hasText: 'Under each illumination' })

  await expect(markerParagraph).toHaveCount(1)
  await expect(markerParagraph).not.toContainText('Lead paragraph immediately before a physical page marker.')
  await expect(markerParagraph.locator('.kb-md-figure-shell')).toHaveCount(0)
  await expect(reader.locator('p:has(> .kb-md-figure-shell)')).toHaveCount(1)
  await expect(page.locator('#kb-page-1')).toHaveCSS('display', 'flex')
  await expect(leadParagraph).toHaveAttribute('data-kb-block-id', 'p-render-lead')
  await expect(underMarkerParagraph).toHaveAttribute('data-kb-block-id', 'p-render-under-marker')
  await expect(reader.locator('[data-kb-block-id="p-render-lead"]')).toHaveCount(1)
  await expect(reader.locator('[data-kb-block-id="p-render-under-marker"]')).toHaveCount(1)
  await expect(markerParagraphs).toHaveCount(2)
  expect(await markerParagraphs.evaluateAll((nodes) => nodes.every((node) => (
    !node.hasAttribute('data-kb-block-id') && !node.hasAttribute('data-kb-anchor-id')
  )))).toBe(true)
})

test('legacy reader System B payload keeps its title-aligned article overview', async ({ page }) => {
  await page.route('**/api/references/bibliometrics', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ bibliometrics_checked: true }),
    })
  })
  await page.route('**/api/references/citation-card-polish', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ citation_card_polish_status: 'disabled', citation_card_polish_checked: true }),
    })
  })
  await openHarness(page, 'citation-links')

  const citeChips = page.locator('[data-testid="reader-content"] .kb-cite-chip-sysb')
  await expect(citeChips).toHaveCount(6)
  await expect(citeChips.first()).toHaveText('[1]')
  await expect(citeChips.nth(2)).toHaveText('[1]')
  await expect(citeChips.nth(3)).toHaveText('[2]')
  await expect(citeChips.nth(4)).toHaveText('[3]')
  await expect(citeChips.nth(5)).toHaveText('[4]')
  await expect(page.locator('.kb-md-reference-entry')).toHaveCount(4)
  await expect(page.locator('.kb-md-reference-entry .kb-cite-chip-sysb')).toHaveCount(0)
  const referenceActions = page.locator('.kb-md-reference-entry-action')
  await expect(referenceActions).toHaveCount(4)
  await expect(referenceActions.first()).toHaveCSS('opacity', '0')
  await page.locator('.kb-md-reference-entry').first().hover()
  await expect(referenceActions.first()).toHaveCSS('opacity', '1')

  await citeChips.first().click()
  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await expect(popover).toHaveClass(/kb-cite-pop-system-b/)
  await expect(page.getByTestId('citation-popover-system-b-card')).toBeVisible()
  await expect(page.getByTestId('citation-popover-system-b-overview')).toBeVisible()
  await expect(popover).toContainText('Single-shot compressive spectral imaging')
  await expect(popover).toContainText('This paper introduces a dual-disperser architecture')
  await expect(popover).not.toContainText('Snapshot compressive imaging often builds')
  await expect(page.getByTestId('citation-popover-system-b-reference')).toHaveCount(0)
  await popover.locator('.kb-cite-pop-close').click()
  await expect(popover).toHaveCount(0)

  await page.locator('.kb-md-reference-entry').first().click({ position: { x: 220, y: 12 } })
  await expect(popover).toBeVisible()
  await expect(popover).toHaveClass(/kb-cite-pop-system-b/)
  await expect(page.getByTestId('citation-popover-system-b-card')).toBeVisible()
  await expect(popover).toContainText('Single-shot compressive spectral imaging')
  await expect(popover).not.toContainText('The opened paper cites this upstream work as reference [1].')

  await popover.locator('.kb-cite-pop-add').click()
  await expect(page.getByTestId('reader-citation-shelf-count')).toHaveText('1 citation refs')
})

test('reader hides a title-aligned System B overview when top-level external DOI conflicts', async ({ page }) => {
  await page.route('**/api/references/bibliometrics', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ bibliometrics_checked: true }) })
  })
  await page.route('**/api/references/citation-card-polish', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ citation_card_polish_status: 'disabled', citation_card_polish_checked: true }),
    })
  })

  await openHarness(page, 'citation-links-identity-conflict')
  await page.locator('[data-testid="reader-content"] .kb-cite-chip-sysb').first().click()

  const popover = page.locator('.kb-cite-pop')
  await expect(popover).toBeVisible()
  await expect(popover).toContainText('Single-shot compressive spectral imaging')
  await expect(page.getByTestId('citation-popover-system-b-overview')).toHaveCount(0)
  await expect(popover).not.toContainText('This paper introduces a dual-disperser architecture')
})

test('reader figure, equation, and table blocks can be added directly to the research basket', async ({ page }) => {
  await openHarness(page, 'strict-quote')

  await page.locator('.katex-display').first().hover()
  const equationButton = page.locator('[data-testid="reader-block-shelf"][data-kb-reader-block-kind="equation"]').first()
  const figureShell = page.locator('.kb-md-figure-shell').first()
  const figureTail = figureShell.locator('> .kb-md-reader-block-shelf-tail')
  const figureButton = figureShell.locator('[data-testid="reader-block-shelf"][data-kb-reader-block-kind="figure"]')
  const tableWrap = page.locator('.kb-md-table-action-host').first()
  const tableTail = tableWrap.locator('> .kb-md-reader-block-shelf-tail')
  const tableButton = tableWrap.locator('[data-testid="reader-block-shelf"][data-kb-reader-block-kind="table"]')
  await expect(equationButton).toBeVisible()
  await expect(figureButton).toBeVisible()
  await expect(figureTail).toHaveCSS('opacity', '0')
  await expect(tableButton).toHaveCount(1)
  await expect(tableTail).toHaveCSS('opacity', '0')

  await equationButton.click()
  await expect(page.getByTestId('reader-selection-shelf-count')).toHaveText('1 selections')
  await expect(page.getByTestId('reader-selection-shelf-kind-0')).toHaveText('equation')
  await expect(page.getByTestId('reader-selection-shelf-list')).toContainText('C(r)')

  await figureShell.hover()
  await expect(figureTail).toHaveCSS('opacity', '1')
  await figureButton.click()
  await expect(page.getByTestId('reader-selection-shelf-count')).toHaveText('2 selections')
  await expect(page.getByTestId('reader-selection-shelf-kind-0')).toHaveText('figure')
  await expect(page.getByTestId('reader-selection-shelf-list')).toContainText('Figure 1. SCI system pipeline.')

  await tableWrap.hover()
  await expect(tableTail).toHaveCSS('opacity', '1')
  await tableButton.click()
  await expect(page.getByTestId('reader-selection-shelf-count')).toHaveText('3 selections')
  await expect(page.getByTestId('reader-selection-shelf-kind-0')).toHaveText('table')
  await expect(page.getByTestId('reader-selection-shelf-list')).toContainText('PSNR')
})

test('equation and figure fixtures resolve through the same structured target contract', async ({ page }) => {
  await openHarness(page, 'equation')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Equation block/i)
  await expect(page.locator('.kb-reader-focus')).toContainText('C(r)')

  await openHarness(page, 'figure')
  await expect(page.getByTestId('reader-locate-resolution')).toHaveAttribute('title', /Figure block/i)
  await expect(page.locator('.kb-reader-focus[data-kb-block-id="fig-1"]')).toHaveCount(1)
})

test('split-pane resize keeps a live preview and commits width on release', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 960 })
  await openSplitHarness(page)
  const handle = page.getByTestId('split-resize-handle')
  const pane = page.getByTestId('split-reader-pane')
  const previewLabel = page.getByTestId('split-preview-width')
  const committedLabel = page.getByTestId('split-committed-width')

  await expect(committedLabel).toHaveText('560')
  const box = await handle.boundingBox()
  if (!box) throw new Error('resize handle not available')

  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
  await page.mouse.down()
  await page.mouse.move(box.x - 120, box.y + box.height / 2, { steps: 6 })

  const previewWidth = Number(await previewLabel.textContent())
  expect(previewWidth).toBeGreaterThan(640)
  await expect(committedLabel).toHaveText('560')
  await expect(page.getByTestId('split-resize-guide')).toHaveClass(/opacity-100/)

  await page.mouse.up()

  await expect.poll(async () => Number(await committedLabel.textContent())).toBe(previewWidth)
  const paneWidth = await pane.evaluate((node) => (node as HTMLDivElement).clientWidth)
  expect(Math.abs(paneWidth - previewWidth)).toBeLessThanOrEqual(2)
})

test('reader structured blocks expose AI inspection and original PDF page comparison modal', async ({ page }) => {
  const onePixelPng = Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC',
    'base64',
  )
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
        pdf_name: 'SCINeRF-2024.pdf',
        source_id: 'rb://0/SCINeRF-2024.en.md',
        image_url: `/api/figures/page-render?page=${p}`,
        highlight_matched: hasHighlight,
          highlight_match_kind: hasHighlight ? 'partial' : 'none',
        highlight_boxes: hasHighlight ? [{ x: 0.12, y: 0.28, w: 0.64, h: 0.04 }] : [],
        markdown_page_text: `## Page ${p} extracted markdown`,
      }),
    })
  })
  await page.route('**/api/figures/page-render**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'image/png',
      body: onePixelPng,
    })
  })
  await page.route('**/api/figures/inspect**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        matched: true,
        figure_num: 1,
        figure_label: 'Figure 1',
        page: 2,
        model: 'qwen4-max',
        analysis: 'Panel (a) depicts the snapshot compressive camera exposure pipeline.',
      }),
    })
  })

  await openHarness(page, 'strict-quote')

  await expect(page.getByTestId('reader-open-pdf-page')).toBeVisible()
  const figureShell = page.locator('.kb-md-figure-shell').first()
  await figureShell.hover()
  const figureAsk = figureShell.locator('[data-testid="reader-block-ask"][data-kb-reader-block-kind="figure"]')
  const figurePdf = figureShell.locator('[data-testid="reader-block-pdf"][data-kb-reader-block-kind="figure"]')
  await expect(figureAsk).toBeVisible()
  await expect(figurePdf).toBeVisible()

  await figureAsk.click()
  await expect(page.getByTestId('reader-block-inspector-modal')).toBeVisible()
  await expect(page.getByTestId('reader-vision-analysis')).toContainText('Panel (a) depicts the snapshot compressive camera')

  await page.getByTestId('reader-inspector-switch-mode').click()
  await expect(page.getByTestId('reader-pdf-page-image')).toBeVisible()
  await expect(page.getByTestId('reader-pdf-highlight-badge')).toContainText(/局部匹配|Partial match/)
  await expect(page.getByTestId('reader-pdf-highlight-box')).toHaveCount(1)
  await page.getByTestId('reader-pdf-highlight-toggle').click()
  await expect(page.getByTestId('reader-pdf-highlight-box')).toHaveCount(0)
  await page.getByTestId('reader-pdf-highlight-toggle').click()
  await expect(page.getByTestId('reader-pdf-highlight-box')).toHaveCount(1)
  await expect(page.getByTestId('reader-pdf-page-indicator')).toContainText('/ 4')
  await page.getByTestId('reader-pdf-next-page').click()
  await expect(page.getByTestId('reader-pdf-page-indicator')).toHaveText('3 / 4')
  await expect(page.getByTestId('reader-pdf-highlight-box')).toHaveCount(0)
  await expect(page.getByTestId('reader-pdf-highlight-badge')).toHaveCount(0)
})

test('reader structured blocks can be pinned to a sticky top dock while scrolling the paper', async ({ page }) => {
  await openHarness(page, 'strict-quote')

  const figureShell = page.locator('.kb-md-figure-shell').first()
  await figureShell.hover()
  const pinBtn = figureShell.locator('[data-testid="reader-block-pin"][data-kb-reader-block-kind="figure"]')
  await expect(pinBtn).toBeVisible()
  await pinBtn.click()

  const pinnedDock = page.getByTestId('reader-pinned-dock')
  await expect(pinnedDock).toBeVisible()
  await expect(page.getByTestId('reader-pinned-body')).toBeVisible()

  await page.getByTestId('reader-pinned-collapse').click()
  await expect(page.getByTestId('reader-pinned-body')).toHaveCount(0)
  await page.getByTestId('reader-pinned-collapse').click()
  await expect(page.getByTestId('reader-pinned-body')).toBeVisible()

  await page.getByTestId('reader-pinned-jump').click()
  await page.getByTestId('reader-pinned-close').click()
  await expect(pinnedDock).toHaveCount(0)
})

test('local excerpt keeps bracket punctuation, individual links and a numbered section title together', async ({ page }) => {
  await openHarness(page, 'local-reference-group')
  const reader = page.getByTestId('reader-content')
  const marks = reader.locator('mark.kb-reader-inline-hit')
  await expect(marks).toHaveCount(3)
  await expect(marks).toHaveText(['Depth Mapping', '3.1. Setup', 'We measured the intensities [1, 2].'])
  const links = marks.locator('a.kb-cite-chip-sysb')
  await expect(links).toHaveText(['1', '2'])
  await links.nth(1).press('Enter')
  await expect(page.getByTestId('citation-popover')).toContainText('Single-pixel imaging via compressive sampling')
})

test('reader hovers inline references to preview local-library status and opens PDF highlight from selected text', async ({ page }) => {
  await page.route('**/api/references/bibliometrics', async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ bibliometrics_checked: true }) })
  })
  await page.route('**/api/references/citation-card-polish', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ citation_card_polish_status: 'disabled', citation_card_polish_checked: true }),
    })
  })
  const onePixelPng = Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9l9i8AAAAASUVORK5CYII=',
    'base64',
  )
  await page.route('**/api/figures/page-info**', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        available: true,
        page: 1,
        page_count: 4,
        pdf_name: 'Fixture Paper.pdf',
        image_url: '/api/figures/page-render?page=1',
        highlight_matched: true,
        highlight_boxes: [{ x: 0.14, y: 0.22, w: 0.68, h: 0.05 }],
      }),
    })
  })
  await page.route('**/api/figures/page-render**', async (route) => {
    await route.fulfill({ status: 200, contentType: 'image/png', body: onePixelPng })
  })

  await openHarness(page, 'citation-links')
  const cite2 = page.locator('[data-testid="reader-content"] .kb-cite-chip-sysb').nth(1)
  await expect(cite2).toHaveText('[2]')
  await cite2.hover()

  const popover = page.getByTestId('citation-popover')
  await expect(popover).toBeVisible()
  await expect(popover).toContainText('Single-pixel imaging via compressive sampling')
  await expect(popover.locator('.kb-cite-pop-action-primary')).toBeVisible()

  await openHarness(page, 'strict-quote')
  await selectText(page, 'Our method exploits neural radiance fields (NeRF) for snapshot compressed imaging.')

  const openPdfBtn = page.getByTestId('reader-selection-open-pdf')
  await expect(openPdfBtn).toBeVisible()
  await openPdfBtn.click()

  await expect(page.getByTestId('reader-block-inspector-modal')).toBeVisible()
  await expect(page.getByTestId('reader-pdf-highlight-box')).toHaveCount(1)
})

test('reader outline displays citation heat badges and toolbar syncs physical PDF page with quick jump', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 560 })
  await openHarness(page, 'evidence-nav')

  await page.getByTestId('reader-outline-toggle').click()
  await expect(page.getByTestId('reader-outline-panel')).toBeVisible()
  const heatBadges = page.getByTestId('reader-outline-citation-heat')
  await expect(heatBadges.first()).toBeVisible()
  expect(await heatBadges.count()).toBeGreaterThanOrEqual(2)

  const pageIndicator = page.getByTestId('reader-page-indicator')
  await expect(pageIndicator).toHaveText('P1 / 4')

  await pageIndicator.click()
  const jumpInput = page.getByTestId('reader-page-jump-input')
  await expect(jumpInput).toBeVisible()
  await jumpInput.fill('4')
  await page.getByTestId('reader-page-jump-go').click()

  await expect(pageIndicator).toHaveText('P4 / 4')
  const reader = page.getByTestId('reader-content')
  await expect.poll(async () => reader.evaluate((node) => (node as HTMLDivElement).scrollTop)).toBeGreaterThan(120)
})

test('a citation at the foot of a page keeps its page until the reader scrolls', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 940 })
  const doc = buildReaderRegressionDocResponse('strict-quote')
  const filler = Array.from({ length: 30 }, (_, i) => `Context paragraph ${i}.`).join('\n\n')
  const markdown = [
    '<!-- kb_page: 1 -->', filler, '<!-- kb_page: 2 -->', filler,
    '> SCI compresses a short video into one coded measurement.',
    '<!-- kb_page: 3 -->', filler,
  ].join('\n\n')
  const line = markdown.split('\n').findIndex(s => s.startsWith('> SCI')) + 1
  const quote = doc.blocks.find(block => block.block_id === 'quote-1')
  const blocks = [{ ...quote, line_start: line, line_end: line, page_start: 2, page_end: 2 }]
  await page.route('**/api/references/reader/doc', route => route.fulfill({
    json: { ...doc, markdown, blocks, anchors: blocks },
  }))
  await page.goto('/__reader_test__?scenario=strict-quote&useApiDoc=1')
  const root = page.getByTestId('reader-content')
  const indicator = page.getByTestId('reader-page-indicator')
  await expect(root.locator('.kb-reader-inline-hit')).toBeInViewport()
  await expect(root.locator('[data-kb-page-marker="3"]')).toBeInViewport()
  await root.evaluate(() => new Promise<void>(done => requestAnimationFrame(() => requestAnimationFrame(() => done()))))
  await expect(indicator).toHaveText('P2 / 3')
  await root.hover()
  await page.mouse.wheel(0, 90)
  await expect(indicator).toHaveText('P3 / 3')
})

test('physical page markers keep quote, toolbar and PDF in sync when block pages drift', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 560 })
  const doc = buildReaderRegressionDocResponse('strict-quote')
  const filler = (n: number) => Array.from({ length: 16 }, (_, i) => `Source page ${n} paragraph ${i}.`).join('\n\n')
  const markdown = [
    '<!-- kb_page: 1 -->', filler(1),
    '<!-- kb_page: 2 -->', doc.markdown,
    '<!-- kb_page: 3 -->', filler(3),
    '<!-- kb_page: 4 -->', filler(4),
  ].join('\n\n')
  await page.route('**/api/references/reader/doc', route => route.fulfill({ json: { ...doc, markdown } }))
  await page.route('**/api/figures/page-info**', route => {
    const params = new URL(route.request().url()).searchParams
    const p = Number(params.get('page'))
    const match = p === 2 && params.get('highlight_text')?.includes('SCI compresses')
    return route.fulfill({ json: {
      available: true, page: p, page_count: 4, source_id: doc.source_path,
      highlight_matched: Boolean(match), highlight_boxes: match ? [{ x: 0.2, y: 0.4, w: 0.6, h: 0.1 }] : [],
    } })
  })
  await page.route('**/api/figures/page-render**', route => route.fulfill({
    contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"/>',
  }))
  await page.goto('/__reader_test__?scenario=strict-quote&useApiDoc=1', { waitUntil: 'domcontentloaded' })
  await expect(page.locator('[data-kb-page-marker="2"]')).toHaveCount(1)
  await expect(page.locator('.kb-reader-inline-hit')).toContainText('SCI compresses')
  const indicator = page.getByTestId('reader-page-indicator')
  const root = page.getByTestId('reader-content')
  const marker = (n: number) => root.locator(`[data-kb-page-marker="${n}"]`)
  await expect(indicator).toHaveText('P2 / 4')
  await page.getByTestId('reader-view-mode-pdf').click()
  await expect(page.getByTestId('reader-inline-pdf-indicator')).toHaveText('P2 / 4')
  await expect(page.getByTestId('reader-inline-pdf-highlight-box')).toHaveCount(1)
  await page.getByTestId('reader-inline-pdf-next').click()
  await expect(page.getByTestId('reader-inline-pdf-indicator')).toHaveText('P3 / 4')
  await page.getByTestId('reader-view-mode-markdown').click()
  await expect(marker(3)).toBeInViewport()
  await expect(indicator).toHaveText('P3 / 4')
  await root.evaluate(node => { node.scrollTop = node.scrollHeight })
  await expect(indicator).toHaveText('P4 / 4')
  await indicator.click()
  await page.getByTestId('reader-page-jump-input').fill('2')
  await page.getByTestId('reader-page-jump-go').click()
  await expect(marker(2)).toBeInViewport()
  await expect(indicator).toHaveText('P2 / 4')
})

test('switching to PDF immediately after a distant citation opens its physical page', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 640 })
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  const doc = buildReaderRegressionDocResponse('strict-quote')
  const pages = Array.from({ length: 9 }, (_, i) => {
    const marker = `<!-- kb_page: ${i + 1} -->`
    const paragraphs = Array.from({ length: 30 }, (_, j) => `Reference paragraph ${j} on page ${i + 1}.`)
    return [marker, ...(i === 7 ? [doc.markdown] : paragraphs)].join('\n\n')
  })
  await page.route('**/api/references/reader/doc', route => route.fulfill({ json: { ...doc, markdown: pages.join('\n\n') } }))
  const requests: { page: number; snippet: string }[] = []
  await page.route('**/api/figures/page-info**', route => {
    const query = new URL(route.request().url()).searchParams
    const p = Number(query.get('page'))
    requests.push({ page: p, snippet: query.get('highlight_text') || '' })
    return route.fulfill({ json: {
      available: true, page: p, page_count: 9, source_id: doc.source_path,
      highlight_matched: p === 8, highlight_boxes: p === 8 ? [{ x: 0.2, y: 0.4, w: 0.6, h: 0.1 }] : [],
    } })
  })
  await page.route('**/api/figures/page-render**', route => route.fulfill({
    contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200"/>',
  }))
  await page.goto('/__reader_test__?scenario=strict-quote&useApiDoc=1&requestLocate=1', { waitUntil: 'domcontentloaded' })
  // Switch during the first few scroll frames, without waiting for a page number.
  await page.waitForFunction(() => document.querySelector('.kb-reader-inline-hit') && document.querySelector('.kb-reader-focus'))
  await page.evaluate(() => new Promise<void>(resolve => {
    requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
  }))
  await page.getByTestId('reader-view-mode-pdf').click()
  await expect.poll(() => requests.length).toBeGreaterThan(0)
  expect(requests[0]).toEqual({ page: 8, snippet: expect.stringContaining('SCI compresses') })
  await expect(page.getByTestId('reader-inline-pdf-indicator')).toHaveText('P8 / 9')
  await expect(page.getByTestId('reader-inline-pdf-highlight-box')).toHaveCount(1)
  await page.getByTestId('reader-inline-pdf-next').click()
  await expect(page.getByTestId('reader-inline-pdf-indicator')).toHaveText('P9 / 9')
  await page.getByTestId('reader-view-mode-markdown').click()
  await expect(page.getByTestId('reader-page-indicator')).toHaveText('P9 / 9')
})

test('the complete PDF passage keeps small table cells aligned at both resolutions', async ({ page }) => {
  await page.setViewportSize({ width: 1000, height: 650 })
  const boxes = Array.from({ length: 28 }, (_, i) => ({ x: 0.405, y: 0.1 + i * 0.0187, w: 0.0061, h: 0.0042 }))
  await page.route('**/api/figures/page-info**', route => route.fulfill({ json: {
    available: true, page: 1, page_count: 2, pdf_name: 'Example.pdf',
    highlight_match_kind: 'passage', highlight_matched: true, highlight_boxes: boxes,
  } }))
  await page.route('**/api/figures/page-render**', route => route.fulfill({
    contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="950" height="1350"/>',
  }))
  await openHarness(page, 'strict-quote')
  await page.getByTestId('reader-view-mode-pdf').click()
  const regions = page.getByTestId('reader-inline-pdf-highlight-box')
  const badge = page.getByTestId('reader-inline-pdf-highlight-badge')
  for (const hd of [false, true]) {
    if (hd) await page.getByTestId('reader-inline-pdf-zoom').click()
    await expect(badge).toContainText(/整段匹配|Full passage located/)
    await expect(regions).toHaveCount(boxes.length)
    await expect.poll(() => regions.evaluateAll((els, expected) => {
      const image = document.querySelector('[data-testid="reader-inline-pdf-image"]')?.getBoundingClientRect()
      if (!image?.height || !els.length) return Infinity
      return Math.max(...els.flatMap((el, i) => {
        const rect = el.getBoundingClientRect()
        const box = expected[i]
        return [rect.left - image.left - image.width * box.x, rect.top - image.top - image.height * box.y,
          rect.width - image.width * box.w, rect.height - image.height * box.h].map(Math.abs)
      }))
    }, boxes)).toBeLessThan(0.1)
    if (hd) {
      const edges = await page.getByTestId('reader-inline-pdf-image').evaluate((image) => {
        const stage = image.closest('.kb-reader-inline-pdf-stage')!
        const left = stage.getBoundingClientRect().left
        stage.scrollLeft = 0
        const start = image.getBoundingClientRect().left - left
        stage.scrollLeft = stage.scrollWidth
        const end = left + stage.clientWidth - image.getBoundingClientRect().right
        return { start, end, scrolled: stage.scrollLeft }
      })
      expect(edges.start).toBeGreaterThanOrEqual(-0.1)
      expect(edges.end).toBeGreaterThanOrEqual(-0.1)
      expect(edges.scrolled).toBeGreaterThan(0)
    }
  }
  await page.getByTestId('reader-inline-pdf-highlight-toggle').click()
  await expect(regions).toHaveCount(0)
})

test('repeated passages and missing PDF text do not suggest an exact location', async ({ page }) => {
  let kind = 'ambiguous'
  await page.route('**/api/figures/page-info**', route => route.fulfill({ json: {
    available: true, page: 1, page_count: 2, pdf_name: 'Example.pdf',
    highlight_match_kind: kind, highlight_matched: false, highlight_boxes: [],
  } }))
  await page.route('**/api/figures/page-render**', route => route.fulfill({
    contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="700"/>',
  }))
  await openHarness(page, 'strict-quote')
  await page.getByTestId('reader-view-mode-pdf').click()
  const badge = page.getByTestId('reader-inline-pdf-highlight-badge')
  await expect(badge).toContainText(/多处相同|Multiple matches/)
  await expect(page.getByTestId('reader-inline-pdf-highlight-toggle')).toHaveCount(0)
  await expect(page.getByTestId('reader-inline-pdf-highlight-box')).toHaveCount(0)
  kind = 'none'
  await page.getByTestId('reader-inline-pdf-zoom').click()
  await expect(badge).toContainText(/未找到匹配文字|No matching text/)
  await expect(page.getByTestId('reader-inline-pdf-image')).toBeVisible()
})

test('physical page markers allow scrolling and quick jump without indexed blocks', async ({ page }) => {
  const doc = buildReaderRegressionDocResponse('strict-quote')
  const markdown = ['<!-- kb_page: 1 -->', doc.markdown, '<!-- kb_page: 2 -->', 'Continuation.\n\n'.repeat(30)].join('\n\n')
  await page.route('**/api/references/reader/doc', route => route.fulfill({ json: { ...doc, markdown, blocks: [], anchors: [] } }))
  await page.goto('/__reader_test__?scenario=strict-quote&useApiDoc=1', { waitUntil: 'domcontentloaded' })
  await expect(page.locator('[data-kb-page-marker="2"]')).toHaveCount(1)
  const indicator = page.getByTestId('reader-page-indicator')
  await expect(indicator).toHaveText('P1 / 2')
  await indicator.click()
  await page.getByTestId('reader-page-jump-input').fill('2')
  await page.getByTestId('reader-page-jump-go').click()
  await expect(page.locator('[data-kb-page-marker="2"]')).toBeInViewport()
  await expect(indicator).toHaveText('P2 / 2')
  await page.getByTestId('reader-content').evaluate(node => { node.scrollTop = 0 })
  await expect(indicator).toHaveText('P1 / 2')
})

test('batch19 inspects full-size equations and tables and copies source data', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write'])
  await openHarness(page, 'strict-quote')
  for (const [selector, format] of [['.katex-display', 'LaTeX'], ['.kb-md-table-action-host', 'TSV']]) {
    const source = page.locator(selector).first()
    await source.hover()
    const host = selector === '.katex-display'
      ? page.locator('.kb-md-reader-block-shelf-tail').filter({ has: page.locator('[data-kb-reader-block-kind="equation"]') }).first()
      : source
    await host.getByTestId('reader-wide-open').click()
    const dialog = page.getByTestId('reader-wide')
    await expect(dialog).toBeVisible()
    await dialog.getByText(new RegExp(format)).click()
    const data = await page.evaluate(() => navigator.clipboard.readText())
    expect(data).toContain(format === 'TSV' ? '\t' : 'C')
    await page.keyboard.press('Escape')
    await expect(dialog).toHaveCount(0)
  }
})

test('batch19 reader history restores earlier evidence in reverse order', async ({ page }) => {
  await openHarness(page, 'evidence-nav')
  const position = page.getByTestId('reader-evidence-position')
  const back = page.getByTestId('reader-history-back')
  await expect(position).toHaveText('1 / 3')
  await page.getByTestId('reader-evidence-next').click()
  await expect(position).toHaveText('2 / 3')
  await page.getByTestId('reader-evidence-next').click()
  await expect(position).toHaveText('3 / 3')
  await back.click()
  await expect(position).toHaveText('2 / 3')
  await back.click()
  await expect(position).toHaveText('1 / 3')
  await expect(back).toHaveCount(0)
})

test('keyboard focus stays in a pinned citation and returns to its exact occurrence', async ({ page }) => {
  await openHarness(page, 'citation-links')
  const chips = page.locator('[data-testid="reader-content"] .kb-cite-chip-sysb')
  const source = chips.nth(2)
  await expect(source).toHaveAttribute('aria-haspopup', 'dialog')
  await source.focus()
  await source.press('Enter')
  const card = page.getByTestId('citation-popover')
  await expect(card).toHaveRole('dialog')
  await expect(card).toHaveAccessibleName(/.+/)
  await expect(card.locator('.kb-cite-pop-close')).toBeFocused()
  await expect(source).toHaveAttribute('aria-expanded', 'true')
  await expect(source).toHaveAttribute('aria-controls', String(await card.getAttribute('id')))
  const buttons = card.locator('button:visible:enabled, a[href]:visible')
  const first = buttons.first()
  const last = buttons.last()
  await last.focus()
  await page.keyboard.press('Tab')
  await expect(first).toBeFocused()
  await page.keyboard.press('Shift+Tab')
  await expect(last).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(card).toHaveCount(0)
  await expect(source).toBeFocused()
  await expect(source).not.toHaveAttribute('aria-expanded', 'true')
  await chips.first().hover()
  await expect(card).toBeVisible()
  await expect(card).toHaveRole('region')
  await expect(source).toBeFocused()
})

test('keyboard image preview cycles in both directions and restores the figure button', async ({ page }) => {
  await openHarness(page, 'duplicate-images')
  const opener = page.locator('.kb-md-image-button').first()
  await opener.focus()
  await opener.press('Enter')
  const dialog = page.locator('.kb-md-image-preview-backdrop')
  await expect(dialog).toHaveAccessibleName(/.+/)
  const close = dialog.locator('.kb-md-image-preview-close')
  await expect(close).toBeFocused()
  await page.keyboard.press('Tab')
  const fit = dialog.locator('.kb-md-image-preview-toggle button').first()
  await expect(fit).toBeFocused()
  await expect(fit).toHaveAttribute('aria-pressed', 'true')
  await page.keyboard.press('Shift+Tab')
  await expect(close).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(dialog).toHaveCount(0)
  await expect(opener).toBeFocused()
})

test('reader keeps repeated ordinals in separate main and supplementary bibliographies', async ({ page }) => {
  const doc = buildReaderRegressionDocResponse('citation-links')
  const [first, second] = doc.cite_details!
  const main = { ...first, reference_scope: 'main', reference_scope_line: 1 }
  const extraRaw = second.raw.replace('[2]', '[1]')
  const intro = [
    '# Citation Fixture', '', '<!-- kb_page: 1 -->', '## Results', 'The main camera is described in [1].',
    '', '## References', '', main.raw, '', '<!-- kb_page: 2 -->', '',
  ]
  const extra = {
    ...second, num: 1, display_num: 1, linked_nums: [1], anchor: 'kb-cite-reader-fixture-supplement_1-1',
    raw: extraRaw, cite_fmt: extraRaw, card_reference_entry: extraRaw,
    reference_scope: 'supplement_1', reference_scope_line: intro.length + 1,
  }
  const markdown = [...intro, '## Supplementary materials', '',
    'The supplemental camera uses [1]. Compare $x[1]$.', '', '## References', '', extraRaw].join('\n')
  await page.route('**/api/references/reader/doc', (route) => route.fulfill({
    json: { ...doc, markdown, cite_details: [main, extra], reference_cite_details: [main, extra] },
  }))
  await page.goto('/__reader_test__?scenario=citation-links&useApiDoc=1', { waitUntil: 'domcontentloaded' })
  const root = page.getByTestId('reader-content')
  const chips = root.locator('.kb-cite-chip-sysb')
  const entries = root.locator('.kb-md-reference-entry')
  await expect(chips).toHaveCount(2)
  await expect(entries).toHaveCount(2)
  await expect(chips.first()).toHaveAttribute('href', '#' + main.anchor)
  await expect(chips.last()).toHaveAttribute('href', '#' + extra.anchor)
  const popover = page.locator('.kb-cite-pop')
  for (const links of [chips, entries]) {
    for (const [i, title] of [first.title, second.title].entries()) {
      await links.nth(i).click()
      await expect(popover).toContainText(title)
      await expect(popover).not.toContainText(i ? first.title : second.title)
      await popover.locator('.kb-cite-pop-close').click()
      await expect(popover).toHaveCount(0)
    }
  }
})

test('reader stops linking at a supplement even when its citation records are unavailable', async ({ page }) => {
  const doc = buildReaderRegressionDocResponse('citation-links')
  const [first] = doc.cite_details!
  const intro = [
    '# Citation Fixture', '', '<!-- kb_page: 1 -->', '## Results', 'The main camera uses [1].',
    '', '## References', '', first.raw, '', '<!-- kb_page: 2 -->', '',
  ]
  const main = {
    ...first, reference_scope: 'main', reference_scope_line: 1, reference_next_scope_line: intro.length + 1,
  }
  const markdown = [...intro, '## Supplementary materials', '', 'The other camera uses [1].', '', '## References'].join('\n')
  await page.route('**/api/references/reader/doc', (route) => route.fulfill({
    json: { ...doc, markdown, cite_details: [main], reference_cite_details: [main] },
  }))
  await page.goto('/__reader_test__?scenario=citation-links&useApiDoc=1', { waitUntil: 'domcontentloaded' })
  const root = page.getByTestId('reader-content')
  await expect(root).toContainText('The other camera uses [1].')
  const chips = root.locator('.kb-cite-chip-sysb')
  await expect(chips).toHaveCount(1)
  await expect(chips.first()).toHaveAttribute('href', '#' + main.anchor)
  await expect(root.locator('p').filter({ hasText: 'The other camera' }).locator('a')).toHaveCount(0)
})
