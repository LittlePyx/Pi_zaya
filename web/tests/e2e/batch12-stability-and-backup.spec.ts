import { expect, test } from '@playwright/test'
import {
  installAppShellMocks,
  installEmptyCitationShelfMock,
  installIdleReferenceMocks,
} from './mockAppShell'

test('streaming math stabilizer prevents unclosed KaTeX flicker and workspace safe backup downloads cleanly', async ({ page }) => {
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  await installAppShellMocks(page)

  await page.route('**/api/retrieval/local-semantic/status', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ state: 'not_installed', available: false }),
    })
  })

  let backupRequested = false
  let compactRequested = false
  let compacted = false
  await page.route('**/api/settings/storage-stats', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(
        compacted
          ? {
              total_disk_bytes: 420 * 1024 * 1024,
              total_reclaimable_bytes: 0,
              total_ephemeral_cache_bytes: 0,
              databases: {},
            }
          : {
              total_disk_bytes: 1028 * 1024 * 1024,
              total_reclaimable_bytes: 4 * 1024 * 1024,
              total_ephemeral_cache_bytes: 412 * 1024 * 1024,
              databases: {},
            },
      ),
    })
  })
  await page.route('**/api/settings/storage-compact', async (route) => {
    compactRequested = true
    compacted = true
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ok: true,
        status: 'compacted',
        reclaimed_bytes: 416 * 1024 * 1024,
        items: [],
      }),
    })
  })
  await page.route('**/api/settings/workspace-backup*', async (route) => {
    backupRequested = true
    await route.fulfill({
      status: 200,
      headers: {
        'Content-Type': 'application/zip',
        'Content-Disposition': 'attachment; filename="Pi_zaya-workspace-backup-20261210-120000.zip"',
        'Access-Control-Expose-Headers': 'Content-Disposition',
      },
      body: Buffer.from('PK\x03\x04mockzip'),
    })
  })

  await page.goto('/')

  // 1. Verify streaming math stabilizer & pre-upload PDF validator directly in browser runtime
  const runtimeChecks = await page.evaluate(async () => {
    const { stabilizeStreamingMarkdownMath } = await import('/src/components/chat/streamingMathStabilizer.ts')
    const { validateLibraryPdfFile } = await import('/src/pages/library/uploadPdfValidation.ts')

    const unclosedDisplay = stabilizeStreamingMarkdownMath('Measurement model:\n$$\n\\mathbf{y} = \\boldsymbol{\\Phi}_{i,j} \\mathbf{x}')
    const closedDisplay = stabilizeStreamingMarkdownMath('Measurement model:\n$$\n\\mathbf{y} = \\boldsymbol{\\Phi} \\mathbf{x}\n$$')
    const unclosedInline = stabilizeStreamingMarkdownMath('Where transmittance $T(t) = \\exp(-\\int_0^t \\sigma')
    const currencyLine = stabilizeStreamingMarkdownMath('Low-cost detector under $100 budget in infrared.')

    const validPdfBytes = new TextEncoder().encode(`%PDF-1.7\n${'1 0 obj << /Type /Page >> endobj\n'.repeat(6)}startxref\n120\n%%EOF\n`)
    const truncatedPdfBytes = new TextEncoder().encode(`%PDF-1.7\n${'corrupted stream bytes without trailer '.repeat(6)}`)
    const nonPdfBytes = new TextEncoder().encode('<html>not a pdf</html>')

    const validCheck = await validateLibraryPdfFile(new File([validPdfBytes], 'valid.pdf', { type: 'application/pdf' }))
    const truncatedCheck = await validateLibraryPdfFile(new File([truncatedPdfBytes], 'truncated.pdf', { type: 'application/pdf' }))
    const nonPdfCheck = await validateLibraryPdfFile(new File([nonPdfBytes], 'fake.pdf', { type: 'application/pdf' }))

    return {
      unclosedDisplay,
      closedDisplay,
      unclosedInline,
      currencyLine,
      validCheck,
      truncatedCheck,
      nonPdfCheck,
    }
  })

  expect(runtimeChecks.unclosedDisplay).toContain('```latex')
  expect(runtimeChecks.unclosedDisplay).not.toContain('$$')
  expect(runtimeChecks.closedDisplay).toBe('Measurement model:\n$$\n\\mathbf{y} = \\boldsymbol{\\Phi} \\mathbf{x}\n$$')
  expect(runtimeChecks.unclosedInline).toBe('Where transmittance `$T(t) = \\exp(-\\int_0^t \\sigma`')
  expect(runtimeChecks.currencyLine).toBe('Low-cost detector under $100 budget in infrared.')

  expect(runtimeChecks.validCheck).toEqual({ ok: true })
  expect(runtimeChecks.truncatedCheck).toEqual({ ok: false, reason: 'corrupted_pdf' })
  expect(runtimeChecks.nonPdfCheck).toEqual({ ok: false, reason: 'not_pdf' })

  // 2. Verify 1-click storage cache compaction & workspace safe backup export in SettingsDrawer
  await page.getByLabel(/Open settings|打开设置/i).click()
  await page.locator('details.kb-settings-advanced > summary').click()
  const compactBtn = page.getByTestId('settings-compact-storage-cache')
  await expect(compactBtn).toBeVisible()
  await compactBtn.click()
  await expect.poll(() => compactRequested).toBe(true)

  const exportBtn = page.getByTestId('settings-export-workspace-backup')
  await expect(exportBtn).toBeVisible()

  const downloadPromise = page.waitForEvent('download')
  await exportBtn.click()
  const download = await downloadPromise
  expect(backupRequested).toBe(true)
  expect(download.suggestedFilename()).toBe('Pi_zaya-workspace-backup-20261210-120000.zip')
})
