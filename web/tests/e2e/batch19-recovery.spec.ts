import { expect, test } from '@playwright/test'
import { installAppShellMocks, installEmptyCitationShelfMock, installIdleReferenceMocks } from './mockAppShell'

test('batch19 retries a timed out question as a scoped local evidence turn', async ({ page }) => {
  const id = 'batch19-timeout'
  const prompt = 'Describe the calibration procedure'
  await installAppShellMocks(page, {
    rootConversations: [{ id, title: prompt, project_id: null, created_at: 1, updated_at: 2 }],
  })
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  await page.route('**/api/conversations/batch19-timeout/messages**', route => route.fulfill({
    json: { messages: [
      { id: 1, role: 'user', content: prompt, created_at: 1 },
      { id: 2, role: 'assistant', content: 'Model request timed out.', created_at: 2 },
    ], has_more_before: false },
  }))
  let local
  await page.route('**/local-evidence-turn', route => {
    local = route.request().postDataJSON()
    return route.fulfill({ json: { conversation_id: id, answer: 'Source passage [1]' } })
  })
  await page.goto('/?conversation=' + id)
  const recovery = page.getByTestId('model-recovery')
  await expect(recovery).toContainText(/超时|timed out/)
  await expect(page.getByTestId('model-recovery-retry')).toBeVisible()
  const attempted: string[] = []
  await page.route('**/api/generate', route => {
    attempted.push(route.request().url())
    return route.abort()
  })
  await page.getByTestId('model-recovery-retry').click()
  await expect(page.locator('body')).toContainText(/无法确认原问题|original question or scope could not be verified/)
  expect(attempted).toEqual([])
  await recovery.getByRole('button', { name: /免 Key|Search locally/ }).click()
  await expect.poll(() => local).toMatchObject({ prompt, query_scope: 'library' })
})

test('batch19 flags a possible version without blocking a separate import', async ({ page }) => {
  await installAppShellMocks(page)
  await installIdleReferenceMocks(page)
  await page.route('**/api/library/upload/inspect', route => route.fulfill({
    json: { duplicate: false, suggested_stem: 'Revision', display_full_name: 'Revision.pdf',
      local_doi: '10.1234/rev', possible_duplicates: [{ name: 'Preprint.pdf', signals: ['title', 'paragraph'] }] },
  }))
  await page.goto('/library')
  await page.locator('input[type="file"]').setInputFiles({
    name: 'Revision.pdf', mimeType: 'application/pdf',
    buffer: Buffer.from('%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n'),
  })
  await expect(page.getByTestId('possible-duplicate')).toContainText('Preprint.pdf')
  await expect(page.getByTestId('possible-duplicate').getByRole('button')).toBeEnabled()
  await expect(page.getByText('DOI 10.1234/rev')).toBeVisible()
})

test('batch19 batch rebind submits selected note revisions and preserves ambiguous text', async ({ page }) => {
  await installAppShellMocks(page)
  const notes = ['a', 'b'].map((id, i) => ({
    id, title: 'Evidence ' + id, content_markdown: 'Original ' + id, project_id: null, tags: [],
    pinned: false, archived: false, revision: i + 3, created_at: 1, updated_at: i + 2,
    source_state: { version: 1, links: [{ kind: 'source', label: 'Optics', source_name: 'Optics',
      source_path: 'optics.en.md', evidence_quote: 'The original source sentence.', page_start: 1 }] },
  }))
  const calls: number[] = []
  let deletedId = ''
  await page.route('**/api/chat/research-notes**', route => {
    const { pathname: path, searchParams } = new URL(route.request().url())
    const note = notes.find(n => path.split('/').includes(n.id))
    if (note?.id === deletedId) return route.fulfill({ status: 404, json: { detail: 'missing' } })
    if (note && path.endsWith('/evidence-health')) {
      calls.push(route.request().postDataJSON().expected_revision)
      return route.fulfill({ json: { note, items: [], summary: { total: 1, created: 0, skipped: 1, failed: 0, reasons: { candidate: 1 } } } })
    }
    const query = searchParams.get('query') || ''
    return route.fulfill({ json: note || notes.filter(n => n.title.includes(query)) })
  })
  await page.goto('/notes')
  // Opening the active note refreshes its evidence and sorts the list by date.
  await expect(page.locator('.kb-notes-editor-body textarea')).toHaveValue(/Original [ab]/)
  for (const { id } of notes) {
    await page.getByTestId('workspace-note-' + id).getByRole('checkbox').check()
  }
  await expect(page.locator('.kb-notes-directory').getByRole('checkbox', { checked: true })).toHaveCount(2)
  calls.length = 0
  await page.getByTestId('notes-rebind').click()
  await expect.poll(() => calls.slice().sort()).toEqual([3, 4])
  await expect(page.locator('.kb-notes-editor-body textarea')).toHaveValue(/Original [ab]/)
  const diagBtn = page.getByTestId('notes-rebind-diagnostics-trigger')
  await expect(diagBtn).toContainText('2')
  await diagBtn.click()
  await expect(page.getByTestId('notes-rebind-diagnostics-list')).toContainText('Evidence a')
  await diagBtn.click()
  const editor = page.locator('.kb-notes-editor-body textarea')
  const current = (await editor.inputValue()).slice(-1)
  const hidden = current === 'a' ? 'b' : 'a'
  const search = page.locator('.kb-notes-directory input[placeholder]').first()
  await search.fill('Evidence ' + current)
  await expect(page.getByTestId('workspace-note-' + hidden)).toHaveCount(0)
  await diagBtn.click()
  await page.getByRole('button', { name: new RegExp('(View|查看) Evidence ' + hidden) }).click()
  await expect(editor).toHaveValue('Original ' + hidden)
  await expect(search).toHaveValue('Evidence ' + current)
  await expect(page.getByTestId('workspace-note-' + hidden)).toHaveCount(0)
  deletedId = current
  await diagBtn.click()
  await page.getByRole('button', { name: new RegExp('(View|查看) Evidence ' + current) }).click()
  await expect(page.locator('body')).toContainText(/这篇笔记已不可用|This note is no longer available/)
  await expect(editor).toHaveValue('Original ' + hidden)
})
