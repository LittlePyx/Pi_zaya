import { expect, type Page } from '@playwright/test'

// Count the route component itself, not commits from children that should update.
export async function observePageRenders(page: Page, component: 'ChatPage' | 'LibraryPage') {
  await page.route('**/src/pages/' + component + '.tsx*', async (route) => {
    const response = await route.fetch()
    const body = await response.text()
    const signature = 'function ' + component + '() {'
    expect(body).toContain(signature)
    await route.fulfill({
      response,
      body: body.replace(signature, signature + '\n window.__pageRenders = (window.__pageRenders || 0) + 1;'),
    })
  })
}

export async function profilePageStream(page: Page, pageKind: 'chat' | 'library') {
  const result = await page.evaluate(async (kind) => {
    const target = window as Window & { __pageRenders?: number }
    const tick = () => new Promise<void>((done) => requestAnimationFrame(() => done()))
    const store = kind === 'chat'
      ? (await import('/src/stores/chatStore.ts')).useChatStore
      : (await import('/src/stores/libraryStore.ts')).useLibraryStore
    const patch = (index: number) => {
      if (kind === 'chat') {
        store.setState({generation: {
          sessionId: 'render-test', taskId: 'task', stage: 'answer', done: false,
          partial: 'Streaming marker ' + index,
        }})
      } else {
        store.setState({converting: true, progress: {
          total: 4, completed: 0, current: 'Conversion marker ' + index, activeCount: 1,
          activeTasks: [], curPageDone: index, curPageTotal: 20, runningPages: [index + 1],
          runningPageCount: 1, curPageMsg: '', conversionStage: 'converting', last: '',
        }})
      }
    }
    patch(0)
    for (let i = 0; i < 5; i++) await tick()
    const initial = target.__pageRenders ?? 0
    for (let i = 1; i <= 12; i++) {
      patch(i)
      await tick()
    }
    await tick()
    return { initial, renders: (target.__pageRenders ?? 0) - initial }
  }, pageKind)
  expect(result.initial).toBeGreaterThan(0)
  const marker = pageKind === 'chat' ? 'Streaming marker 12' : 'Conversion marker 12'
  await expect(page.locator('body')).toContainText(marker)
  // Permit an unrelated async hydration, but no page render per token or page.
  console.log(pageKind, 'route renders across 12 updates', result.renders)
  expect(result.renders).toBeLessThanOrEqual(4)
}
