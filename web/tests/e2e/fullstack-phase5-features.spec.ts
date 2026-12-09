import { expect, test, type Route } from '@playwright/test'
import {
  installAppShellMocks,
  installEmptyCitationShelfMock,
  installIdleReferenceMocks,
} from './mockAppShell'

async function fulfillJson(route: Route, body: unknown, status = 200) {
  await route.fulfill({
    status,
    contentType: 'application/json',
    body: JSON.stringify(body),
  })
}

function buildSettingsPayload(opts: {
  uiLocale?: 'zh' | 'en'
  hasTextApiKey?: boolean
  hasVisionApiKey?: boolean
} = {}) {
  const uiLocale = opts.uiLocale || 'en'
  const hasText = opts.hasTextApiKey ?? true
  const hasVision = opts.hasVisionApiKey ?? false
  return {
    has_api_key: hasText,
    has_text_api_key: hasText,
    has_vision_api_key: hasVision,
    vision_uses_text_fallback: !hasVision,
    model: 'qwen-plus',
    base_url: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    text_model: 'qwen-plus',
    text_base_url: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    connection: {
      text: { has_api_key: hasText, base_url: 'https://dashscope.aliyuncs.com/compatible-mode/v1', model: 'qwen-plus' },
      vision: { has_api_key: hasVision, base_url: '', model: 'qwen-vl-plus', uses_text_fallback: !hasVision },
      auto_route: hasText && hasVision,
    },
    prefs: {
      pdf_dir: 'F:\\kb\\pdfs',
      md_dir: 'F:\\kb\\md',
      ui_locale: uiLocale,
      refs_card_locale: 'auto',
      theme: 'light',
      top_k: 6,
      temperature: 0.2,
      max_tokens: 1200,
      deep_read: false,
      show_context: false,
      answer_contract_v1: true,
      answer_depth: 'auto',
      answer_output_mode: 'auto',
    },
    readiness: {
      providers: {
        text: {
          target: 'text',
          has_api_key: hasText,
          base_url: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
          model: 'qwen-plus',
          status: hasText ? 'ok' : 'missing',
          severity: hasText ? 'ok' : 'error',
          reason: hasText ? 'ready' : 'missing_api_key',
        },
        vision: {
          target: 'vision',
          has_api_key: hasVision,
          base_url: '',
          model: 'qwen-vl-plus',
          status: hasVision ? 'ok' : 'fallback',
          severity: hasVision ? 'ok' : 'warning',
          reason: hasVision ? 'ready' : 'fallback_to_text',
        },
      },
      overall: { status: hasText ? 'ok' : 'missing', reason: hasText ? 'ready' : 'missing_api_key', target: hasText ? '' : 'text' },
    },
  }
}

test('library upload workbench warns on complex academic layout without vision model and opens vision settings', async ({ page }) => {
  await installAppShellMocks(page)
  await installEmptyCitationShelfMock(page, { scopeId: '__default__', projectId: null })
  await installIdleReferenceMocks(page)

  await page.route('**/api/settings', async (route) => {
    await fulfillJson(route, buildSettingsPayload({ uiLocale: 'en', hasTextApiKey: true, hasVisionApiKey: false }))
  })
  await page.route('**/api/library/files**', async (route) => {
    await fulfillJson(route, {
      items: [],
      counts: {
        total_view: 0,
        total_all: 0,
        pending: 0,
        converted: 0,
        queued: 0,
        running: 0,
        reconverting: 0,
        quality_review: 0,
        quality_ready: 0,
        index_ready: 0,
        index_quality_blocked: 0,
      },
      truncated: false,
      scope: '200',
      queue: { running: false, active_count: 0, active_tasks: [], current: '', done: 0, total: 0 },
    })
  })
  await page.route('**/api/library/quality/overview**', async (route) => {
    await fulfillJson(route, {
      ok: true,
      status: 'ready',
      summary: {
        total_view: 0,
        total_all: 0,
        converted: 0,
        pending: 0,
        queued: 0,
        running: 0,
        assessed: 0,
        good: 0,
        review: 0,
        unknown: 0,
        avg_score: 0,
      },
      top_issues: [],
      recommended: [],
      domains: {},
      failure_cases: [],
      queue: { running: false, active_count: 0, active_tasks: [], current: '', done: 0, total: 0 },
      scope: 'all',
      truncated: false,
    })
  })
  await page.route('**/api/library/upload/inspect', async (route) => {
    await fulfillJson(route, {
      duplicate: false,
      sha1: 'sha1-complex-paper',
      suggested_stem: 'NatPhoton-2024-TwoColDenseMath',
      suggested_name: 'NatPhoton-2024-TwoColDenseMath.pdf',
      display_full_name: 'Nature Photonics - 2024 - Two Column Dense Math Paper.pdf',
      meta: { match_method: 'heuristic', year_source: 'header' },
      layout_complexity: {
        sampled_pages: 4,
        total_pages: 10,
        multi_column_pages: 4,
        math_signal_pages: 3,
        figure_or_table_pages: 2,
        scanned_low_text_pages: 0,
        complexity_level: 'high',
        recommend_vision_llm: true,
        reasons: ['multi_column', 'dense_math'],
        vision_configured: false,
      },
    })
  })

  await page.goto('/library')
  const fileInput = page.locator('.kb-lib-upload-dropzone input[type="file"]')
  await fileInput.setInputFiles({
    name: 'TwoColDenseMath.pdf',
    mimeType: 'application/pdf',
    buffer: Buffer.from('%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n'),
  })

  const complexityTag = page.getByTestId('upload-draft-complexity-tag')
  await expect(complexityTag).toBeVisible()
  await expect(complexityTag).toContainText('Multi-column')
  await expect(complexityTag).toContainText('Dense equations')

  const warningBanner = page.getByTestId('upload-draft-vision-warning')
  await expect(warningBanner).toBeVisible()
  await expect(warningBanner).toContainText('no dedicated vision model is configured')

  await page.getByTestId('upload-draft-configure-vision-btn').click()
  await expect(page.locator('.ant-drawer-open')).toBeVisible()
})

test('research notes citekey appendix checkbox exports markdown with synchronized @citekey appendix', async ({ page }) => {
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)
  await installAppShellMocks(page)

  const markdownExportPayloads: Array<Record<string, unknown>> = []
  const noteRecord = {
    id: 'note-citekey-1',
    project_id: null,
    source_conv_id: null,
    title: 'Citekey Appendix Note',
    content_markdown: '## Observation\n\nSingle-photon PSNR reaches 34.80 dB.',
    source_state: {
      version: 1,
      links: [
        {
          kind: 'source',
          label: 'Wang 2023',
          source_path: 'db/NatCommun-2023-Transformer.en.md',
          source_name: 'NatCommun-2023-Transformer.pdf',
          evidence_quote: 'Single-photon PSNR reaches 34.80 dB.',
          block_id: 'blk-1',
        },
      ],
    },
    tags: ['SPAD'],
    pinned: false,
    archived: false,
    revision: 1,
    created_at: 100,
    updated_at: 120,
  }

  await page.route('**/api/settings', async (route) => {
    await fulfillJson(route, buildSettingsPayload({ uiLocale: 'en', hasTextApiKey: true }))
  })
  await page.route('**/api/chat/research-notes**', async (route) => {
    const request = route.request()
    const url = new URL(request.url())
    if (url.pathname.endsWith('/evidence-maintenance')) {
      await fulfillJson(route, { ok: true, checked: 0, updated: 0, items: [] })
      return
    }
    if (request.method() === 'GET' && url.pathname === '/api/chat/research-notes') {
      await fulfillJson(route, [{ ...noteRecord, content_markdown: '' }])
      return
    }
    if (request.method() === 'GET' && url.pathname === '/api/chat/research-notes/note-citekey-1') {
      await fulfillJson(route, noteRecord)
      return
    }
    await fulfillJson(route, {})
  })
  await page.route('**/api/chat/research-note/evidence-context', async (route) => {
    await fulfillJson(route, { status: 'unavailable', reason: 'converted_markdown_missing' })
  })
  await page.route('**/api/chat/research-note/export-markdown', async (route) => {
    const jsonBody = (route.request().postDataJSON() || {}) as Record<string, unknown>
    markdownExportPayloads.push(jsonBody)
    await fulfillJson(route, {
      markdown: '## Observation\n\nSingle-photon PSNR reaches 34.80 dB.\n\n---\n\n## Linked Sources & Citekey Evidence Index\n\n- **`[@wang_2023_transformer]`** **NatCommun-2023-Transformer**',
      citekey_count: 1,
    })
  })

  await page.goto('/notes')
  const appendixCheckbox = page.getByTestId('research-note-include-citekey-appendix')
  await expect(appendixCheckbox).toBeVisible()
  await appendixCheckbox.click()

  await page.getByRole('button', { name: /Export Markdown/i }).click()
  await expect.poll(() => markdownExportPayloads.length).toBe(1)
  expect(markdownExportPayloads[0]?.include_sources_appendix).toBe(true)
})

test('zero-key local evidence button retrieves grounded library excerpts without API key while primary send opens settings', async ({ page }) => {
  await installIdleReferenceMocks(page)
  await installEmptyCitationShelfMock(page)

  const storedMessages: Array<Record<string, unknown>> = []
  let localEvidenceTurnCalls = 0

  await installAppShellMocks(page, {
    rootConversations: [
      { id: 'conv-local-1', title: 'Local Retrieval Session', created_at: 100, updated_at: 200, project_id: null },
    ],
  })

  await page.route('**/api/settings', async (route) => {
    await fulfillJson(route, buildSettingsPayload({ uiLocale: 'en', hasTextApiKey: false, hasVisionApiKey: false }))
  })
  await page.route('**/api/retrieval/local-semantic/status', async (route) => {
    await fulfillJson(route, { state: 'not_installed', available: false })
  })
  await page.route('**/api/conversations/conv-local-1**', async (route) => {
    const url = route.request().url()
    if (url.includes('/local-evidence-turn')) {
      localEvidenceTurnCalls += 1
      const body = (route.request().postDataJSON() || {}) as Record<string, unknown>
      const prompt = String(body.prompt || '')
      storedMessages.push(
        { id: 101, conv_id: 'conv-local-1', role: 'user', content: prompt, created_at: 210 },
        {
          id: 102,
          conv_id: 'conv-local-1',
          role: 'assistant',
          content: '## Evidence\n- **PaperAlpha** (Results) — Poisson reconstruction reaches 34.80 dB PSNR [1].',
          created_at: 211,
          meta: {
            local_evidence_only: true,
            agent_source_summary: {
              kind: 'local_kb',
              label_key: 'agent_trace_source_local_only',
              label: 'Local KB',
              should_show: true,
            },
          },
        },
      )
      await fulfillJson(route, {
        conversation_id: 'conv-local-1',
        user_message_id: 101,
        assistant_message_id: 102,
        answer: '## Evidence\n- **PaperAlpha** (Results) — Poisson reconstruction reaches 34.80 dB PSNR [1].',
        agent_trace: {},
        agent_source_summary: { kind: 'local_kb', should_show: true },
        hit_count: 1,
      })
      return
    }
    if (url.includes('/messages_page')) {
      await fulfillJson(route, {
        messages: storedMessages,
        has_more_before: false,
        oldest_loaded_id: storedMessages[0]?.id ?? null,
        total_count: storedMessages.length,
      })
      return
    }
    if (url.includes('/refs') || url.includes('/reader-state') || url.includes('/research-state')) {
      await fulfillJson(route, {})
      return
    }
    await fulfillJson(route, { id: 'conv-local-1', title: 'Local Retrieval Session', created_at: 100, updated_at: 200 })
  })

  await page.goto('/?conversation=conv-local-1')
  const localBtn = page.getByTestId('chat-local-evidence-only-btn')
  await expect(localBtn).toBeVisible()
  await expect(localBtn).toContainText('Local Evidence Only')

  const composer = page.locator('textarea.kb-chat-textarea')
  await composer.fill('What PSNR does Poisson reconstruction reach?')
  await localBtn.click()

  await expect.poll(() => localEvidenceTurnCalls).toBe(1)
  await expect(page.getByText('Poisson reconstruction reaches 34.80 dB PSNR')).toBeVisible()
  await expect(page.locator('.ant-drawer-open')).toHaveCount(0)
})

test('agent trace quality gate translates snake_case codes into researcher-friendly text when labels are supplied', async ({ page }) => {
  await page.goto('/__message_list_test__?scenario=agent-trace-clean-answer')
  const result = await page.evaluate(async () => {
    const { buildAgentTraceQualityGateTitle } = await import('/src/components/chat/agentTraceQualityGate.ts')
    const { S: zh } = await import('/src/i18n/zh.ts')
    const { S: en } = await import('/src/i18n/en.ts')
    return {
      raw: buildAgentTraceQualityGateTitle({
        reasons: ['missing_local_citation', 'unsupported_local_claim'],
        warnings: ['trace_debug_removed'],
      }),
      zhTitle: buildAgentTraceQualityGateTitle({
        reasons: ['missing_local_citation', 'unsupported_local_claim'],
        warnings: ['trace_debug_removed'],
        labels: zh,
      }),
      enTitle: buildAgentTraceQualityGateTitle({
        reasons: ['missing_local_citation', 'custom freeform note'],
        warnings: ['trace_debug_removed'],
        labels: en,
      }),
    }
  })

  expect(result.raw).toBe('missing_local_citation / unsupported_local_claim / trace_debug_removed')
  expect(result.zhTitle).toBe('部分本地结论未标注引用角标 / 部分结论超出已检出原文片段支持范围 / 已自动清理内部调试文本')
  expect(result.enTitle).toBe('Some local claims lacked citation markers / custom freeform note / Internal trace text automatically stripped')
})
