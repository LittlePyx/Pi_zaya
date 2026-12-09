import { api, authFetch, responseError } from '../api/client'
import type { ResearchNoteSourceState } from '../api/chat'
import { safeFilename } from './researchNoteEvidenceHealth'

function filenameFromDisposition(header: string | null, fallback: string): string {
  const raw = String(header || '')
  const utf8Match = raw.match(/filename\*=UTF-8''([^;\s]+)/i)
  if (utf8Match?.[1]) {
    try {
      return decodeURIComponent(utf8Match[1])
    } catch {
      // fall through
    }
  }
  const asciiMatch = raw.match(/filename="?([^";]+)"?/i)
  return asciiMatch?.[1] || fallback
}

function triggerBlobDownload(blob: Blob, filename: string) {
  const href = URL.createObjectURL(blob)
  try {
    const anchor = document.createElement('a')
    anchor.href = href
    anchor.download = filename
    document.body.appendChild(anchor)
    anchor.click()
    anchor.remove()
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(href), 2000)
  }
}

export async function resolveResearchNoteExportMarkdown(body: {
  title: string
  content_markdown: string
  source_state: ResearchNoteSourceState
  include_sources_appendix: boolean
  locale: string
}): Promise<string> {
  if (!body.include_sources_appendix) {
    return body.content_markdown
  }
  const res = await api.post<{ markdown: string; citekey_count: number }>(
    '/api/chat/research-note/export-markdown',
    body,
  )
  return String(res?.markdown || body.content_markdown)
}

export async function downloadResearchNoteDocxWithAppendix(body: {
  title: string
  content_markdown: string
  source_state: ResearchNoteSourceState
  include_sources_appendix: boolean
  locale: string
}): Promise<void> {
  const response = await authFetch('/api/chat/research-note/export', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!response.ok) {
    throw await responseError(response)
  }
  const blob = await response.blob()
  const fallback = `${safeFilename(body.title, 'research-note')}.docx`
  const filename = filenameFromDisposition(response.headers.get('content-disposition'), fallback)
  triggerBlobDownload(blob, filename)
}

export async function downloadResearchNoteBibtex(body: {
  title: string
  source_state: ResearchNoteSourceState
}): Promise<{ filename: string; count: number }> {
  const response = await authFetch('/api/chat/research-note/export-bibtex', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!response.ok) {
    throw await responseError(response)
  }
  const blob = await response.blob()
  const fallback = `${safeFilename(body.title, 'research-note')}.bib`
  const filename = filenameFromDisposition(response.headers.get('content-disposition'), fallback)
  const count = Number(response.headers.get('x-kb-bibtex-count') || '0') || 0
  triggerBlobDownload(blob, filename)
  return { filename, count }
}
