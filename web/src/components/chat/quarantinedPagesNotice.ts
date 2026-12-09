import type { Message } from '../../api/chat'
import { getMessageAgentSourceSummary, getMessageAgentTrace } from './messageTraceUtils'

export interface ExcludedPageSourceItem {
  source_name: string
  source_path: string
  excluded_pages: number[]
}

function normalizeExcludedPages(raw: unknown): number[] {
  if (!Array.isArray(raw)) return []
  const seen = new Set<number>()
  for (const item of raw) {
    const n = Number(item)
    if (Number.isInteger(n) && n > 0) {
      seen.add(n)
    }
  }
  return Array.from(seen).sort((a, b) => a - b)
}

function parseExcludedPageSourceList(raw: unknown): ExcludedPageSourceItem[] {
  if (!Array.isArray(raw)) return []
  const out: ExcludedPageSourceItem[] = []
  const seen = new Set<string>()
  for (const entry of raw) {
    if (!entry || typeof entry !== 'object') continue
    const record = entry as Record<string, unknown>
    const sourcePath = String(record.source_path || '').trim()
    const sourceName = String(record.source_name || '').trim() || sourcePath
    const key = (sourcePath || sourceName).toLowerCase()
    const pages = normalizeExcludedPages(record.excluded_pages)
    if (!key || seen.has(key) || pages.length === 0) continue
    seen.add(key)
    out.push({
      source_name: sourceName,
      source_path: sourcePath,
      excluded_pages: pages,
    })
  }
  return out
}

export function extractMessageExcludedPageSources(message: Message): ExcludedPageSourceItem[] {
  const summary = getMessageAgentSourceSummary(message)
  if (summary && Array.isArray(summary.excluded_page_sources)) {
    const fromSummary = parseExcludedPageSourceList(summary.excluded_page_sources)
    if (fromSummary.length > 0) return fromSummary
  }
  const trace = getMessageAgentTrace(message)
  const context = trace && typeof trace.context === 'object' && trace.context
    ? (trace.context as Record<string, unknown>)
    : null
  if (context && Array.isArray(context.excluded_page_sources)) {
    return parseExcludedPageSourceList(context.excluded_page_sources)
  }
  const rawMeta = message.meta && typeof message.meta === 'object'
    ? (message.meta as Record<string, unknown>)
    : null
  if (rawMeta && Array.isArray(rawMeta.excluded_page_sources)) {
    return parseExcludedPageSourceList(rawMeta.excluded_page_sources)
  }
  return []
}

export function formatPageRangeSummary(pages: number[]): string {
  if (pages.length === 0) return ''
  if (pages.length <= 6) return pages.join(', ')
  return `${pages.slice(0, 6).join(', ')} (+${pages.length - 6})`
}
