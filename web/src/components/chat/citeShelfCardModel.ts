import type { useT } from '../../i18n'
import {
  citationCardView,
  citationDisplay,
  cleanCitationDisplayText,
  type CiteShelfItem,
} from './citationState'
import {
  basenameFromPath,
  normalizeTitle,
  type ShelfCardPresentation,
  type ShelfCardSurface,
} from './citeShelfDisplay'
import { shelfItemHasUsableLibraryFullText } from './citeShelfRuntime'

export function splitSummary(text: string): string[] {
  const normalized = String(text || '').replace(/\s+/g, ' ').trim()
  if (!normalized) return []
  const sentences = normalized
    .split(/(?<=[\u3002\uff01\uff1f!?；;])\s*/)
    .map((item) => item.trim())
    .filter(Boolean)
  if (sentences.length >= 2) return sentences.slice(0, 4)

  if (normalized.length <= 100) return [normalized]
  const chunks: string[] = []
  let current = ''
  const parts = normalized
    .split(/(?<=[\uff0c,])\s*/)
    .map((item) => item.trim())
    .filter(Boolean)
  for (const part of parts) {
    if ((current + part).length > 56 && current) {
      chunks.push(current.trim())
      current = part
    } else {
      current += part
    }
  }
  if (current.trim()) chunks.push(current.trim())
  return (chunks.length > 0 ? chunks : [normalized]).slice(0, 4)
}

export function compactCardText(value: string, limit = 220): string {
  const text = cleanCitationDisplayText(value).replace(/\s+/g, ' ').trim()
  if (!text) return ''
  if (text.length <= limit) return text
  return `${text.slice(0, Math.max(0, limit - 1)).trimEnd()}...`
}

export function headingTail(value: string): string {
  const parts = String(value || '')
    .split('/')
    .map((part) => cleanCitationDisplayText(part))
    .filter(Boolean)
  return parts[parts.length - 1] || ''
}

export function readerSurfaceFromAnchor(item: CiteShelfItem, shelfKind: string): ShelfCardSurface {
  if (shelfKind === 'reference') return 'reference'
  if (shelfKind === 'excerpt') return 'excerpt'
  if (shelfKind !== 'reader_selection') return 'citation'
  const anchorKind = String(item.anchorKind || '').trim().toLowerCase()
  if (anchorKind === 'figure' || anchorKind === 'table' || anchorKind === 'equation') return anchorKind
  return 'selection'
}

function surfaceLabel(
  S: ReturnType<typeof useT>,
  surface: ShelfCardSurface,
  shelfKindText: string,
): string {
  if (surface === 'figure') return S.cite_anchor_figure || S.locate_badge_fig || 'Figure'
  if (surface === 'table') return S.cite_anchor_table || 'Table'
  if (surface === 'equation') return S.cite_anchor_equation || S.locate_badge_eq || 'Equation'
  if (surface === 'selection') return S.shelf_type_reader_selection || shelfKindText
  if (surface === 'reference') return S.shelf_type_reference || shelfKindText
  if (surface === 'excerpt') return S.shelf_type_excerpt || shelfKindText
  return S.shelf_type_citation || shelfKindText
}

function readerBlockTitle(
  S: ReturnType<typeof useT>,
  surface: ShelfCardSurface,
  excerpt: string,
  item: CiteShelfItem,
  fallbackTitle: string,
  shelfKindText: string,
): string {
  const label = surfaceLabel(S, surface, shelfKindText)
  if (surface === 'equation') {
    const heading = headingTail(item.headingPath || item.locationLabel || '')
    return heading ? `${label} / ${heading}` : label
  }
  const text = compactCardText(excerpt || item.evidenceQuote || item.raw || '', surface === 'table' ? 92 : 118)
  if (text) return text
  const heading = headingTail(item.headingPath || item.locationLabel || '')
  if (heading) return `${label} / ${heading}`
  return fallbackTitle || label
}

export function buildShelfCardPresentation(
  S: ReturnType<typeof useT>,
  item: CiteShelfItem,
  opts: {
    cardView: ReturnType<typeof citationCardView>
    display: ReturnType<typeof citationDisplay>
    shelfKind: string
    shelfKindText: string
    rawSourceLabel: string
    itemLocationLabel: string
    shelfExcerpt: string
    shelfExcerptLabel: string
  },
): ShelfCardPresentation {
  const surface = readerSurfaceFromAnchor(item, opts.shelfKind)
  const isReaderBlock = surface === 'figure' || surface === 'table' || surface === 'equation' || surface === 'selection'
  const fallbackTitle = cleanCitationDisplayText(String(opts.cardView.header.title || opts.display.main || item.main || item.title || '')).trim()
  const contractEvidence = item.cardView && !isReaderBlock
    ? opts.cardView.sections.find((section) => (
      ['evidence', 'reference', 'context_summary', 'support'].includes(String(section.id || '').trim().toLowerCase())
      && cleanCitationDisplayText(section.text)
    ))
    : null
  const title = isReaderBlock
    ? readerBlockTitle(S, surface, opts.shelfExcerpt, item, fallbackTitle, opts.shelfKindText)
    : fallbackTitle || opts.shelfKindText
  const sourceLabel = (() => {
    const source = opts.rawSourceLabel
    if (!source) return opts.itemLocationLabel
    if (isReaderBlock) {
      const locationTail = headingTail(opts.itemLocationLabel)
      return [source, locationTail && normalizeTitle(locationTail) !== normalizeTitle(source) ? locationTail : '']
        .filter(Boolean)
        .join(' / ')
    }
    return source && normalizeTitle(source) === normalizeTitle(title) && opts.itemLocationLabel
      ? opts.itemLocationLabel
      : source
  })()
  return {
    surface,
    title,
    sourceLabel,
    excerpt: cleanCitationDisplayText(contractEvidence?.text || '') || opts.shelfExcerpt,
    excerptLabel: cleanCitationDisplayText(contractEvidence?.label || '') || opts.shelfExcerptLabel,
    showAuthors: !isReaderBlock,
    showArticleSummary: !isReaderBlock,
    showExcerptInDetails: Boolean(contractEvidence?.text || opts.shelfExcerpt),
  }
}

export function buildSourceTrailRows(
  S: ReturnType<typeof useT>,
  item: CiteShelfItem,
): Array<{ id: string; label: string; value: string; title?: string }> {
  const rows: Array<{ id: string; label: string; value: string; title?: string }> = []
  const push = (id: string, label: string, rawValue: string, title = '') => {
    const value = cleanCitationDisplayText(rawValue || '')
    if (!value) return
    rows.push({ id, label, value, title: title || value })
  }
  const sourceName = String(item.sourceName || '').trim()
  const sourcePath = String(item.sourcePath || '').trim()
  const sourceLabel = basenameFromPath(sourceName || sourcePath)
  const pageStart = Number(item.pageStart || 0)
  const pageEnd = Number(item.pageEnd || 0)
  const pageLabel = Number.isFinite(pageStart) && pageStart > 0
    ? pageEnd > pageStart
      ? `p. ${pageStart}-${pageEnd}`
      : `p. ${pageStart}`
    : ''
  const rawLocation = String(item.locationLabel || '').trim()
    || [item.headingPath, pageLabel].map((part) => String(part || '').trim()).filter(Boolean).join(' / ')
  const rawSourceLabel = sourceName || sourcePath
  const normalizedSourceLabel = normalizeTitle(rawSourceLabel)
  const normalizedLocation = normalizeTitle(rawLocation)
  const location = normalizedSourceLabel && normalizedLocation.startsWith(normalizedSourceLabel)
    ? rawLocation.slice(rawSourceLabel.length).replace(/^(?:\s*[/\\]\s*)+/, '').trim()
    : rawLocation
  const refNum = Number(item.num || 0)
  const refLabel = Number.isFinite(refNum) && refNum > 0 ? S.shelf_ref_num.replace('{n}', String(refNum)) : ''
  const anchor = String(item.anchor || '').trim()
  const hasLibraryFullText = shelfItemHasUsableLibraryFullText(item)
  const libraryFullTextPath = hasLibraryFullText ? String(item.libraryMatchPath || '').trim() : ''
  const libraryFullTextLabel = basenameFromPath(String(item.libraryMatchTitle || '').trim() || libraryFullTextPath)

  push('fulltext', S.shelf_trace_full_text || 'Local full text', libraryFullTextLabel)
  push(
    'source',
    hasLibraryFullText ? S.shelf_trace_discovery_source || 'Discovered in' : S.shelf_trace_source,
    sourceLabel,
  )
  push('location', S.shelf_trace_location, location)
  push('reference', S.shelf_trace_reference, refLabel, anchor ? S.shelf_anchor.replace('{anchor}', anchor) : refLabel)
  return rows
}

export function buildLibraryMatchView(
  S: ReturnType<typeof useT>,
  item: CiteShelfItem,
): { label: string; title: string; tone: 'ready' | 'missing' } | null {
  const status = String(item.libraryMatchStatus || '').trim().toLowerCase()
  if (!status || status === 'unknown') return null
  const method = String(item.libraryMatchMethod || '').trim().toLowerCase()
  const methodLabel = method === 'doi'
    ? S.shelf_library_match_doi
    : method.includes('title')
      ? S.shelf_library_match_title
      : S.shelf_library_match_local
  if (status === 'in_library') {
    const matchedSource = String(item.libraryMatchTitle || item.libraryMatchPath || '').trim()
    const matched = basenameFromPath(matchedSource) || String(item.libraryMatchDoi || '').trim()
    return {
      label: S.shelf_library_full_text || S.shelf_library_in_library,
      title: matched ? `${methodLabel}: ${matched}` : methodLabel,
      tone: 'ready',
    }
  }
  if (status === 'not_in_library') {
    return {
      label: S.shelf_library_not_in_library,
      title: S.shelf_library_not_in_library_tip,
      tone: 'missing',
    }
  }
  return null
}
