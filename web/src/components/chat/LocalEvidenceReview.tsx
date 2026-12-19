import type { MouseEvent } from 'react'
import type { Message } from '../../api/chat'
import type { LocalEvidenceReviewItem } from '../../api/localEvidenceTurn'
import type { CiteDetail } from './citationState'
import { LocalEvidenceTables } from './LocalEvidenceTables'
import { LocalEvidenceOtherPages } from './LocalEvidenceOtherPages'
import { LocalSentenceContexts } from './LocalSentenceContexts'
import type { ReaderOpenPayload } from './reader/readerTypes'
import { validTable } from './localTableBinding'
import '../../styles/localEvidenceReview.css'

interface ReviewProps {
  message: Message
  bodyContent: string
  citeDetails: CiteDetail[]
  onCitationClick: (detail: CiteDetail, event: MouseEvent<HTMLElement>) => void
  onOpenReader?: (target: ReaderOpenPayload) => void
  S: Record<string, string>
}

interface ExcerptTarget {
  detail: CiteDetail
  ordinal: number
}

function visibleTargets({ message, bodyContent, citeDetails }: ReviewProps) {
  const entries = new Map<string, ExcerptTarget>()
  const markers = Array.from(bodyContent.matchAll(/\]\(#(kb-cite-local-\d+-\d+-\d+)\)/g), m => m[1])
  // The paper number can be shared by several excerpts. Only a unique,
  // displayed occurrence in this answer is a legitimate navigation target.
  for (const [i, anchor] of markers.entries()) {
    if (!anchor.startsWith(`kb-cite-local-${message.id}-`) || markers.lastIndexOf(anchor) !== markers.indexOf(anchor)) continue
    const matches = citeDetails.filter(d => d.anchor === anchor)
    const [detail] = matches
    if (matches.length === 1 && detail.sourcePath && !detail.isInpaper && detail.citationRoute === 'system_a'
        && detail.bindingStatus === 'grounded' && (detail.readerEvidenceQuote || detail.evidenceQuote)) {
      entries.set(anchor, { detail, ordinal: i + 1 })
    }
  }
  return entries
}

function isBoundRow(row: LocalEvidenceReviewItem, entries: Map<string, ExcerptTarget>): boolean {
  if (!row || typeof row.question !== 'string' || !row.question.trim() || row.question.length > 360
      || !Array.isArray(row.anchors) || row.anchors.length > 2) return false
  if (row.status === 'missing') return row.reason === 'absent' && !row.anchors.length
  if (!row.anchors.length || new Set(row.anchors).size !== row.anchors.length
      || !row.anchors.every(a => entries.has(a))) return false
  if (row.status === 'matched') return row.reason === ''
  return row.status === 'partial'
    && ['terms', 'condition', 'subject', 'qualification', 'value', 'unit', 'table', 'prose'].includes(row.reason)
}

export function LocalEvidenceReview(props: ReviewProps) {
  const { message, onCitationClick, S } = props
  if (message.role !== 'assistant' || message.meta?.local_evidence_only !== true) return null
  const rows = message.meta.local_evidence_review
  const tables = message.meta.local_evidence_tables
  if (!rows && !tables && !message.meta.local_sentence_contexts) return null
  const entries = visibleTargets(props)

  function excerptButton(anchor: string, label?: string) {
    const entry = entries.get(anchor)
    if (!entry) return null
    const { detail, ordinal } = entry
    const { pageStart, pageEnd } = detail
    const pages = pageEnd > pageStart ? `${pageStart}–${pageEnd}` : String(pageStart)
    return (
      <button key={anchor} type="button" data-review-anchor={anchor} aria-haspopup="dialog"
        onClick={event => onCitationClick(detail, event)} title={detail.sourceName || detail.title}>
        {label || S.local_review_excerpt.replace('{n}', String(ordinal))}
        {pageStart > 0 && ' · ' + S.local_review_page.replace('{page}', pages)}
      </button>
    )
  }

  const tableView = Array.isArray(tables) && tables.length > 0 && tables.length <= 4
      && tables.every(t => validTable(t, entries)) && new Set(tables.map(t => t.anchor)).size === tables.length
    ? <LocalEvidenceTables tables={tables} button={excerptButton} S={S} /> : null
  const context = (
    <>
      <LocalSentenceContexts message={message} entries={entries} open={props.onOpenReader} S={S} />
      {tableView}
    </>
  )
  if (!Array.isArray(rows) || rows.length < 2 || rows.length > 6
      || !rows.every(row => isBoundRow(row, entries))) return context
  const matched = rows.filter(row => row.status === 'matched').length
  const partial = rows.filter(row => row.status === 'partial').length
  const missing = rows.length - matched - partial
  const count = [
    S.local_review_count.replace('{total}', String(rows.length)),
    matched && S.local_review_matches.replace('{n}', String(matched)),
    partial && S.local_review_checks.replace('{n}', String(partial)),
    missing && S.local_review_gaps.replace('{n}', String(missing)),
  ].filter(Boolean).join(' · ')
  return (
    <>
      {context}
      <details className="kb-local-review" data-testid="local-evidence-review">
        <summary><strong>{S.local_review_title}</strong> <span>{count}</span></summary>
        <p>{S.local_review_hint}</p>
        <ol>
          {rows.map((row, i) => (
            <li key={i} data-review-status={row.status}>
              <div dir="auto">{row.question}</div>
              <div className="kb-local-review-links">
                <span>{S[`local_review_${row.reason || 'matched'}`]}</span>
                {row.anchors.map(anchor => excerptButton(anchor))}
              </div>
            </li>
          ))}
        </ol>
        {props.onOpenReader && (
          <LocalEvidenceOtherPages message={message} entries={entries} open={props.onOpenReader} S={S} />
        )}
      </details>
    </>
  )
}
