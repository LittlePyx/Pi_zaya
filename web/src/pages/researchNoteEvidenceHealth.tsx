import type {
  ResearchNoteEvidenceBaselineItem,
  ResearchNoteEvidenceBaselineSummary,
  ResearchNoteEvidenceBlock,
  ResearchNoteEvidenceContext,
  ResearchNoteRecord,
  ResearchNoteSourceLink,
  ResearchNoteSourceState,
} from '../api/chat'
import type { useT } from '../i18n'
import {
  RESEARCH_NOTE_EVIDENCE_SYSTEM_RETRY_REASONS,
  RESEARCH_NOTE_EVIDENCE_USER_DECISION_REASONS,
  researchNoteEvidenceResolutionMode,
} from './researchNoteEvidenceReview'

export type EvidenceHealthStatus =
  | 'exact'
  | 'changed'
  | 'candidate'
  | 'invalid'
  | 'recovering'
  | 'lost'
  | 'unreadable'
  | 'unchecked'

export interface EvidenceReviewState {
  loading: boolean
  error?: string
  data?: ResearchNoteEvidenceContext
}

export interface EvidenceHealthRunState {
  started: boolean
  running: boolean
  total: number
  completed: number
}

export interface EvidenceBaselineRunState {
  running: boolean
  summary?: ResearchNoteEvidenceBaselineSummary
  items?: ResearchNoteEvidenceBaselineItem[]
  sourceSignature?: string
}

export interface EvidenceLinkEntry {
  link: ResearchNoteSourceLink
  index: number
  reviewKey: string
}

export const EMPTY_EVIDENCE_HEALTH_RUN: EvidenceHealthRunState = {
  started: false,
  running: false,
  total: 0,
  completed: 0,
}

export const EMPTY_EVIDENCE_BASELINE_RUN: EvidenceBaselineRunState = {
  running: false,
}

export function sourceStateLinks(sourceState: ResearchNoteSourceState | null | undefined): ResearchNoteSourceLink[] {
  return Array.isArray(sourceState?.links)
    ? sourceState.links.filter((link): link is ResearchNoteSourceLink => Boolean(link && typeof link === 'object'))
    : []
}

export function noteLinks(note: ResearchNoteRecord | null | undefined): ResearchNoteSourceLink[] {
  return sourceStateLinks(note?.source_state)
}

export function sourceLabel(link: ResearchNoteSourceLink): string {
  return String(link.source_name || link.label || '').trim()
}

export function sourceReviewKey(link: ResearchNoteSourceLink, index: number): string {
  return [
    link.capture_id,
    link.source_path,
    link.block_id,
    link.anchor_id,
    index,
  ].map(value => String(value || '')).join(':')
}

export function evidenceBaselineSourceSignature(sourceState: ResearchNoteSourceState | null | undefined): string {
  return JSON.stringify(sourceStateLinks(sourceState).map((link, index) => [
    index,
    link.kind,
    link.capture_id,
    link.source_path,
    link.block_id,
    link.anchor_id,
    link.evidence_quote,
    link.evidence_verification?.status,
    link.evidence_verification?.source_fingerprint,
    link.evidence_context_snapshot?.source_fingerprint,
    link.evidence_baseline_check?.status,
    link.evidence_baseline_check?.reason,
    link.evidence_baseline_check?.checked_at,
    link.evidence_baseline_check?.source_fingerprint,
  ].map(value => String(value || ''))))
}

export function mergeEvidenceBaselineState(
  currentState: ResearchNoteSourceState,
  storedState: ResearchNoteSourceState,
): ResearchNoteSourceState {
  const currentLinks = Array.isArray(currentState.links) ? currentState.links : []
  const storedLinks = Array.isArray(storedState.links) ? storedState.links : []
  return {
    ...currentState,
    links: currentLinks.map((link, index) => {
      const stored = storedLinks[index]
      if (!stored || sourceReviewKey(stored, index) !== sourceReviewKey(link, index)) return link
      const merged: ResearchNoteSourceLink = { ...link }
      if (
        link.evidence_context_snapshot == null
        && stored.evidence_context_snapshot != null
        && stored.evidence_verification?.reason === 'baseline_backfilled'
      ) {
        merged.evidence_context_snapshot = stored.evidence_context_snapshot
        merged.evidence_verification = stored.evidence_verification
        merged.evidence_context_history = stored.evidence_context_history
      }
      if (stored.evidence_baseline_check) merged.evidence_baseline_check = stored.evidence_baseline_check
      else delete merged.evidence_baseline_check
      if (stored.evidence_baseline_check_history) {
        merged.evidence_baseline_check_history = stored.evidence_baseline_check_history
      } else {
        delete merged.evidence_baseline_check_history
      }
      return merged
    }),
  }
}

export function evidenceHealthStatus(
  entry: EvidenceLinkEntry,
  review: EvidenceReviewState | undefined,
  started: boolean,
): EvidenceHealthStatus {
  if (entry.link.evidence_verification?.status === 'invalid') return 'invalid'
  const check = entry.link.evidence_baseline_check
  const checkReason = String(check?.reason || '')
  const resolutionMode = researchNoteEvidenceResolutionMode(entry.link)
  if (check && resolutionMode === 'source_boundary') return checkReason === 'source_lost' ? 'lost' : 'unreadable'
  if (check && resolutionMode === 'user_decision' && RESEARCH_NOTE_EVIDENCE_USER_DECISION_REASONS.has(checkReason)) {
    return checkReason === 'candidate' ? 'candidate' : 'changed'
  }
  if (
    (check && resolutionMode === 'system_auto')
    || check?.status === 'failed'
    || RESEARCH_NOTE_EVIDENCE_SYSTEM_RETRY_REASONS.has(checkReason)
  ) return 'recovering'
  if (review?.data?.source_changed) return 'changed'
  if (review?.data?.status === 'candidate') return 'candidate'
  if (review?.data?.status === 'exact') return 'exact'
  if (review?.error) return 'recovering'
  if (entry.link.evidence_context_snapshot != null) return 'exact'
  if (!started || review?.loading) return 'unchecked'
  if (!String(entry.link.source_path || '').trim()) return 'recovering'
  return 'unchecked'
}

export function evidenceTargetMatchesSavedLocator(
  link: ResearchNoteSourceLink,
  target: ResearchNoteEvidenceBlock | null | undefined,
): boolean {
  if (!target) return false
  if (link.block_id && target.block_id !== link.block_id) return false
  if (link.anchor_id && target.anchor_id !== link.anchor_id) return false
  return Boolean(link.block_id || link.anchor_id)
}

export function evidenceLocationLabel(
  S: ReturnType<typeof useT>,
  headingPath?: string,
  pageStart?: number | null,
  pageEnd?: number | null,
): string {
  const parts: string[] = []
  if (headingPath) parts.push(headingPath)
  if (pageStart) {
    const page = pageEnd && pageEnd !== pageStart ? `${pageStart}–${pageEnd}` : String(pageStart)
    parts.push(S.research_notes_evidence_page.replace('{page}', page))
  }
  return parts.join(' · ')
}

export function evidenceLocatorLocationLabel(
  S: ReturnType<typeof useT>,
  value: Record<string, unknown> | null | undefined,
): string {
  if (!value) return ''
  const positivePage = (key: string) => {
    const number = Number(value[key])
    return Number.isFinite(number) && number > 0 ? number : undefined
  }
  return evidenceLocationLabel(
    S,
    String(value.heading_path || '').trim(),
    positivePage('page_start'),
    positivePage('page_end'),
  )
}

export function evidenceAutomaticRelocation(
  S: ReturnType<typeof useT>,
  link: ResearchNoteSourceLink,
): { from: string; to: string } | null {
  const history = Array.isArray(link.evidence_auto_resolution_history)
    ? [...link.evidence_auto_resolution_history].reverse()
    : []
  for (const item of history) {
    if (![
      'source_change_auto_verified',
      'exact_quote_auto_relocated',
      'stable_locator_auto_aligned',
      'saved_context_auto_disambiguated',
    ].includes(String(item?.action || ''))) continue
    const from = evidenceLocatorLocationLabel(S, item?.from)
    const to = evidenceLocatorLocationLabel(S, item?.to)
    if (from && to && from !== to) return { from, to }
  }
  return null
}

export function evidenceReasonLabel(S: ReturnType<typeof useT>, reason: string): string {
  const labels: Record<string, string> = {
    exact_block: S.research_notes_evidence_reason_exact_block,
    exact_anchor: S.research_notes_evidence_reason_exact_anchor,
    quote_relocated: S.research_notes_evidence_reason_quote_relocated,
    context_disambiguated: S.research_notes_evidence_reason_context_disambiguated,
    ambiguous_quote: S.research_notes_evidence_reason_ambiguous,
    saved_target_missing: S.research_notes_evidence_reason_target_missing,
    converted_markdown_missing: S.research_notes_evidence_reason_markdown_missing,
    no_source_blocks: S.research_notes_evidence_reason_no_blocks,
    no_match: S.research_notes_evidence_reason_no_match,
  }
  return labels[reason] || S.research_notes_evidence_reason_unknown
}

export function evidenceContextMatchFieldLabel(S: ReturnType<typeof useT>, field: string): string {
  const labels: Record<string, string> = {
    target: S.research_notes_evidence_candidate_match_target,
    before: S.research_notes_evidence_candidate_match_before,
    after: S.research_notes_evidence_candidate_match_after,
    heading: S.research_notes_evidence_candidate_match_heading,
    page: S.research_notes_evidence_candidate_match_page,
  }
  return labels[field] || field
}

export function renderEvidenceTextDifference(
  savedText: string,
  candidateText: string,
  side: 'saved' | 'candidate',
) {
  const left = Array.from(savedText)
  const right = Array.from(candidateText)
  let prefixLength = 0
  while (prefixLength < left.length && prefixLength < right.length && left[prefixLength] === right[prefixLength]) {
    prefixLength += 1
  }
  let suffixLength = 0
  while (
    suffixLength < left.length - prefixLength
    && suffixLength < right.length - prefixLength
    && left[left.length - 1 - suffixLength] === right[right.length - 1 - suffixLength]
  ) {
    suffixLength += 1
  }
  const source = side === 'saved' ? left : right
  const prefix = source.slice(0, prefixLength).join('')
  const changed = source.slice(prefixLength, source.length - suffixLength).join('')
  const suffix = suffixLength > 0 ? source.slice(source.length - suffixLength).join('') : ''
  if (!changed && savedText === candidateText) return <>{source.join('')}</>
  return (
    <>
      {prefix}
      {changed ? <mark className={`is-${side}`}>{changed}</mark> : <mark className={`is-${side} is-empty`}>∅</mark>}
      {suffix}
    </>
  )
}

export function evidenceBaselineReasonLabel(S: ReturnType<typeof useT>, reason: string): string {
  const labels: Record<string, string> = {
    source_changed: S.research_notes_evidence_baseline_reason_source_changed,
    location_changed: S.research_notes_evidence_baseline_reason_location_changed,
    candidate: S.research_notes_evidence_baseline_reason_candidate,
    invalid: S.research_notes_evidence_baseline_reason_invalid,
    unavailable: S.research_notes_evidence_baseline_reason_unavailable,
    source_missing: S.research_notes_evidence_baseline_reason_source_missing,
    conversion_pending: S.research_notes_evidence_baseline_reason_conversion_pending,
    verification_failed: S.research_notes_evidence_baseline_reason_verification_failed,
    source_changed_during_capture: S.research_notes_evidence_baseline_reason_source_changed_during_capture,
    source_lost: S.research_notes_evidence_baseline_reason_source_lost,
    source_unreadable: S.research_notes_evidence_baseline_reason_source_unreadable,
    source_unstable: S.research_notes_evidence_baseline_reason_source_unstable,
  }
  return labels[reason] || S.research_notes_evidence_baseline_reason_unknown
}

export function noteSourceNames(note: ResearchNoteRecord): string[] {
  return Array.from(new Set(noteLinks(note).filter(link => link.kind !== 'answer').map(sourceLabel).filter(Boolean)))
}

export function formatUpdated(timestamp: number): string {
  const date = new Date(Number(timestamp || 0) * 1000)
  if (!Number.isFinite(date.getTime())) return ''
  return new Intl.DateTimeFormat(undefined, {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  }).format(date)
}

export function safeFilename(value: string, fallback: string): string {
  const cleaned = String(value || '').replace(/[\\/:*?"<>|]+/g, '-').replace(/\s+/g, ' ').trim()
  return (cleaned || fallback).slice(0, 90)
}

export function downloadMarkdown(filename: string, content: string) {
  const url = URL.createObjectURL(new Blob([content], { type: 'text/markdown;charset=utf-8' }))
  try {
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = filename
    document.body.appendChild(anchor)
    anchor.click()
    anchor.remove()
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(url), 2_000)
  }
}

export async function copyText(value: string) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(value)
    return
  }
  const textarea = document.createElement('textarea')
  textarea.value = value
  textarea.style.position = 'fixed'
  textarea.style.opacity = '0'
  document.body.appendChild(textarea)
  textarea.select()
  const copied = document.execCommand('copy')
  textarea.remove()
  if (!copied) throw new Error('clipboard-copy-failed')
}
