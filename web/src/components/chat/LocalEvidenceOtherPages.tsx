import type { Message } from '../../api/chat'
import type { CiteDetail } from './citationState'
import type { ReaderOpenPayload } from './reader/readerTypes'
import { hasLiteralEvidence } from './verifiedCitationEvidence'

interface OtherPagesProps {
  message: Message
  entries: ReadonlyMap<string, { detail: CiteDetail }>
  open: (payload: ReaderOpenPayload) => void
  S: Record<string, string>
}

function record(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === 'object' && !Array.isArray(value))
}

function otherPages({ message, entries }: OtherPagesProps) {
  const meta = message.meta
  const links = meta?.local_evidence_other_pages
  const quality = meta?.answer_quality
  const plan = quality?.citation_plan
  if (!Array.isArray(links) || !links.length || links.length > 2 || entries.size !== 4
      || !message.refs_user_msg_id || meta?.refs_user_msg_id !== message.refs_user_msg_id
      || quality?.minimum_ok !== true || quality.has_hits !== true
      || !record(plan) || plan.source !== 'local_evidence_turn' || plan.system_a_enabled !== true
      || plan.system_b_enabled !== false || !Array.isArray(plan.slots)
      || plan.slots.length < 5 || plan.slots.length > 6) return []
  const slots = plan.slots
  const bound: { index: number; source: string; page: number; quote: string }[] = []
  const targets: { slot: number; page: number; payload: ReaderOpenPayload }[] = []

  function bind(index: number, detail: CiteDetail, page: number, visible: boolean) {
    const row = slots[index - 1]
    const source = detail.sourcePath
    if (!Number.isSafeInteger(index) || index < 1 || !Number.isSafeInteger(page) || page < 1
        || !record(row) || row.source_path !== source || row.page_start !== page || row.page_end !== page
        || !Array.isArray(row.candidate_hits) || row.candidate_hits.length !== 1 || row.candidate_hits[0] !== index
        || typeof row.evidence_quote !== 'string' || row.evidence_quote.length > 900) return ''
    const quote = row.evidence_quote.trim()
    const normalized = quote.replace(/\s+/g, ' ')
    // Visible citations may refer to different passages on a shared page.
    // An extra page must add a new location and a different passage in that source.
    if (bound.some(b => b.index === index || (!visible && b.source === source
        && (b.page === page || b.quote === normalized)))) return ''
    bound.push({ index, source, page, quote: normalized })
    return quote
  }

  for (const [anchor, { detail }] of entries) {
    const n = Number(anchor.split('-').at(-1))
    if (!hasLiteralEvidence(detail) || detail.evidenceSource !== 'local_evidence_excerpt'
        || detail.pageStart !== detail.pageEnd
        || bind(n, detail, detail.pageStart, true) !== detail.readerEvidenceQuote) return []
  }
  for (const link of links) {
    const detail = entries.get(link?.source_anchor)?.detail
    if (!detail) return []
    const { slot, page } = link
    const quote = bind(slot, detail, page, false)
    if (quote.length < 8) return []
    // Never route this through a numbered card or a shelf action.
    targets.push({ slot, page, payload: {
      sourcePath: detail.sourcePath, sourceName: detail.sourceName || detail.title,
      excerptPage: page, snippet: quote, highlightSnippet: quote, strictLocate: false,
    } })
  }
  return targets
}

export function LocalEvidenceOtherPages(props: OtherPagesProps) {
  const targets = otherPages(props)
  if (!targets.length) return null
  const { entries, S, open } = props
  const multiple = new Set(Array.from(entries.values(), entry => entry.detail.sourcePath)).size > 1
  return (
    <section className="kb-review-pages" aria-label={S.local_review_other_pages} data-testid="local-review-pages">
      <strong>{S.local_review_other_pages}</strong>
      <p>{S.local_review_other_hint}</p>
      <div className="kb-local-review-links">
        {targets.map(({ slot, page, payload }) => (
          <button key={slot} type="button" onClick={() => open(payload)} data-review-page={page}
            data-review-slot={slot} title={payload.sourceName}>
            {multiple && <span dir="auto">{payload.sourceName}</span>}
            {S.local_review_open_page.replace('{page}', String(page))}
          </button>
        ))}
      </div>
    </section>
  )
}
