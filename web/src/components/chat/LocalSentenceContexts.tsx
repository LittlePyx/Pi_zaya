import type { Message } from '../../api/chat'
import type { CiteDetail } from './citationState'
import type { ReaderOpenPayload } from './reader/readerTypes'
import { hasLiteralEvidence } from './verifiedCitationEvidence'

interface Props {
  message: Message
  entries: ReadonlyMap<string, { detail: CiteDetail; ordinal: number }>
  open?: (payload: ReaderOpenPayload) => void
  S: Record<string, string>
}

function record(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === 'object' && !Array.isArray(value))
}

function boundSentences({ message, entries }: Props) {
  const meta = message.meta
  const links = meta?.local_sentence_contexts
  const paths = meta?.canonical_hit_paths
  const scope = meta?.agent_trace?.context
  const quality = meta?.answer_quality
  const plan = quality?.citation_plan
  if (!Array.isArray(links) || !links.length || links.length > 4 || !Array.isArray(paths)
      || !record(scope) || scope.selected_research_context_count !== 0
      || scope.query_scope !== scope.requested_query_scope
      || (scope.query_scope !== 'library' && scope.query_scope !== 'current_paper')
      || !message.refs_user_msg_id || meta?.refs_user_msg_id !== message.refs_user_msg_id
      || quality?.minimum_ok !== true || quality.has_hits !== true
      || !record(plan) || plan.source !== 'local_evidence_turn' || plan.system_a_enabled !== true
      || plan.system_b_enabled !== false || !Array.isArray(plan.slots) || paths.length !== plan.slots.length) return []

  const seen = new Set<number>()
  const rows = []
  for (const link of links) {
    const entry = entries.get(link?.anchor)
    if (!entry) return []
    const { ordinal, detail } = entry
    const { slot, page, sentence, anchor } = link
    const row = plan.slots[slot - 1]
    const quote = detail.readerEvidenceQuote
    if (!Number.isSafeInteger(slot) || slot < 1 || seen.has(slot) || !anchor.endsWith('-' + slot)
        || !record(row) || !Number.isSafeInteger(page) || page < 1
        || !hasLiteralEvidence(detail) || detail.evidenceSource !== 'local_evidence_excerpt'
        || detail.pageStart !== page || detail.pageEnd !== page || row.page_start !== page || row.page_end !== page
        || row.source_path !== paths[slot - 1] || row.source_path !== detail.sourcePath
        || (scope.query_scope === 'current_paper' && scope.current_source_path !== detail.sourcePath)
        || !Array.isArray(row.candidate_hits) || row.candidate_hits.length !== 1 || row.candidate_hits[0] !== slot
        || !quote || row.evidence_quote !== quote || typeof sentence !== 'string' || sentence.length > 1800
        || Array.from(sentence).length > 900 || Array.from(sentence).length <= 340 || /[<>]/.test(sentence)
        || sentence === quote || !sentence.includes(quote) || sentence.indexOf(quote) !== sentence.lastIndexOf(quote)) return []
    seen.add(slot)
    const [before, after] = sentence.split(quote)
    const payload: ReaderOpenPayload = {
      sourcePath: detail.sourcePath, sourceName: detail.sourceName || detail.title,
      excerptPage: page, snippet: sentence, highlightSnippet: sentence, strictLocate: false,
    }
    rows.push({ anchor, ordinal, page, before, quote, after, payload })
  }
  return rows
}

export function LocalSentenceContexts(props: Props) {
  const { S, open } = props
  const rows = boundSentences(props)
  if (!rows.length) return null
  return (
    <details className="kb-local-review" data-testid="local-sentence-contexts">
      <summary>
        <strong>{S.local_sentence_title}</strong>
        <span>{S.local_sentence_count.replace('{n}', String(rows.length))}</span>
      </summary>
      <p>{S.local_sentence_hint}</p>
      {rows.map(({ anchor, ordinal, page, before, quote, after, payload }) => (
        <div key={anchor} className="kb-review-sentence" data-sentence-anchor={anchor}>
          <div className="kb-local-review-links">
            <strong>{S.local_review_excerpt.replace('{n}', String(ordinal))}</strong>
            <span dir="auto">{payload.sourceName}</span>
            {open ? (
              <button type="button" onClick={() => open(payload)}>
                {S.local_review_open_page.replace('{page}', String(page))}
              </button>
            ) : <span>{S.local_review_page.replace('{page}', String(page))}</span>}
          </div>
          <blockquote dir="auto" translate="no">
            {before && <mark>{before}</mark>}{quote}{after && <mark>{after}</mark>}
          </blockquote>
        </div>
      ))}
    </details>
  )
}
