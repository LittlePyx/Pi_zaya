import type { StringMap } from '../../i18n'
import type { CiteDetail } from './citationState'
import type { AgentTraceReferenceAction, AgentTraceReferenceRecord } from './agentTraceReferenceTypes'
import {
  records,
  referenceDetail,
  refText,
  shortText,
  tx,
  txFmt,
  unsupportedReasonText,
} from './agentTracePanelUtils'
import { traceNum } from './messageTraceUtils'

function extractCitationNumbers(claim: Record<string, unknown>): number[] {
  const nums: number[] = []
  const pushNums = (raw: unknown) => {
    if (!Array.isArray(raw)) return
    for (const item of raw) {
      const n = traceNum(item)
      if (n > 0 && !nums.includes(n)) nums.push(n)
    }
  }
  pushNums(claim.bound_citation_numbers)
  pushNums(claim.citation_numbers)
  const text = String(claim.claim_text || claim.text || '')
  const regex = /\[(\d{1,3})\]/g
  let match = regex.exec(text)
  while (match) {
    const n = Number(match[1] || 0)
    if (n > 0 && !nums.includes(n)) nums.push(n)
    match = regex.exec(text)
  }
  return nums
}

function resolveUnsupportedClaimLocateTarget(
  claim: Record<string, unknown>,
  references: AgentTraceReferenceRecord[] = [],
  evidenceMatrix: Record<string, unknown>[] = [],
): { detail: CiteDetail; record: AgentTraceReferenceRecord } | null {
  const matchedSources = records(claim.matched_sources)
  for (const src of matchedSources) {
    const srcPath = refText(src, 'source_path', 'sourcePath')
    if (!srcPath) continue
    const detail = referenceDetail({
      ...src,
      num: traceNum(src.citation_index || src.num || 1) || 1,
      is_inpaper: false,
    })
    if (detail?.sourcePath) {
      return { detail, record: src }
    }
  }

  const citeNums = extractCitationNumbers(claim)
  for (const num of citeNums) {
    const matchedRef = (
      references.find((ref) => traceNum(ref.num || ref.ref_num) === num)
      || references[num - 1]
    )
    if (matchedRef && refText(matchedRef, 'source_path', 'sourcePath')) {
      const detail = referenceDetail(matchedRef)
      if (detail?.sourcePath) return { detail, record: matchedRef }
    }
    const matchedRow = (
      evidenceMatrix.find((row) => String(row.citation || '').includes(`[${num}]`))
      || evidenceMatrix[num - 1]
    )
    if (matchedRow && refText(matchedRow, 'source_path', 'sourcePath')) {
      const detail = referenceDetail({ ...matchedRow, num, is_inpaper: false })
      if (detail?.sourcePath) return { detail, record: matchedRow }
    }
  }

  const hasCitationFlag = Boolean(claim.citation_present || claim.has_citation)
  if (hasCitationFlag) {
    if (references.length === 1 && refText(references[0]!, 'source_path', 'sourcePath')) {
      const detail = referenceDetail(references[0]!)
      if (detail?.sourcePath) return { detail, record: references[0]! }
    }
    if (evidenceMatrix.length === 1 && refText(evidenceMatrix[0]!, 'source_path', 'sourcePath')) {
      const detail = referenceDetail({ ...evidenceMatrix[0]!, num: 1, is_inpaper: false })
      if (detail?.sourcePath) return { detail, record: evidenceMatrix[0]! }
    }
  }

  return null
}

export function AgentUnsupportedClaims({
  labels,
  claims,
  references = [],
  evidenceMatrix = [],
  onOpenReference,
}: {
  labels: Partial<StringMap>
  claims: Record<string, unknown>[]
  references?: AgentTraceReferenceRecord[]
  evidenceMatrix?: Record<string, unknown>[]
  onOpenReference?: AgentTraceReferenceAction
}) {
  if (claims.length <= 0) return null
  return (
    <div className="kb-agent-trace-section kb-agent-trace-unsupported">
      <div className="kb-agent-trace-heading">{tx(labels, 'agent_trace_label_needs_review', 'Needs review')}</div>
      {claims.map((claim, idx) => {
        const locateTarget = onOpenReference
          ? resolveUnsupportedClaimLocateTarget(claim, references, evidenceMatrix)
          : null
        return (
          <div
            className="kb-agent-trace-claim"
            key={`${String(claim.index || 'claim')}-${idx}`}
            data-testid="agent-trace-unsupported-claim"
          >
            <strong>{shortText(claim.claim_text || claim.text, 240)}</strong>
            <div className="kb-agent-trace-claim-meta-row">
              <span>
                {tx(labels, 'agent_trace_label_needs_review', 'Needs review')}: {unsupportedReasonText(claim.unsupported_reason, labels)}
                {traceNum(claim.matched_evidence_count) > 0 ? ` / ${txFmt(labels, 'agent_trace_evidence_matches', '{n} evidence match(es)', { n: traceNum(claim.matched_evidence_count) })}` : ''}
              </span>
              {locateTarget && onOpenReference ? (
                <button
                  type="button"
                  className="kb-agent-trace-claim-locate-btn"
                  onClick={() => onOpenReference(locateTarget.detail, locateTarget.record)}
                  data-testid="agent-trace-claim-locate"
                >
                  {tx(labels, 'agent_trace_locate_claim', 'Locate excerpt')}
                </button>
              ) : null}
            </div>
          </div>
        )
      })}
    </div>
  )
}
