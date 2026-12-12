import { records, referenceDetail, shortText, unsupportedReasonText } from './agentTracePanelUtils'
import type { AgentTraceReferenceAction } from './agentTraceReferenceTypes'
import type { AgentTraceLabels, AgentTraceRecord } from './agentTraceTypes'

export function ClaimReview({ labels, claims, onOpenReference }: AgentTraceLabels & {
  claims: AgentTraceRecord[]
  onOpenReference?: AgentTraceReferenceAction
}) {
  if (!claims.length) return null
  return (
    <section className="kb-agent-trace-section" data-testid="claim-review" aria-label={labels.claim_review_title}>
      <div className="kb-agent-trace-heading">{labels.claim_review_title}</div>
      {claims.map((row, index) => (
        <div className="kb-agent-trace-claim" key={index}>
          <strong>{shortText(row.claim_text || row.text, 280)}</strong>
          <span>{unsupportedReasonText(row.unsupported_reason, labels)}</span>
          {records(row.matched_sources).map((src, n) => {
            const num = Number(src.citation_index)
            const detail = referenceDetail({ ...src, num, is_inpaper: false })
            const preview = shortText(src.evidence_preview, 220)
            if (!Number.isInteger(num) || num < 1 || !preview) return null
            return (
              <div key={n}>
                <span>[{num}] {preview}</span>
                {onOpenReference && detail?.sourcePath && (
                  <button type="button" className="kb-agent-trace-claim-locate-btn"
                    onClick={() => onOpenReference(detail, src)}>
                    {labels.agent_trace_locate_claim} [{num}]
                  </button>
                )}
              </div>
            )
          })}
        </div>
      ))}
    </section>
  )
}
