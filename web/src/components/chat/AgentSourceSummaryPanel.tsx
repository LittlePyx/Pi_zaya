import { ClaimReview } from './ClaimReview'
import { AgentEvidenceMatrix } from './AgentEvidenceMatrix'
import { AgentTraceReferenceSection } from './AgentTraceReferenceSection'
import { AgentTraceSummaryStats } from './AgentTraceSummaryStats'
import { AgentUnsupportedClaims } from './AgentUnsupportedClaims'
import type { AgentTraceReferenceHandlers } from './agentTraceReferenceTypes'
import type { AgentTraceLabels } from './agentTraceTypes'
import type { AgentSourceSummaryViewModel } from './agentTraceViewModel'

export function AgentSourceSummaryPanel({
  labels,
  viewModel,
  showInternalDetails,
  onOpenReference,
  onAddReferenceToShelf,
}: AgentTraceReferenceHandlers & AgentTraceLabels & {
  viewModel: AgentSourceSummaryViewModel
  showInternalDetails: boolean
}) {
  const {
    evidenceMatrix,
    subtaskCount,
    unsupportedClaimRows,
    references,
  } = viewModel

  return (
    <>
      {showInternalDetails ? (
        <AgentTraceSummaryStats labels={labels} viewModel={viewModel} showInternalDetails />
      ) : null}
      {!showInternalDetails && <ClaimReview labels={labels} claims={viewModel.reviewRows} onOpenReference={onOpenReference} />}
      <AgentEvidenceMatrix
        labels={labels}
        rows={evidenceMatrix}
        subtaskCount={showInternalDetails ? subtaskCount : 0}
      />
      {showInternalDetails ? (
        <AgentUnsupportedClaims
          labels={labels}
          claims={unsupportedClaimRows}
          references={references}
          evidenceMatrix={evidenceMatrix}
          onOpenReference={onOpenReference}
        />
      ) : null}
      {viewModel.supportedClaimRows.length > 0 && (
        <details data-testid="verification-granularity">
          <summary>{labels.claim_granularity} ({viewModel.supportedClaimRows.length})</summary>
          <p>{labels.claim_wording_hint}</p>
          {viewModel.supportedClaimRows.map((row, i) => (
            <p key={i}><strong>{row.granularity === 'verbatim' ? labels.claim_verbatim
              : row.granularity === 'synthesis' ? labels.claim_synthesis : labels.claim_paraphrase}</strong> {String(row.text || row.claim_text || '')}</p>
          ))}
        </details>
      )}
      <AgentTraceReferenceSection
        labels={labels}
        references={references}
        onOpenReference={onOpenReference}
        onAddReferenceToShelf={onAddReferenceToShelf}
      />
    </>
  )
}
