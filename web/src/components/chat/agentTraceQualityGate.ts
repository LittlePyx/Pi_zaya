import type { StringMap } from '../../i18n'
import {
  compactStringList,
  tx,
} from './agentTracePanelUtils'

export type AgentTraceQualityGateTitleInput = {
  reasons: unknown
  warnings: unknown
  labels?: Partial<StringMap>
}

const QUALITY_GATE_CODE_LABELS: Record<string, [string, string]> = {
  trace_debug_removed: [
    'agent_trace_qgate_trace_debug_removed',
    'Internal trace text automatically stripped',
  ],
  debug_content_in_answer: [
    'agent_trace_qgate_debug_content_in_answer',
    'Draft contained internal debug content',
  ],
  missing_source_notice: [
    'agent_trace_qgate_missing_source_notice',
    'Missing external background source notice',
  ],
  missing_local_evidence_claim: [
    'agent_trace_qgate_missing_local_evidence_claim',
    'No local paper-backed claims found',
  ],
  missing_local_citation: [
    'agent_trace_qgate_missing_local_citation',
    'Some local claims lacked citation markers',
  ],
  unsupported_local_claim: [
    'agent_trace_qgate_unsupported_local_claim',
    'Some claims exceeded retrieved excerpt support',
  ],
  low_support_ratio: [
    'agent_trace_qgate_low_support_ratio',
    'Low excerpt support ratio; review cited passages',
  ],
  no_supported_claims: [
    'agent_trace_qgate_no_supported_claims',
    'No claims directly supported by retrieved excerpts',
  ],
  no_checkable_claims: [
    'agent_trace_qgate_no_checkable_claims',
    'No verifiable paper-specific claims in response',
  ],
  missing_citation: ['agent_trace_missing_citation', 'Missing citation'],
  no_evidence_hits: ['agent_trace_no_evidence_hits', 'No evidence hits'],
  missing_evidence_overlap: [
    'agent_trace_missing_evidence_overlap',
    'Citation does not match retrieved evidence',
  ],
  unbound_citation: [
    'agent_trace_unbound_citation',
    'Citation marker is not bound to a local evidence slot',
  ],
  citation_index_out_of_range: [
    'agent_trace_citation_index_out_of_range',
    'Citation number is outside the retrieved evidence list',
  ],
  citation_evidence_mismatch: [
    'agent_trace_citation_evidence_mismatch',
    'Citation points to evidence that does not support this claim',
  ],
  numeric_value_mismatch: [
    'agent_trace_numeric_value_mismatch',
    'Numeric value or unit does not match the cited excerpt',
  ],
  numeric_condition_mismatch: [
    'agent_trace_numeric_condition_mismatch',
    'Experimental dataset or condition mismatched with cited value',
  ],
}

export function formatAgentTraceQualityGateCode(
  rawCode: string,
  labels?: Partial<StringMap>,
): string {
  const clean = String(rawCode || '').trim()
  if (!clean || !labels) return clean
  const entry = QUALITY_GATE_CODE_LABELS[clean.toLowerCase()]
  if (!entry) return clean
  return tx(labels, entry[0], entry[1])
}

export function buildAgentTraceQualityGateTitle({
  reasons,
  warnings,
  labels,
}: AgentTraceQualityGateTitleInput): string {
  const items = [
    ...compactStringList(reasons),
    ...compactStringList(warnings),
  ]
  if (!labels) return items.join(' / ')
  return items
    .map((item) => formatAgentTraceQualityGateCode(item, labels))
    .filter(Boolean)
    .join(' / ')
}
