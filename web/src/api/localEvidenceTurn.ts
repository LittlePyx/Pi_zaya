import { api } from './client'
import type { AgentSourceSummary, AgentTrace, QueryScope } from './chat'

export interface LocalEvidenceReviewItem {
  question: string
  status: 'matched' | 'partial' | 'missing'
  reason: '' | 'terms' | 'condition' | 'subject' | 'qualification' | 'value' | 'unit' | 'absent' | 'table' | 'prose'
  anchors: string[]
}

export interface LocalEvidenceTable {
  anchor: string
  prose_anchor: string
  caption: string
  headers: string[]
  values: string[]
  note: string
  check_columns: boolean
  column_group?: string
  parameter_row?: boolean
}

export interface LocalEvidenceOtherPage {
  source_anchor: string
  slot: number
  page: number
}

export interface LocalEquationLocation {
  slot: number
  tag: string
  page: number
  line: string
}

export interface LocalSentenceContext {
  anchor: string
  slot: number
  page: number
  sentence: string
}

export interface LocalEvidenceMeta {
  local_sentence_contexts?: LocalSentenceContext[]
  local_equation_locations?: LocalEquationLocation[]
  local_evidence_only?: boolean
  local_evidence_review?: LocalEvidenceReviewItem[]
  local_evidence_tables?: LocalEvidenceTable[]
  local_evidence_other_pages?: LocalEvidenceOtherPage[]
}

export interface LocalEvidenceTurnRequest {
  prompt: string
  top_k?: number
  query_scope?: QueryScope | ''
  prompt_context?: Record<string, unknown> | null
  source_lock_path?: string
  source_lock_name?: string
}

export interface LocalEvidenceTurnResponse {
  conversation_id: string
  user_message_id: number
  assistant_message_id: number
  answer: string
  agent_trace: AgentTrace
  agent_source_summary: AgentSourceSummary
  hit_count: number
}

export function runLocalEvidenceTurn(
  convId: string,
  body: LocalEvidenceTurnRequest,
): Promise<LocalEvidenceTurnResponse> {
  return api.post<LocalEvidenceTurnResponse>(
    `/api/conversations/${encodeURIComponent(convId)}/local-evidence-turn`,
    body,
  )
}
