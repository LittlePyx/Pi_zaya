import { api } from './client'
import type { AgentSourceSummary, AgentTrace, QueryScope } from './chat'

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
