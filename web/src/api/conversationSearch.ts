import { api } from './client'

export type ConversationSearchMatchScope = 'title' | 'source' | 'message'

export interface ConversationSearchHit {
  conversation_id: string
  title: string
  project_id: string | null
  project_name?: string
  updated_at: number
  archived?: boolean
  mode?: string
  bound_source_name?: string
  match_scope: ConversationSearchMatchScope
  matched_message_id?: number | null
  matched_role?: string
  snippet?: string
}

export interface ConversationSearchResponse {
  query: string
  items: ConversationSearchHit[]
}

export async function searchConversations(
  query: string,
  options?: {
    projectId?: string | null
    includeArchived?: boolean
    limit?: number
    signal?: AbortSignal
  },
): Promise<ConversationSearchResponse> {
  const cleanQuery = String(query || '').trim()
  if (!cleanQuery) {
    return { query: '', items: [] }
  }
  const params = new URLSearchParams()
  params.set('q', cleanQuery)
  if (options?.projectId) {
    params.set('project_id', options.projectId)
  }
  if (options?.includeArchived !== undefined) {
    params.set('include_archived', options.includeArchived ? 'true' : 'false')
  }
  if (options?.limit) {
    params.set('limit', String(options.limit))
  }
  const payload = await api.get<ConversationSearchResponse>(
    `/api/conversations/search?${params.toString()}`,
    { signal: options?.signal },
  )
  if (!payload || !Array.isArray(payload.items)) {
    return { query: cleanQuery, items: [] }
  }
  return payload
}
