import type { ChatImageAttachment, ExternalSupplementMode, QueryScope } from './chat'

export interface GenerationOptions {
  topK: number
  temperature: number
  maxTokens: number
  deepRead: boolean
  promptContext?: unknown
  queryScope?: QueryScope
  agentMode?: boolean
  externalSupplementMode?: ExternalSupplementMode
  retrievalMode?: 'bm25' | 'hybrid_local'
  reasoningMode?: 'fast' | 'deep'
}

export interface GenerationRequest {
  conv_id: string
  prompt: string
  top_k: number
  temperature: number
  max_tokens: number
  deep_read: boolean
  prompt_context?: unknown
  query_scope?: QueryScope
  agent_mode?: boolean
  external_supplement_mode: ExternalSupplementMode
  retrieval_mode: 'bm25' | 'hybrid_local'
  reasoning_mode: 'fast' | 'deep'
  image_attachments: ChatImageAttachment[]
  source_lock_path: string
  source_lock_name: string
  preferred_sources: string[]
}

export interface RetryRequest extends GenerationRequest {
  retry_user_msg_id: number
  retry_assistant_msg_id: number
}
