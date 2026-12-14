import type { ChatImageAttachment, ChatUploadItem, Conversation, Message } from '../api/chat'
import type { GenerationOptions, GenerationRequest, RetryRequest } from '../api/generation'

interface Draft {
  pendingImages: ChatImageAttachment[]
  activeConversation: Conversation | null
  guideBindings: Record<string, { sourcePath: string; sourceName: string }>
  uploadItems: ChatUploadItem[]
}

export function draftRequest(convId: string, prompt: string, opts: GenerationOptions, draft: Draft): GenerationRequest {
  const guide = draft.guideBindings?.[convId]
  const path = String(draft.activeConversation?.bound_source_path || guide?.sourcePath || '').trim()
  const name = String(draft.activeConversation?.bound_source_name || guide?.sourceName || '').trim()
  const preferred = draft.uploadItems
    .filter(item => item.kind === 'pdf' && (item.status === 'duplicate' || item.ingest_status === 'ready'))
    .flatMap(item => [String(item.path || '').trim(), String(item.name || '').trim()])
    .filter(Boolean)
  for (const hint of [path, name]) {
    if (hint && !preferred.includes(hint)) preferred.unshift(hint)
  }
  return {
    conv_id: convId,
    prompt: prompt.trim(),
    image_attachments: draft.pendingImages,
    preferred_sources: preferred.slice(0, 4),
    source_lock_path: path,
    source_lock_name: name,
    query_scope: opts.queryScope,
    top_k: opts.topK,
    temperature: opts.temperature,
    max_tokens: opts.maxTokens,
    deep_read: opts.deepRead,
    agent_mode: opts.agentMode || undefined,
    external_supplement_mode: opts.externalSupplementMode || 'disabled',
    retrieval_mode: opts.retrievalMode || 'bm25',
    reasoning_mode: opts.reasoningMode || 'fast',
    prompt_context: opts.promptContext || undefined,
  }
}

export function generationMeta(request: GenerationRequest, paperGuide: boolean) {
  return {
    ...(request.prompt_context ? { prompt_context: request.prompt_context } : {}),
    ...(request.query_scope ? { query_scope: request.query_scope } : {}),
    ...(request.agent_mode ? {
      agent_mode: 'research_agent', agent_mode_requested: true,
      external_supplement_mode: request.external_supplement_mode,
    } : {}),
    retrieval_mode: request.retrieval_mode,
    reasoning_mode: request.reasoning_mode,
    generation_retry: {
      top_k: request.top_k, temperature: request.temperature, max_tokens: request.max_tokens,
      deep_read: request.deep_read, image_only: !request.prompt, paper_guide: paperGuide,
      // Local hints live only on the optimistic turn. The server resolves saved paths on reload.
      source_lock_path: request.source_lock_path, source_lock_name: request.source_lock_name,
      preferred_sources: request.preferred_sources,
    },
  }
}

export function retryRequest(convId: string, user: Message, assistantId: number): RetryRequest | null {
  const meta = user.meta
  const options = meta?.generation_retry as Partial<ReturnType<typeof generationMeta>['generation_retry']> | undefined
  if (!meta || !options || typeof options.top_k !== 'number' || typeof options.temperature !== 'number'
    || typeof options.max_tokens !== 'number' || typeof options.deep_read !== 'boolean') return null
  const scope = meta.query_scope
  if (scope !== 'basket' && scope !== 'current_paper' && scope !== 'library') return null
  const external = meta.external_supplement_mode
  return {
    conv_id: convId,
    retry_user_msg_id: user.id,
    retry_assistant_msg_id: assistantId,
    prompt: options.image_only ? '' : user.content,
    image_attachments: user.attachments || [],
    preferred_sources: options.preferred_sources || [],
    source_lock_path: options.source_lock_path || '',
    source_lock_name: options.source_lock_name || '',
    query_scope: scope,
    top_k: options.top_k,
    temperature: options.temperature,
    max_tokens: options.max_tokens,
    deep_read: options.deep_read,
    agent_mode: meta.agent_mode_requested === true || undefined,
    external_supplement_mode: external === 'web' || external === 'model' ? external : 'disabled',
    retrieval_mode: meta.retrieval_mode === 'hybrid_local' ? 'hybrid_local' : 'bm25',
    reasoning_mode: meta.reasoning_mode === 'deep' ? 'deep' : 'fast',
    prompt_context: meta.prompt_context,
  }
}
