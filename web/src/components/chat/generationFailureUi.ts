import type { Message } from '../../api/chat'

const GENERATION_FAILURE_PATTERNS = [
  /调用模型失败/i,
  /回答任务未能启动/i,
  /回答连接(?:中断|失败)/i,
  /generation (?:could not be started|stream (?:failed|ended before completion))/i,
  /answer stream failed/i,
]

export function isGenerationFailureAnswer(text: string) {
  const clean = String(text || '').trim()
  if (!clean) return false
  if (GENERATION_FAILURE_PATTERNS.some((pattern) => pattern.test(clean))) return true
  return clean.length <= 500
    && /(?:connection|network|api key|authentication|unauthorized|forbidden|timeout|base_url|model)/i.test(clean)
    && /(?:error|failed|failure|invalid|missing|失败|错误|超时|未配置)/i.test(clean)
}

export function generationRetryUser(
  messages: Message[],
  assistantMessageId: number,
  linkedUserMessageId?: number,
) {
  const index = messages.findIndex(item => item.id === assistantMessageId && item.role === 'assistant')
  const user = messages[index - 1]
  if (!user || user.role !== 'user') return null
  const linked = linkedUserMessageId || messages[index]?.refs_user_msg_id
  return linked && linked !== user.id ? null : user
}

export function generationRetryPrompt(messages: Message[], assistantId: number, linkedUserMessageId?: number) {
  return generationRetryUser(messages, assistantId, linkedUserMessageId)?.content.trim() || ''
}
