import { useState } from 'react'
import { Button, Tag, message } from 'antd'
import {
  ApiOutlined,
  ReloadOutlined,
  SearchOutlined,
  SettingOutlined,
  ThunderboltOutlined,
  WarningOutlined,
} from '@ant-design/icons'
import type { Message } from '../../api/chat'
import { settingsApi } from '../../api/settings'
import { useSettingsStore } from '../../stores/settingsStore'
import { generationRetryPrompt } from './generationFailureUi'

export function ModelRecovery({
  messages,
  onLocal,
  onFast,
  onSettings,
  onRetry,
  busy,
  fast,
}: {
  messages: Message[]
  onLocal: (prompt: string) => Promise<boolean>
  onFast: () => void
  onSettings: () => void
  onRetry?: (prompt: string, assistantId: number) => unknown
  busy: boolean
  fast: boolean
}) {
  const zh = useSettingsStore(s => s.uiLocale !== 'en')
  const [testing, setTesting] = useState(false)
  const [retrying, setRetrying] = useState(false)
  const last = messages.at(-1)
  if (last?.role !== 'assistant') return null
  const text = String(last.content || '').slice(0, 500)
  const failed = last.meta?.generation_status === 'failed'
  if (
    !failed
    && !/^(?:模型(?:网络连接失败|响应超时|请求被限流|额度不足|服务暂时不可用)|Model (?:network connection failed|request timed out|rate limit reached|quota exhausted|service is temporarily unavailable))|(?:说明|note).{0,12}(?:模型服务暂时不可用|当前文本模型连接失败|text model authentication failed)/i.test(text)
  ) {
    return null
  }
  const assistantId = last.id
  const prompt = generationRetryPrompt(messages, assistantId)
  const isQuota = /quota|balance|额度|余额/i.test(text)
  const isRateLimit = /429|rate.limit|限流/i.test(text)
  const isTimeout = /timeout|timed out|超时/i.test(text)
  const badgeText = isQuota
    ? (zh ? '额度不足' : 'Quota')
    : isRateLimit
      ? (zh ? '请求限流' : 'Rate limit')
      : isTimeout
        ? (zh ? '响应超时' : 'Timeout')
        : (zh ? '连接异常' : 'Offline')
  const hint = isQuota
    ? (zh ? '模型额度不足，请核对账户余额或改用本地检索。' : 'Check your provider balance or search locally.')
    : isRateLimit
      ? (zh ? '请求过于频繁，可稍候一键重试或改用本地检索。' : 'Rate limit reached. Retry shortly or search locally.')
      : isTimeout
        ? (zh ? '模型响应超时。可直接重试、切换极速模式，或免 Key 检索本地文献。' : 'The model timed out. Retry, switch to fast mode, or search locally.')
        : (zh ? '请检查网络、模型地址与密钥，也可直接免 Key 检索本地文献。' : 'Check the network, model endpoint and API key, or search your library locally.')

  async function test() {
    setTesting(true)
    try {
      const result = await settingsApi.testLlm('text')
      if (!result.ok) throw new Error()
      message.success(zh ? '文本模型连接正常' : 'Text model connected')
    } catch {
      message.warning(zh ? '连接失败，请在设置中检查文本模型配置' : 'Connection failed. Check text model settings.')
    } finally {
      setTesting(false)
    }
  }

  async function retry() {
    if (!prompt || !onRetry || retrying || busy) return
    setRetrying(true)
    try {
      await onRetry(prompt, assistantId)
    } finally {
      setRetrying(false)
    }
  }

  return (
    <div
      role="status"
      data-testid="model-recovery"
      className="mx-4 mt-2 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-400/50 bg-amber-500/10 px-3.5 py-2 text-sm"
    >
      <div className="flex min-w-0 items-center gap-2">
        <WarningOutlined className="text-amber-500" />
        <Tag color="warning" style={{ marginInlineEnd: 0 }}>{badgeText}</Tag>
        <span className="truncate">{hint}</span>
      </div>
      <div className="flex flex-wrap items-center gap-1.5">
        {prompt && onRetry ? (
          <Button
            size="small"
            type="primary"
            ghost
            icon={<ReloadOutlined />}
            loading={retrying}
            disabled={busy}
            data-testid="model-recovery-retry"
            onClick={() => void retry()}
          >
            {zh ? '重试原问题' : 'Retry'}
          </Button>
        ) : null}
        {!fast ? (
          <Button size="small" icon={<ThunderboltOutlined />} onClick={onFast}>
            {zh ? '切换极速' : 'Use fast mode'}
          </Button>
        ) : null}
        <Button size="small" icon={<ApiOutlined />} loading={testing} onClick={() => void test()}>
          {zh ? '测试连接' : 'Test connection'}
        </Button>
        <Button size="small" icon={<SettingOutlined />} onClick={onSettings}>
          {zh ? '模型设置' : 'Model settings'}
        </Button>
        {prompt ? (
          <Button size="small" icon={<SearchOutlined />} loading={busy} onClick={() => void onLocal(prompt)}>
            {zh ? '在当前范围免 Key 检索原问题' : 'Search locally in current scope'}
          </Button>
        ) : null}
      </div>
    </div>
  )
}
