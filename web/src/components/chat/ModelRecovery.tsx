import { useState } from 'react'
import { Button, message } from 'antd'
import type { Message } from '../../api/chat'
import { settingsApi } from '../../api/settings'
import { useSettingsStore } from '../../stores/settingsStore'

export function ModelRecovery({ messages, onLocal, onFast, onSettings, busy, fast }: {
  messages: Message[]
  onLocal: (prompt: string) => Promise<boolean>
  onFast: () => void
  onSettings: () => void
  busy: boolean
  fast: boolean
}) {
  const zh = useSettingsStore(s => s.uiLocale !== 'en')
  const [testing, setTesting] = useState(false)
  const last = messages.at(-1)
  if (last?.role !== 'assistant') return null
  const text = String(last.content || '').slice(0, 500)
  const failed = last.meta?.generation_status === 'failed'
  if (!failed && !/^(?:模型(?:网络连接失败|响应超时|请求被限流|额度不足|服务暂时不可用)|Model (?:network connection failed|request timed out|rate limit reached|quota exhausted|service is temporarily unavailable))|(?:说明|note).{0,12}(?:模型服务暂时不可用|当前文本模型连接失败|text model authentication failed)/i.test(text)) return null
  const prompt = messages.slice(0, -1).reverse().find(item => item.role === 'user')?.content
  const hint = /quota|balance|额度|余额/i.test(text)
    ? (zh ? '模型额度不足，请核对账户余额或改用本地检索。' : 'Check your provider balance or search locally.')
    : /429|rate.limit|限流/i.test(text)
      ? (zh ? '请求过于频繁，请稍后再试。' : 'Rate limit reached. Retry later.')
      : /timeout|timed out|超时/i.test(text)
        ? (zh ? '模型响应超时。可切换极速模式后重试。' : 'The model timed out. Retry in fast mode.')
        : (zh ? '请检查网络、模型地址与密钥。可直接检索本地文献。' : 'Check the network, model endpoint and API key, or search your library locally.')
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
  return <div role="status" data-testid="model-recovery" className="flex flex-wrap items-center gap-2 border-b border-amber-400 px-4 py-2 text-sm">
    <span>{hint}</span>
    {!fast && <Button size="small" onClick={onFast}>{zh ? '切换极速' : 'Use fast mode'}</Button>}
    <Button size="small" loading={testing} onClick={() => void test()}>{zh ? '测试连接' : 'Test connection'}</Button>
    <Button size="small" onClick={onSettings}>{zh ? '模型设置' : 'Model settings'}</Button>
    {prompt && <Button size="small" loading={busy} onClick={() => void onLocal(prompt)}>{zh ? '在当前范围免 Key 检索原问题' : 'Search locally in current scope'}</Button>}
  </div>
}
