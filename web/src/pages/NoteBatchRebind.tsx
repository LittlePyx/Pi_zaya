import { useState } from 'react'
import { Button, Popover, Tag, message } from 'antd'
import { CheckCircleOutlined, ExclamationCircleOutlined } from '@ant-design/icons'
import { chatApi, type ResearchNoteRecord } from '../api/chat'
import { useT } from '../i18n'
import { readResearchNoteWorkspaceDraft, workspaceDraftMatchesRecord } from './researchNoteWorkspaceDraft'

interface RebindNoteDiagnostic {
  id: string
  title: string
  status: 'pending' | 'skipped'
  detail: string
}

const REBIND_CONCURRENCY = 3

export function NoteBatchRebind({
  notes,
  disabled,
  canUpdate,
  onUpdate,
}: {
  notes: ResearchNoteRecord[]
  disabled: boolean
  canUpdate: (id: string) => boolean
  onUpdate: (record: ResearchNoteRecord) => void
}) {
  const [running, setRunning] = useState(false)
  const [diagnostics, setDiagnostics] = useState<RebindNoteDiagnostic[]>([])
  const S = useT()

  const focusNoteInDirectory = (noteId: string) => {
    const el = document.querySelector<HTMLElement>(`[data-testid="workspace-note-${CSS.escape(noteId)}"]`)
    if (!el) return
    el.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    const clickable = el.querySelector<HTMLElement>('button, [role="button"]') || el
    clickable.click()
  }

  const rebind = async () => {
    setRunning(true)
    let checked = 0
    let pending = 0
    let skipped = 0
    const nextDiagnostics: RebindNoteDiagnostic[] = []
    try {
      // Bounded concurrency (3 workers) preserves server revision safety while speeding up 20+ notes by ~3x.
      let cursor = 0
      const worker = async () => {
        while (cursor < notes.length) {
          const idx = cursor++
          const note = notes[idx]
          if (!note) continue
          const draft = readResearchNoteWorkspaceDraft(note.id)
          if (!canUpdate(note.id) || (draft && !workspaceDraftMatchesRecord(draft, note))) {
            skipped++
            nextDiagnostics.push({
              id: note.id,
              title: note.title || note.id,
              status: 'skipped',
              detail: '存在未保存草稿，已保护跳过',
            })
            continue
          }
          try {
            const { note: updated, summary } = await chatApi.refreshResearchNoteEvidenceHealth(note.id, note.revision)
            if (updated.id !== note.id || updated.revision < note.revision || !canUpdate(note.id)) {
              skipped++
              nextDiagnostics.push({
                id: note.id,
                title: note.title || note.id,
                status: 'skipped',
                detail: '修订号已变化，已保护跳过',
              })
              continue
            }
            checked += summary.total
            const notePending = summary.failed + ['candidate', 'source_changed', 'location_changed']
              .reduce((n, reason) => n + (summary.reasons[reason] || 0), 0)
            pending += notePending
            if (notePending > 0) {
              nextDiagnostics.push({
                id: note.id,
                title: updated.title || note.title || note.id,
                status: 'pending',
                detail: `${notePending} 处锚点存在多候选或跨页变更待确认`,
              })
            }
            onUpdate(updated)
          } catch {
            skipped++
            nextDiagnostics.push({
              id: note.id,
              title: note.title || note.id,
              status: 'skipped',
              detail: '请求失败或冲突，已跳过',
            })
          }
        }
      }
      await Promise.all(Array.from({ length: Math.min(REBIND_CONCURRENCY, Math.max(1, notes.length)) }, () => worker()))
      setDiagnostics(nextDiagnostics)
      message.open({
        type: skipped || pending ? 'warning' : 'success',
        content: S.notes_rebound
          .replace('{n}', String(checked))
          .replace('{m}', String(pending))
          .replace('{k}', String(skipped)),
      })
    } finally {
      setRunning(false)
    }
  }

  return (
    <span className="inline-flex items-center gap-1.5">
      <Button loading={running} disabled={disabled} onClick={() => void rebind()} data-testid="notes-rebind">
        {S.notes_rebind}
      </Button>
      {diagnostics.length > 0 ? (
        <Popover
          trigger="click"
          placement="bottomRight"
          title={`待人工核对或已跳过的笔记 (${diagnostics.length})`}
          content={(
            <div className="flex max-h-64 w-80 flex-col gap-2 overflow-y-auto text-xs" data-testid="notes-rebind-diagnostics-list">
              {diagnostics.map(item => (
                <div
                  key={item.id}
                  className="flex items-center justify-between gap-2 rounded border border-[var(--border)] px-2.5 py-1.5"
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate font-medium">{item.title}</div>
                    <div className="opacity-75">{item.detail}</div>
                  </div>
                  <div className="flex shrink-0 items-center gap-1">
                    <Tag color={item.status === 'pending' ? 'gold' : 'default'} style={{ marginInlineEnd: 0 }}>
                      {item.status === 'pending' ? '待核对' : '已跳过'}
                    </Tag>
                    <Button size="small" type="link" onClick={() => focusNoteInDirectory(item.id)}>
                      查看
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          )}
        >
          <Button
            size="small"
            icon={diagnostics.some(d => d.status === 'pending') ? <ExclamationCircleOutlined /> : <CheckCircleOutlined />}
            data-testid="notes-rebind-diagnostics-trigger"
          >
            核对结果 ({diagnostics.length})
          </Button>
        </Popover>
      ) : null}
    </span>
  )
}
