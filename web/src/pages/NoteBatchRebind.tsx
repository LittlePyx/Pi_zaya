import { useState } from 'react'
import { Button, message } from 'antd'
import { chatApi, type ResearchNoteRecord } from '../api/chat'
import { useT } from '../i18n'
import { readResearchNoteWorkspaceDraft, workspaceDraftMatchesRecord } from './researchNoteWorkspaceDraft'

export function NoteBatchRebind({ notes, disabled, canUpdate, onUpdate }: {
  notes: ResearchNoteRecord[]
  disabled: boolean
  canUpdate: (id: string) => boolean
  onUpdate: (record: ResearchNoteRecord) => void
}) {
  const [running, setRunning] = useState(false)
  const S = useT()
  const rebind = async () => {
    setRunning(true)
    let checked = 0
    let pending = 0
    let skipped = 0
    try {
      // Reuse the server's fingerprint, unique quote, and revision checks for every note.
      for (const note of notes) {
        const draft = readResearchNoteWorkspaceDraft(note.id)
        if (!canUpdate(note.id) || (draft && !workspaceDraftMatchesRecord(draft, note))) {
          skipped++
          continue
        }
        try {
          const { note: updated, summary } = await chatApi.refreshResearchNoteEvidenceHealth(note.id, note.revision)
          if (updated.id !== note.id || updated.revision < note.revision || !canUpdate(note.id)) {
            skipped++
            continue
          }
          checked += summary.total
          pending += summary.failed + ['candidate', 'source_changed', 'location_changed']
            .reduce((n, reason) => n + (summary.reasons[reason] || 0), 0)
          onUpdate(updated)
        } catch {
          skipped++
        }
      }
      message.open({ type: skipped || pending ? 'warning' : 'success',
        content: S.notes_rebound.replace('{n}', String(checked)).replace('{m}', String(pending)).replace('{k}', String(skipped)) })
    } finally {
      setRunning(false)
    }
  }
  return <Button loading={running} disabled={disabled} onClick={() => void rebind()} data-testid="notes-rebind">{S.notes_rebind}</Button>
}
