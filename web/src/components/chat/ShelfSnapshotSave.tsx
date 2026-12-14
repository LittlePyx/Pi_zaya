import { useState } from 'react'
import { FolderOpenOutlined, SaveOutlined } from '@ant-design/icons'
import { useT } from '../../i18n'

export function ShelfSnapshotSave({
  disabled,
  onSaveSnapshot,
  snapshotsCount = 0,
  manageOpen = false,
  onToggleManage,
}: {
  disabled: boolean
  onSaveSnapshot: (name: string) => boolean
  snapshotsCount?: number
  manageOpen?: boolean
  onToggleManage?: () => void
}) {
  const S = useT()
  const [snapshotName, setSnapshotName] = useState('')
  const [focused, setFocused] = useState(false)
  const expanded = focused || snapshotName.trim().length > 0

  const submit = () => {
    if (disabled) return
    if (onSaveSnapshot(snapshotName)) {
      setSnapshotName('')
    }
  }

  return (
    <span className="inline-flex items-center gap-1 rounded-md border border-[var(--border)] bg-[var(--panel)]/40 px-1.5 py-0.5">
      <input
        className="min-w-0 bg-transparent px-1.5 py-0.5 text-xs outline-none transition-all duration-150"
        style={{ width: expanded ? '11.5em' : '7.2em' }}
        maxLength={80}
        value={snapshotName}
        disabled={disabled}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
        onChange={e => setSnapshotName(e.target.value)}
        onKeyDown={e => {
          if (e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229) return
          if (e.key === 'Enter') {
            e.preventDefault()
            submit()
          } else if (e.key === 'Escape') {
            setSnapshotName('')
            e.currentTarget.blur()
          }
        }}
        aria-label={S.shelf_snapshot_name}
        placeholder={S.shelf_snapshot_name}
        data-testid="citation-shelf-snapshot-name"
      />
      <button
        type="button"
        className="kb-shelf-command"
        onClick={submit}
        disabled={disabled}
        aria-label={S.shelf_save_snapshot}
        title={S.shelf_save_snapshot_tip || S.shelf_save_snapshot}
        data-testid="citation-shelf-save-snapshot"
      >
        <SaveOutlined />
        {S.shelf_save_snapshot}
      </button>
      {snapshotsCount > 0 && onToggleManage ? (
        <button
          type="button"
          className={`kb-shelf-command ${manageOpen ? 'is-active' : ''}`}
          onClick={onToggleManage}
          aria-expanded={manageOpen}
          data-testid="citation-shelf-toggle-snapshots"
          title={S.shelf_version_title}
        >
          <FolderOpenOutlined />
          <span>{snapshotsCount}</span>
        </button>
      ) : null}
    </span>
  )
}
