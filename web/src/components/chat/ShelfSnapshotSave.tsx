import { useState } from 'react'
import { SaveOutlined } from '@ant-design/icons'
import { useT } from '../../i18n'

export function ShelfSnapshotSave({ disabled, onSaveSnapshot }: {
  disabled: boolean
  onSaveSnapshot: (name: string) => void
}) {
  const S = useT()
  const [snapshotName, setSnapshotName] = useState('')
  return <>
    <input
      className="min-w-0 rounded border border-[var(--border)] bg-transparent px-2 py-1 text-xs"
      style={{ width: '12em' }} maxLength={80} value={snapshotName}
      onChange={e => setSnapshotName(e.target.value)}
      aria-label={S.shelf_snapshot_name} placeholder={S.shelf_snapshot_name}
      data-testid="citation-shelf-snapshot-name"
    />
    <button
      type="button"
      className="kb-shelf-command"
      onClick={() => {
        onSaveSnapshot(snapshotName)
        setSnapshotName('')
      }}
      disabled={disabled}
      aria-label={S.shelf_save_snapshot}
      title={S.shelf_save_snapshot_tip || S.shelf_save_snapshot}
      data-testid="citation-shelf-save-snapshot"
    >
      <SaveOutlined />
      {S.shelf_save_snapshot}
    </button>
  </>
}
