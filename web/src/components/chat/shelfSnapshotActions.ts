import { message } from 'antd'
import type { StringMap } from '../../i18n'
import { dedupeShelfItems, SHELF_MAX_ITEMS } from './citeShelfRuntime'
import type { CiteShelfItem } from './citationState'
import {
  createEvidenceSnapshot, persistSavedShelfSnapshots, readSnapshotsForUpdate,
  SHELF_SAVED_MAX_ITEMS, type ShelfSavedSnapshot,
} from './citeShelfStorage'
import { snapshotContextKeys } from './shelfSnapshotScope'

export function namedSnapshotActions(
  S: StringMap, storageKey: string, conversationId: string, shelf: CiteShelfItem[],
  activeKeys: Record<string, boolean>, selected: ShelfSavedSnapshot | null,
  setEntries: (entries: ShelfSavedSnapshot[]) => void, setSelected: (id: string) => void,
) {
  function persist(entries: ShelfSavedSnapshot[], selectedId: string) {
    if (!persistSavedShelfSnapshots(storageKey, entries)) {
      message.error(S.shelf_snapshot_write_failed)
      return false
    }
    setEntries(entries)
    setSelected(selectedId)
    return true
  }

  function saveShelfSnapshot(name: string, checked: CiteShelfItem[]) {
    const items = dedupeShelfItems(shelf).slice(0, SHELF_MAX_ITEMS)
    const keys = snapshotContextKeys(items, checked, activeKeys)
    if (!keys) {
      message.warning(items.length ? S.shelf_snapshot_invalid : S.shelf_version_empty)
      return false
    }
    const current = readSnapshotsForUpdate(storageKey)
    if (!current) {
      message.error(S.shelf_snapshot_read_failed)
      return false
    }
    if (current.length >= SHELF_SAVED_MAX_ITEMS) {
      message.warning(S.shelf_snapshot_full.replace('{n}', String(SHELF_SAVED_MAX_ITEMS)))
      return false
    }
    const entry = createEvidenceSnapshot(items, name, conversationId, S.shelf_version_name, keys)
    if (!persist([entry, ...current], entry.id)) return false
    message.success(S.shelf_version_saved + ' · ' + S.shelf_snapshot_scope.replace('{n}', String(keys.length)))
    return true
  }

  function deleteShelfSnapshot() {
    if (!selected) return
    const current = readSnapshotsForUpdate(storageKey)
    if (!current) {
      message.error(S.shelf_snapshot_read_failed)
      return
    }
    const next = current.filter(entry => entry.id !== selected.id)
    if (persist(next, next[0]?.id ?? '')) message.success(S.shelf_version_deleted.replace('{name}', selected.name))
  }

  return { saveShelfSnapshot, deleteShelfSnapshot }
}
