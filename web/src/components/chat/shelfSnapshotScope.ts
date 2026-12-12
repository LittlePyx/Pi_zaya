import { dedupeShelfItems, SHELF_MAX_ITEMS } from './citeShelfRuntime'
import type { ShelfSavedSnapshot } from './citeShelfStorage'
import type { CiteShelfItem } from './citationState'
import { buildSelectedResearchContextPack, MAX_CONTEXT_ITEMS } from './researchContextPack'

export function snapshotContextKeys(items: CiteShelfItem[], checked: CiteShelfItem[], active: Record<string, boolean>) {
  const activeKeys = Object.keys(active).filter(key => active[key])
  const keys = checked.length ? checked.map(item => item.key) : activeKeys.length ? activeKeys : items.map(item => item.key)
  const available = new Set(items.map(item => item.key))
  return keys.length && keys.every(key => available.has(key)) ? keys : null
}

export function prepareSnapshotRestore(
  entry: ShelfSavedSnapshot, options: Parameters<typeof buildSelectedResearchContextPack>[1],
) {
  const items = dedupeShelfItems(entry.items).slice(0, SHELF_MAX_ITEMS).map(item => ({ ...item }))
  const index = new Map(items.map(item => [item.key, item]))
  // Only v1 omitted the selection and meant the whole shelf. Corrupt v2 data
  // cannot be allowed to turn an empty or missing selection into a wider query.
  const keys = entry.contextKeys ?? items.map(item => item.key)
  if (!keys.length || new Set(keys).size !== keys.length || keys.some(key => !index.has(key))) return null
  const pack = buildSelectedResearchContextPack(keys.map(key => index.get(key)!), options)
  if (!pack || pack.items.length !== Math.min(keys.length, MAX_CONTEXT_ITEMS)) return null
  if (pack.items.some((item, i) => item.key !== keys[i])) return null
  return { items, pack, requested: keys.length }
}
