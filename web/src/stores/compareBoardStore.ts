import { create } from 'zustand'

export interface CompareBoardItem {
  id: string
  sourcePath: string
  sourceName: string
  kind: 'figure' | 'table' | 'equation'
  label: string
  number?: number
  page: number
  headingPath?: string
  imageUrl?: string
  previewHtml?: string
  snippet: string
  blockId?: string
  anchorId?: string
  addedAt: number
}

const STORAGE_KEY = 'kb:cross-paper-compare-board:v1'
const MAX_COMPARE_ITEMS = 12

export function buildCompareBoardItemId(sourcePath: string, localBlockKey: string): string {
  const normSource = String(sourcePath || '').trim().replace(/\\/g, '/').toLowerCase()
  return `${normSource}::${String(localBlockKey || '').trim()}`
}

function loadPersistedItems(): CompareBoardItem[] {
  if (typeof window === 'undefined') return []
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed
      .filter((item): item is CompareBoardItem => Boolean(
        item
        && typeof item === 'object'
        && typeof item.id === 'string'
        && typeof item.sourcePath === 'string'
        && (item.kind === 'figure' || item.kind === 'table' || item.kind === 'equation'),
      ))
      .slice(0, MAX_COMPARE_ITEMS)
  } catch {
    return []
  }
}

function persistItems(items: CompareBoardItem[]): void {
  if (typeof window === 'undefined') return
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(items.slice(0, MAX_COMPARE_ITEMS)))
  } catch {
    // Ignore storage quota errors
  }
}

export function buildCrossPaperComparisonPrompt(items: CompareBoardItem[], isZh: boolean): string {
  if (!items.length) return ''
  const entries = items.map((item, idx) => {
    const pageTag = item.page > 0 ? `p.${item.page}` : ''
    const header = [item.sourceName, item.headingPath || '', item.label, pageTag].filter(Boolean).join(' · ')
    return `[${idx + 1}] ${header}\n${item.snippet}`
  }).join('\n\n')

  if (isZh) {
    if (items.length === 1) {
      return `请基于本地文献库原文证据，核对并解读以下图表/公式的关键条件与支撑结论：\n\n${entries}`
    }
    return `请基于本地文献库原文证据，并排对比以下跨论文图表/公式在实验设置、前提条件、数学形式或报告指标上的核心异同（若某篇未报告对应条件请如实注明）：\n\n${entries}`
  }
  if (items.length === 1) {
    return `Based on grounded source evidence in the library, verify and explain the key conditions and findings in the block below:\n\n${entries}`
  }
  return `Based on grounded source evidence in the library, compare the following cross-paper blocks across experimental setup, assumptions, formulation, or reported metrics (explicitly note any condition not reported):\n\n${entries}`
}

interface CompareBoardState {
  items: CompareBoardItem[]
  toggleItem: (item: CompareBoardItem) => boolean
  removeItem: (id: string) => void
  clearAll: () => void
}

export const useCompareBoardStore = create<CompareBoardState>((set, get) => ({
  items: loadPersistedItems(),
  toggleItem: (item) => {
    const cur = get().items
    const exists = cur.some((entry) => entry.id === item.id)
    const next = exists
      ? cur.filter((entry) => entry.id !== item.id)
      : [...cur, item].slice(-MAX_COMPARE_ITEMS)
    persistItems(next)
    set({ items: next })
    return !exists
  },
  removeItem: (id) => {
    const next = get().items.filter((entry) => entry.id !== id)
    persistItems(next)
    set({ items: next })
  },
  clearAll: () => {
    persistItems([])
    set({ items: [] })
  },
}))
