import { useCallback, useMemo, useState } from 'react'

const LONG_CONV_ROW_THRESHOLD = 42
const INITIAL_VISIBLE_ROWS = 34
const EXPAND_STEP_ROWS = 24

export function useLongMessageWindow<T extends { kind: string; message?: { id: number }; userMsgId?: number }>(
  rows: T[],
  activeConvId: string | null | undefined,
) {
  const curConvKey = String(activeConvId || '')
  const [windowState, setWindowState] = useState<{ convKey: string; count: number }>({
    convKey: curConvKey,
    count: INITIAL_VISIBLE_ROWS,
  })

  const visibleTailCount = windowState.convKey === curConvKey
    ? windowState.count
    : INITIAL_VISIBLE_ROWS

  const shouldWindow = rows.length > LONG_CONV_ROW_THRESHOLD
  const hiddenCount = shouldWindow ? Math.max(0, rows.length - visibleTailCount) : 0
  const visibleRows = useMemo(
    () => (hiddenCount > 0 ? rows.slice(rows.length - visibleTailCount) : rows),
    [hiddenCount, rows, visibleTailCount],
  )

  const expandMore = useCallback(() => {
    setWindowState((prev) => {
      const base = prev.convKey === curConvKey ? prev.count : INITIAL_VISIBLE_ROWS
      return {
        convKey: curConvKey,
        count: Math.min(rows.length, base + EXPAND_STEP_ROWS),
      }
    })
  }, [curConvKey, rows.length])

  const expandAll = useCallback(() => {
    setWindowState({ convKey: curConvKey, count: rows.length + 1000 })
  }, [curConvKey, rows.length])

  const ensureMessageMounted = useCallback((targetMsgId: number): boolean => {
    if (hiddenCount <= 0) return false
    const inHiddenSlice = rows.slice(0, hiddenCount).some(
      (r) => r.message?.id === targetMsgId || r.userMsgId === targetMsgId,
    )
    if (inHiddenSlice) {
      setWindowState({ convKey: curConvKey, count: rows.length + 1000 })
      return true
    }
    return false
  }, [curConvKey, hiddenCount, rows])

  return {
    hiddenCount,
    visibleRows,
    expandMore,
    expandAll,
    ensureMessageMounted,
  }
}
