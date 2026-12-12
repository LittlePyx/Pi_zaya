import { useCallback, useLayoutEffect, useRef, useState, type RefObject } from 'react'
import type { ReaderOpenPayload } from './readerTypes'

type Position = { payload: ReaderOpenPayload; top: number; key: string }

export function useReadingHistory(
  open: boolean, payload: ReaderOpenPayload | null, root: RefObject<HTMLDivElement | null>,
  navigate: (payload: ReaderOpenPayload) => void, conversationId?: string | null,
) {
  const stack = useRef<Position[]>([])
  const current = useRef<Position | null>(null)
  const [depth, setDepth] = useState(0)
  const restoring = useRef<number | null>(null)

  useLayoutEffect(() => {
    stack.current = []
    current.current = null
    restoring.current = null
  }, [conversationId, open])

  useLayoutEffect(() => {
    if (!open || !payload) {
      queueMicrotask(() => setDepth(0))
      return
    }
    const key = JSON.stringify([payload.sourcePath, payload.locateRequestId, payload.blockId, payload.anchorId, payload.snippet])
    const prev = current.current
    if (prev?.key === key) return
    if (prev && restoring.current !== payload.locateRequestId) {
      stack.current = [...stack.current.slice(-19), prev]
    }
    restoring.current = null
    current.current = { payload, top: payload.historyScrollTop ?? 0, key }
    const count = stack.current.length
    queueMicrotask(() => setDepth(count))
  }, [open, payload, conversationId])

  const select = useCallback((previousIndex: number, nextIndex: number) => {
    const before = current.current
    if (!before || previousIndex === nextIndex) return
    stack.current = [...stack.current.slice(-19), { ...before, payload: { ...before.payload, initialAltIndex: previousIndex } }]
    current.current = { ...before, payload: { ...before.payload, initialAltIndex: nextIndex } }
    setDepth(stack.current.length)
  }, [])
  const remember = useCallback(() => {
    if (root.current && current.current) current.current.top = root.current.scrollTop
  }, [root])
  const back = () => {
    const prior = stack.current.pop()
    if (!prior) return
    setDepth(stack.current.length)
    const id = Date.now()
    restoring.current = id
    navigate({ ...prior.payload, locateRequestId: id, historyScrollTop: prior.top })
  }
  return { remember, select, back: depth ? back : undefined }
}
